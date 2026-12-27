"""Run: python -m pytest. Tests that need the real grids are skipped until `python pl_heights.py fetch` was run."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pl_heights as ph  # noqa: E402

real = pytest.mark.skipif(not all((ph.data_dir() / f"{k}.npz").exists() for k in ph.GRIDS), reason="grids not fetched")
CITIES = {"Warszawa": (52.23, 21.01), "Krakow": (50.06, 19.94), "Gdansk": (54.35, 18.65), "Ladek-Zdroj": (50.3216, 16.8709)}


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """Tiny grids with planar values, so bilinear interpolation must be exact."""
    nodes = [(50 + i / 100, 17 + j / 100) for i in range(5) for j in range(6)]
    planes = {"dh": lambda a, b: 0.15 + 0.1 * (a - 50), "2021": lambda a, b: 40 + (a - 50) + 2 * (b - 17),
              "2011": lambda a, b: 41 + (a - 50) + 2 * (b - 17)}
    src, specs = tmp_path / "src", {}
    src.mkdir()
    for k, fn in planes.items():
        raw = ("# header\r\n\r\n" + "".join(f"{a:.2f}\t{b:.2f}\t{fn(a, b):.4f}\r\n" for a, b in nodes)).encode()
        (src / f"{k}.txt").write_bytes(raw)
        specs[k] = {**ph.GRIDS[k], "file": f"{k}.txt", "sha256": hashlib.sha256(raw).hexdigest(), "nodes": len(nodes)}
    monkeypatch.setattr(ph, "GRIDS", specs)
    monkeypatch.setenv("PL_HEIGHTS_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(ph, "_cache", {})
    ph.fetch(src, log=lambda *_: None)
    return src


def test_signs_and_routes(toy):
    lat, lon = 50.013, 17.027
    z, d = 40 + 0.013 + 0.054, 0.1513
    assert ph.convert(lat, lon, 500, "ellipsoidal", "evrf2007") == pytest.approx(500 - z, abs=1e-6)
    assert ph.convert(lat, lon, 500, "ellipsoidal", "evrf2007", "2011") == pytest.approx(499 - z, abs=1e-6)
    assert ph.convert(lat, lon, 100, "kron86", "evrf2007") == pytest.approx(100 + d, abs=1e-6)
    assert ph.convert(lat, lon, 500, "ellipsoidal", "kron86") == pytest.approx(500 - z - d, abs=1e-6)


def test_every_pair_round_trips(toy):
    for a in ph.SYSTEMS:
        for b in ph.SYSTEMS:
            assert ph.convert(50.02, 17.03, ph.convert(50.02, 17.03, 123.456, a, b), b, a) == pytest.approx(123.456, abs=1e-9)


def test_outside_is_nan_and_edge_node_works(toy):
    assert np.isnan(ph.convert(17.0, 50.0, 1, "kron86", "evrf2007"))       # swapped coordinates
    assert np.isnan(ph.convert(49.995, 17.02, 1, "kron86", "evrf2007"))    # half a cell outside
    assert np.isnan(ph.convert(np.nan, 17.0, 1, "kron86", "evrf2007"))
    assert ph.convert(50.04, 17.05, 1, "kron86", "evrf2007") == pytest.approx(1.154, abs=1e-6)    # last node
    assert ph.convert(50.015, 17.05, 1, "kron86", "evrf2007") == pytest.approx(1.1515, abs=1e-6)  # on the last column


def test_arrays_keep_shape(toy):
    out = ph.convert(np.full((2, 3), 50.01), 17.01, 10.0, "kron86", "evrf2007")
    assert out.shape == (2, 3) and np.allclose(out, 10.151)


def test_changed_source_file_is_refused(toy):
    (toy / "dh.txt").write_bytes((toy / "dh.txt").read_bytes().replace(b"0.1500", b"0.1501", 1))
    with pytest.raises(ph.HeightError, match="SHA-256"):
        ph.fetch(toy, force=True, log=lambda *_: None)


def test_bad_names(toy):
    with pytest.raises(ph.HeightError):
        ph.convert(50, 17, 1, "kron60", "evrf2007")
    with pytest.raises(ph.HeightError):
        ph.convert(50, 17, 1, "ellipsoidal", "evrf2007", geoid="2001")


def test_csv(toy, tmp_path, capsys):
    a, b = tmp_path / "in.csv", tmp_path / "out.csv"
    a.write_text("name;lat;lon;h\nA;50,01;17,01;10,0\nB;17;50;10\n", encoding="utf-8")
    assert ph.main(["csv", str(a), str(b), "--from", "kron86", "--to", "evrf2007"]) == 2
    assert b.read_text(encoding="utf-8").splitlines() == ["name;lat;lon;h;h_evrf2007", "A;50,01;17,01;10,0;10.1510", "B;17;50;10;"]
    assert "outside Poland" in capsys.readouterr().err


@pytest.mark.parametrize("text, message", [
    ("nr,lat,lon,h\n1,50.01,17.01,10\n2,50.02,17.02,11,extra\n", "point 2 has a different number of fields"),
    ("lat,lon,h\n50,01,17,01,10,5\n", "point 1 has a different number of fields"),      # decimal comma in a comma file
    ("lat,lon,h\n50.01,17.01,10\n50.02,17.02,\n", "point 2: lat, lon and h must be numbers"),
    ("lat,lon,h\n50.01,17.01,nan\n", "point 1: lat, lon and h must be numbers"),
    ("lat,lon,h,h_evrf2007\n50.01,17.01,10,99\n", "already exists"),
    ("lat,lon,h\n", "no points"),
])
def test_bad_csv_leaves_the_input_untouched(toy, tmp_path, capsys, text, message):
    a = tmp_path / "in.csv"
    a.write_text(text, encoding="utf-8")
    assert ph.main(["csv", str(a), str(a), "--from", "kron86", "--to", "evrf2007"]) == 1
    assert message in capsys.readouterr().err
    assert a.read_text(encoding="utf-8") == text


def test_same_file_in_and_out(toy, tmp_path):
    a = tmp_path / "in.csv"
    a.write_text("lat,lon,h\n50.01,17.01,10\n", encoding="utf-8")
    assert ph.main(["csv", str(a), str(a), "--from", "kron86", "--to", "evrf2007"]) == 0
    assert a.read_text(encoding="utf-8") == "lat,lon,h,h_evrf2007\r\n50.01,17.01,10,10.1510\r\n".replace("\r\n", "\n")


def test_cp1250_and_damaged_grid(toy, tmp_path, capsys):
    a = tmp_path / "in.csv"
    a.write_bytes("name;lat;lon;h\nŁąka;50.01;17.01;10\n".encode("cp1250"))
    assert ph.main(["csv", str(a), str(a), "--from", "kron86", "--to", "evrf2007"]) == 1
    assert "UTF-8" in capsys.readouterr().err
    ph._cache.clear()
    f = ph.data_dir() / "dh.npz"
    f.write_bytes(f.read_bytes()[:200])
    with pytest.raises(ph.HeightError, match="damaged"):
        ph.kron86_correction(50.01, 17.01)


@real
@pytest.mark.parametrize("name, dh, z21, z11", [("Warszawa", 0.1798, 31.0330, 31.0095), ("Gdansk", 0.1639, 29.2230, 29.2402),
                                                ("Ladek-Zdroj", 0.1704, 43.0092, 43.0429)])
def test_known_values(name, dh, z21, z11):
    lat, lon = CITIES[name]
    assert ph.kron86_correction(lat, lon) == pytest.approx(dh, abs=1e-4)
    assert ph.zeta(lat, lon) == pytest.approx(z21, abs=1e-4)
    assert ph.zeta(lat, lon, "2011") == pytest.approx(z11, abs=1e-4)
