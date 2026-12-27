#!/usr/bin/env python3
"""Polish height systems: ellipsoidal (GNSS) <-> PL-EVRF2007-NH <-> PL-KRON86-NH.

Uses the official grids published by GUGiK (Head Office of Geodesy and Cartography, Poland).
The grids are not part of this repository: `fetch` downloads them from gov.pl and checks their SHA-256.

    python pl_heights.py fetch
    python pl_heights.py point 52.23 21.01 100.000 --from kron86 --to evrf2007
    python pl_heights.py csv in.csv out.csv --from ellipsoidal --to evrf2007 --epsg 2178

Sign convention (GUGiK, "Opis modeli danych", formulas 2 and 3; formula 3 is given there for PL-KRON86-NH):

    H_evrf2007 = H_kron86 + dH            dH is +0.128 ... +0.207 m everywhere in Poland
    H_evrf2007 = h_ellipsoidal - zeta     zeta = quasigeoid height above GRS80

Requires numpy. pyproj is needed only for projected input (--epsg).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

__version__ = "0.1.0"
__all__ = ["SYSTEMS", "GEOIDS", "convert", "zeta", "kron86_correction", "fetch", "HeightError"]

SOURCE_PAGE = "https://www.gov.pl/web/gugik/modele-danych"
GRIDS = {
    "dh": dict(
        file="gugik-evrf2007.txt",
        url="https://www.gov.pl/attachment/064e7327-d39e-4ddd-9838-99b186909842",
        sha256="e9d7ddd8accb81176b4ee82b328f68f47ed5ca61dcabeb552bdca992f00277ad", nodes=429385, limits=(0.10, 0.25),
        title="height difference PL-EVRF2007-NH minus PL-KRON86-NH"),
    "2021": dict(
        file="Model_quasi-geoidy-PL-geoid2021-PL-EVRF2007-NH.txt",
        url="https://www.gov.pl/attachment/a4c2acf7-5dfc-4337-ae27-5ae90c25435d",
        sha256="d695cf81c7952043bea14b2213730586d01ac538560b2e405f58d76044465ea6", nodes=962001, limits=(15.0, 60.0),
        title="quasigeoid PL-geoid2021 (in force since April 2022)"),
    "2011": dict(
        file="gugik-geoid2011-PL-EVRF2007-NH.txt",
        url="https://www.gov.pl/attachment/c4ebcdef-84d9-4583-8b8f-f76590f6e93d",
        sha256="9d1ea78237ad83ba0d6978f7bd82a786147206a127cdd945e60e7f343c50a216", nodes=429385, limits=(15.0, 60.0),
        title="quasigeoid PL-geoid-2011 (previous model)"),
}
SYSTEMS = ("ellipsoidal", "evrf2007", "kron86")
GEOIDS = ("2021", "2011")

# one common 0.01 degree lattice for all grids: rows go north from 48 N, columns go east from 13 E
LAT0, LON0, PER_DEG, SHAPE = 48.0, 13.0, 100, (801, 1201)
_cache: dict = {}


class HeightError(Exception):
    """Missing or damaged grid, or a request that cannot be answered."""


def data_dir() -> Path:
    return Path(os.environ.get("PL_HEIGHTS_DATA") or Path.home() / ".pl_heights")


# ------------------------------------------------------------------------------------------ grids
def _parse(raw: bytes, spec: dict) -> np.ndarray:
    """GUGiK text file (latitude, longitude, value) -> lattice in metres, NaN where the model has no node."""
    rows = [ln.split()[:3] for ln in raw.splitlines() if ln.strip()[:1].isdigit()]
    a = np.array(rows, dtype="S16").astype(float)
    if len(a) != spec["nodes"]:
        raise HeightError(f"{spec['file']}: {len(a)} nodes, expected {spec['nodes']}")
    i, j = (a[:, 0] - LAT0) * PER_DEG, (a[:, 1] - LON0) * PER_DEG
    r, c = np.rint(i).astype(int), np.rint(j).astype(int)
    if max(np.abs(i - r).max(), np.abs(j - c).max()) > 1e-4 or min(r.min(), c.min()) < 0 \
            or r.max() >= SHAPE[0] or c.max() >= SHAPE[1]:
        raise HeightError(f"{spec['file']}: nodes are not on the expected 0.01 degree lattice")
    lo, hi = spec["limits"]
    if a[:, 2].min() < lo or a[:, 2].max() > hi:
        raise HeightError(f"{spec['file']}: values outside {lo} ... {hi} m")
    grid = np.full(SHAPE, np.nan)
    grid[r, c] = a[:, 2]
    if np.isfinite(grid).sum() != len(a):
        raise HeightError(f"{spec['file']}: duplicated nodes")
    return grid


def fetch(from_dir: str | os.PathLike | None = None, force: bool = False, log=print) -> Path:
    """Download the grids (or read them from a folder), verify them and store them as small .npz files."""
    out = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    for key, spec in GRIDS.items():
        target = out / f"{key}.npz"
        if target.exists() and not force:
            log(f"{key}: already in {out}")
            continue
        if from_dir is not None:
            raw = (Path(from_dir) / spec["file"]).read_bytes()
        else:
            log(f"{key}: downloading {spec['file']} from gov.pl ...")
            req = urllib.request.Request(spec["url"], headers={"User-Agent": f"pl-heights/{__version__}"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                raw = resp.read()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != spec["sha256"]:
            raise HeightError(f"{spec['file']}: SHA-256 {digest} is not the expected {spec['sha256']}. "
                              f"GUGiK may have replaced the file; check {SOURCE_PAGE}")
        grid = _parse(raw, spec)
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, grid=np.where(np.isfinite(grid), np.rint(grid * 1e4), -2 ** 31).astype(np.int32),
                            sha256=digest)
        os.replace(tmp, target)
        log(f"{key}: ok, {spec['title']}")
    _cache.clear()
    return out


def _grid(key: str) -> np.ndarray:
    if key not in _cache:
        path = data_dir() / f"{key}.npz"
        if not path.exists():
            raise HeightError(f"grid '{key}' not found in {data_dir()}; run: python pl_heights.py fetch")
        try:
            with np.load(path, allow_pickle=False) as z:
                digest, raw = str(z["sha256"]), z["grid"]
        except (zipfile.BadZipFile, EOFError, KeyError, ValueError):
            raise HeightError(f"{path} is damaged; run: python pl_heights.py fetch --force") from None
        if digest != GRIDS[key]["sha256"]:
            raise HeightError(f"{path} was built from another file; run: python pl_heights.py fetch --force")
        _cache[key] = np.where(raw == -2 ** 31, np.nan, raw / 1e4)
    return _cache[key]


def _interpolate(key: str, lat, lon) -> np.ndarray:
    """Bilinear interpolation, as recommended by GUGiK. NaN when a corner that matters has no value."""
    g = _grid(key)
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    y, x = (lat - LAT0) * PER_DEG, (lon - LON0) * PER_DEG
    inside = (y >= 0) & (y <= SHAPE[0] - 1) & (x >= 0) & (x <= SHAPE[1] - 1)   # False for NaN input
    y, x = np.where(inside, y, 0.0), np.where(inside, x, 0.0)
    r = np.minimum(np.floor(y).astype(int), SHAPE[0] - 2)
    c = np.minimum(np.floor(x).astype(int), SHAPE[1] - 2)
    v, u = y - r, x - c
    val = np.zeros(lat.shape)
    for dr, dc, w in ((0, 0, (1 - v) * (1 - u)), (0, 1, (1 - v) * u), (1, 0, v * (1 - u)), (1, 1, v * u)):
        # a corner with (almost) no weight must not spoil a point lying on a node or a grid line
        val = val + np.where(w > 1e-9, w * g[r + dr, c + dc], 0.0)
    return np.where(inside, val, np.nan)


# -------------------------------------------------------------------------------------------- API
def kron86_correction(lat, lon):
    """dH [m] to ADD to a PL-KRON86-NH height to get PL-EVRF2007-NH. NaN outside Poland and its ~5 km margin."""
    return _interpolate("dh", lat, lon)[()]


def zeta(lat, lon, geoid: str = "2021"):
    """Quasigeoid height [m] above GRS80, referred to PL-EVRF2007-NH. NaN outside Poland and its ~5 km margin.

    The 2021 file also covers a wider rectangle, but only Poland was fitted to GNSS/levelling data,
    so the rest is masked out here.
    """
    if geoid not in GEOIDS:
        raise HeightError(f"geoid must be one of {GEOIDS}, not {geoid!r}")
    z = _interpolate(geoid, lat, lon)
    if geoid == "2021":
        z = np.where(np.isfinite(_interpolate("dh", lat, lon)), z, np.nan)
    return z[()]


def convert(lat, lon, h, src: str, dst: str, geoid: str = "2021"):
    """Convert heights [m]. lat/lon in decimal degrees (ETRS89 / WGS84). Scalars or numpy arrays."""
    for name in (src, dst):
        if name not in SYSTEMS:
            raise HeightError(f"height system must be one of {SYSTEMS}, not {name!r}")
    if geoid not in GEOIDS:
        raise HeightError(f"geoid must be one of {GEOIDS}, not {geoid!r}")
    h = np.asarray(h, float)
    if src == dst:
        return h[()]
    # everything goes through PL-EVRF2007-NH
    if src == "kron86":
        h = h + kron86_correction(lat, lon)
    elif src == "ellipsoidal":
        h = h - zeta(lat, lon, geoid)
    if dst == "kron86":
        h = h - kron86_correction(lat, lon)
    elif dst == "ellipsoidal":
        h = h + zeta(lat, lon, geoid)
    return np.asarray(h)[()]


# -------------------------------------------------------------------------------------------- CLI
def _to_latlon(epsg: int, north, east):
    try:
        import pyproj
    except ImportError:
        raise HeightError("--epsg needs pyproj: pip install pyproj") from None
    try:
        crs = pyproj.CRS.from_epsg(epsg)
    except pyproj.exceptions.CRSError:
        raise HeightError(f"EPSG:{epsg} is not known") from None
    if not crs.is_projected:
        raise HeightError(f"EPSG:{epsg} is not a projected system; leave --epsg out for latitude/longitude")
    lon, lat = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True).transform(east, north)
    return lat, lon


def _run_csv(a) -> int:
    first, second = ("north", "east") if a.epsg else ("lat", "lon")
    col = f"h_{a.dst}"
    with open(a.input, newline="", encoding="utf-8-sig") as f:
        dialect = csv.Sniffer().sniff(f.readline(), ",;\t")
        f.seek(0)
        reader = csv.DictReader(f, delimiter=dialect.delimiter)
        fields, rows = list(reader.fieldnames or []), list(reader)
    missing = [c for c in (first, second, "h") if c not in fields]
    if missing:
        raise HeightError(f"{a.input}: missing column(s) {', '.join(missing)}; found {', '.join(fields)}")
    if col in fields:
        raise HeightError(f"{a.input}: column {col} already exists; rename or remove it")
    values = []
    for n, r in enumerate(rows, 1):   # everything is checked before the output file is opened
        if None in r or None in r.values():
            raise HeightError(f"{a.input}: point {n} has a different number of fields than the header")
        try:
            v = [float(r[c].replace(",", ".")) for c in (first, second, "h")]
        except ValueError:
            v = [np.nan]
        if not np.all(np.isfinite(v)):
            raise HeightError(f"{a.input}: point {n}: {first}, {second} and h must be numbers")
        values.append(v)
    if not values:
        raise HeightError(f"{a.input}: no points")
    p, q, h = np.array(values).T
    lat, lon = _to_latlon(a.epsg, p, q) if a.epsg else (p, q)
    res = np.atleast_1d(convert(lat, lon, h, a.src, a.dst, a.geoid))
    tmp = Path(f"{a.output}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields + [col], delimiter=dialect.delimiter)
        w.writeheader()
        for r, v in zip(rows, res):
            w.writerow({**r, col: f"{v:.4f}" if np.isfinite(v) else ""})
    os.replace(tmp, a.output)
    bad = int((~np.isfinite(res)).sum())
    print(f"{len(rows)} points, {a.src} -> {a.dst}, written to {a.output}")
    if bad:
        print(f"WARNING: {bad} point(s) outside Poland left empty; check the order of coordinates", file=sys.stderr)
    return 2 if bad else 0


def _run_point(a) -> int:
    if not np.all(np.isfinite([a.lat, a.lon, a.h])):
        raise HeightError("coordinates and height must be numbers")
    lat, lon = _to_latlon(a.epsg, a.lat, a.lon) if a.epsg else (a.lat, a.lon)
    res = convert(lat, lon, a.h, a.src, a.dst, a.geoid)
    if not np.isfinite(res):
        raise HeightError(f"point {lat:.5f} N {lon:.5f} E is outside Poland; check the order of coordinates")
    used = f", geoid {a.geoid}" if "ellipsoidal" in (a.src, a.dst) else ""
    print(f"{a.src} {a.h:.4f} m -> {a.dst} {res:.4f} m   (difference {res - a.h:+.4f} m{used})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pl_heights", description="Convert heights between Polish height systems.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the official grids from gov.pl")
    f.add_argument("--from-dir", help="read the GUGiK text files from this folder instead of downloading them")
    f.add_argument("--force", action="store_true", help="build the grids again")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--from", dest="src", choices=SYSTEMS, required=True)
    common.add_argument("--to", dest="dst", choices=SYSTEMS, required=True)
    common.add_argument("--geoid", choices=GEOIDS, default="2021", help="quasigeoid model (default: 2021)")
    common.add_argument("--epsg", type=int, help="coordinates are projected, e.g. 2176-2179 (PL-2000) or 2180 (PL-1992)")
    p = sub.add_parser("point", parents=[common], help="convert one height")
    p.add_argument("lat", type=float, help="latitude, or northing (Polish X) with --epsg")
    p.add_argument("lon", type=float, help="longitude, or easting (Polish Y) with --epsg")
    p.add_argument("h", type=float)
    c = sub.add_parser("csv", parents=[common], help="convert a file with columns lat,lon,h (or north,east,h with --epsg)")
    c.add_argument("input")
    c.add_argument("output")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fetch":
            print(f"grids are in {fetch(a.from_dir, a.force)}")
            return 0
        return _run_csv(a) if a.cmd == "csv" else _run_point(a)
    except UnicodeDecodeError:
        print("error: the CSV file must be saved as UTF-8", file=sys.stderr)
        return 1
    except (HeightError, OSError, csv.Error, http.client.HTTPException) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
