"""Build cardinal/data/cities15000.tsv.gz from GeoNames. Run once by a maintainer.

This is a build step, not a runtime step: Cardinal ships the compact file and never
downloads it. GeoNames data is CC BY 4.0 (https://www.geonames.org/), so the output
keeps an attribution line and LICENSES.md and the README credit GeoNames.

Output columns (tab separated, no header): city name, country name, latitude,
longitude, population. Coordinates are rounded to 3 decimals (about 100 m), which is
plenty for a city lookup and keeps the file small. City sections (PPLX) and
historical, abandoned or destroyed places are dropped.

Usage: uv run python scripts/fetch_geonames.py [download_dir]
"""

import csv
import gzip
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# GeoNames feature codes we drop: section of a place, historical, abandoned, destroyed.
DROP_CODES = {"PPLX", "PPLH", "PPLQ", "PPLW"}
BASE = "https://download.geonames.org/export/dump/"
OUT = Path(__file__).resolve().parents[1] / "cardinal" / "data" / "cities15000.tsv.gz"


def fetch(name: str, folder: Path) -> Path:
    target = folder / name
    if not target.exists():
        print(f"downloading {BASE}{name}")
        urllib.request.urlretrieve(BASE + name, target)
    return target


def country_names(path: Path) -> dict[str, str]:
    # countryInfo.txt: comment lines start with '#'; column 0 is ISO code, column 4 the name.
    names = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            cols = line.split("\t")
            names[cols[0]] = cols[4]
    return names


def city_rows(zip_path: Path, countries: dict[str, str]):
    # cities15000.txt columns: 1 name, 4 latitude, 5 longitude, 7 feature code,
    # 8 country code, 14 population.
    with zipfile.ZipFile(zip_path) as archive:
        text = archive.read("cities15000.txt").decode("utf-8")
    for cols in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if cols[7] in DROP_CODES:
            continue
        country = countries.get(cols[8], cols[8])
        yield cols[1], country, f"{float(cols[4]):.3f}", f"{float(cols[5]):.3f}", cols[14]


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    countries = country_names(fetch("countryInfo.txt", folder))
    rows = sorted(city_rows(fetch("cities15000.zip", folder), countries))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 makes the gzip bytes reproducible across runs.
    with gzip.GzipFile(OUT, "wb", mtime=0) as raw, io.TextIOWrapper(raw, "utf-8") as out:
        for row in rows:
            out.write("\t".join(row) + "\n")
    print(f"wrote {len(rows)} cities to {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
