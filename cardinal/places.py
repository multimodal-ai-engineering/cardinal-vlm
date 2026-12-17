"""Offline reverse geocoding to city level, from a bundled GeoNames file.

The file lists places with 15,000 or more people (GeoNames cities15000, CC BY 4.0),
built by scripts/fetch_geonames.py. The rule for a photo's place:
1. If any listed places lie within MERGE_KM, take the one with the most people.
   GeoNames lists city districts and suburbs as places of their own; this rule names
   the city instead, which is also the coarser and safer answer.
2. Else take the nearest place within MAX_KM.
3. Else say nothing.
Nothing finer than a city name leaves this module, and cards only use it when the
user passes `--places`.
"""

import gzip
from functools import lru_cache
from importlib import resources

import numpy as np

EARTH_RADIUS_KM = 6371.0
MERGE_KM = 15.0
MAX_KM = 50.0
ATTRIBUTION = "Place names: GeoNames, CC BY 4.0"


@lru_cache(maxsize=1)
def load_cities() -> tuple[list[str], np.ndarray, np.ndarray]:
    """City labels ("City, Country"), unit vectors on the sphere, populations."""
    raw = resources.files("cardinal").joinpath("data/cities15000.tsv.gz").read_bytes()
    names, coords, population = [], [], []
    for line in gzip.decompress(raw).decode("utf-8").splitlines():
        city, country, lat, lon, people = line.split("\t")
        names.append(f"{city}, {country}")
        coords.append((float(lat), float(lon)))
        population.append(int(people or 0))
    return names, _unit_vectors(np.asarray(coords)), np.asarray(population)


def _unit_vectors(lat_lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat_lon[:, 0]), np.radians(lat_lon[:, 1])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def _pick(km: np.ndarray, population: np.ndarray) -> int | None:
    near = np.flatnonzero(km <= MERGE_KM)
    if len(near):
        return int(near[np.argmax(population[near])])
    nearest = int(np.argmin(km))
    return nearest if km[nearest] <= MAX_KM else None


def nearest_cities(lat_lon: list[tuple[float, float]]) -> list[str | None]:
    """City label for each (lat, lon), or None when no city is within MAX_KM."""
    if not lat_lon:
        return []
    names, cities, population = load_cities()
    points = _unit_vectors(np.asarray(lat_lon, dtype=np.float64))
    out = []
    # Chunks keep the (points x 32k cities) matrix small.
    for start in range(0, len(points), 256):
        km = EARTH_RADIUS_KM * np.arccos(np.clip(points[start:start + 256] @ cities.T, -1, 1))
        for row in km:
            best = _pick(row, population)
            out.append(None if best is None else names[best])
    return out
