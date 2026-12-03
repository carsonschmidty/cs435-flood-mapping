"""Where and when each hand-labeled chip was taken, for the map in the dashboard.

Each chip's centre comes from the bounds of one of its GeoTIFFs, converted to
WGS84 longitude and latitude. Its event and dates come from the dataset's
metadata GeoJSON (v1.1/Sen1Floods11_Metadata.geojson), which has one feature
per flood event with its footprint polygon and Sentinel-1 / Sentinel-2 dates.

A chip is matched to the metadata feature whose ``location`` equals the chip's
event name. Where no name matches (the dataset calls the Cambodia event
"Mekong" in its chip ids), the chip is matched to the one event footprint that
contains its centre. Nothing is guessed: a chip that cannot be located, matched
or dated keeps empty values and is listed in the issues.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform

from floodmap.data import HAND_DIR, HELD_OUT_EVENT, SPLIT_FILES, chip_event

METADATA_FILE = "v1.1/Sen1Floods11_Metadata.geojson"
CHIPS_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "chips.csv"
# Every hand-labeled chip has these rasters on the same 512 x 512 grid.
HAND_LAYERS = ("LabelHand", "S1Hand", "S2Hand", "JRCWaterHand", "S1OtsuLabelHand")
CHIP_COLUMNS = ("chip_id", "event", "date", "lon", "lat", "split", "s2_date", "metadata_location", "metadata_match")
ISSUE_COLUMNS = ("chip_id", "severity", "problem")
WGS84 = CRS.from_epsg(4326)
# Longitude/latitude axis order, the only one RFC 7946 GeoJSON allows.
_GEOJSON_WGS84 = {"urn:ogc:def:crs:OGC:1.3:CRS84", "urn:ogc:def:crs:OGC::CRS84", "EPSG:4326", "urn:ogc:def:crs:EPSG::4326"}

Ring = list[tuple[float, float]]


@dataclass(frozen=True)
class Event:
    """One flood event of the metadata GeoJSON. Dates are None when missing or unreadable."""

    location: str
    s1_date: date | None
    s2_date: date | None
    polygons: tuple[tuple[Ring, ...], ...]  # each polygon: outer ring, then holes

    def contains(self, lon: float, lat: float) -> bool:
        return any(_in_polygon(lon, lat, polygon) for polygon in self.polygons)


class Issues:
    """Problems found while building the table, one row per chip and problem."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, chip_id: str, severity: str, problem: str) -> None:
        self.rows.append({"chip_id": chip_id, "severity": severity, "problem": problem})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=list(ISSUE_COLUMNS))


def chip_center(path: Path) -> tuple[float, float]:
    """Centre of a GeoTIFF's bounds as WGS84 (longitude, latitude).

    The centre is taken in the file's own CRS and then reprojected, so a chip in
    UTM gets the geographic position of its middle. Raises ValueError if the
    file has no CRS or the result is not a valid position.
    """
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError("GeoTIFF has no coordinate reference system")
        left, bottom, right, top = src.bounds
        crs = src.crs
    x, y = (left + right) / 2, (bottom + top) / 2
    if crs == WGS84:
        lon, lat = x, y
    else:
        xs, ys = transform(crs, WGS84, [x], [y])
        lon, lat = xs[0], ys[0]
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError(f"centre ({lon}, {lat}) is not a valid longitude/latitude")
    return float(lon), float(lat)


def parse_date(value: object) -> date | None:
    """Dates in the metadata are written 2018/02/15. Anything else gives None."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip().replace("/", "-"))
    except ValueError:
        return None


def load_events(path: Path) -> list[Event]:
    """Read the flood events of the metadata GeoJSON.

    Raises ValueError if the file is not a FeatureCollection in WGS84 or a
    feature has no location name; missing dates are left as None.
    """
    with open(path) as handle:
        collection = json.load(handle)
    if collection.get("type") != "FeatureCollection":
        raise ValueError(f"{path} is not a GeoJSON FeatureCollection")
    crs_name = (collection.get("crs") or {}).get("properties", {}).get("name")
    if crs_name is not None and crs_name not in _GEOJSON_WGS84:
        raise ValueError(f"{path} uses CRS {crs_name}; expected WGS84 longitude/latitude")

    events = []
    for index, feature in enumerate(collection.get("features", [])):
        properties = feature.get("properties") or {}
        location = properties.get("location")
        if not isinstance(location, str) or not location.strip():
            raise ValueError(f"feature {index} of {path} has no location name")
        events.append(Event(location.strip(), parse_date(properties.get("s1_date")),
                            parse_date(properties.get("s2_date")), _polygons(feature.get("geometry"))))
    return events


def _polygons(geometry: dict | None) -> tuple[tuple[Ring, ...], ...]:
    if not geometry:
        return ()
    if geometry.get("type") == "Polygon":
        polygons = [geometry["coordinates"]]
    elif geometry.get("type") == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        return ()
    return tuple(tuple([(float(p[0]), float(p[1])) for p in ring] for ring in polygon) for polygon in polygons)


def _in_ring(x: float, y: float, ring: Ring) -> bool:
    """Even-odd ray casting; enough for event footprints a few degrees across."""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _in_polygon(x: float, y: float, polygon: tuple[Ring, ...]) -> bool:
    return bool(polygon) and _in_ring(x, y, polygon[0]) and not any(_in_ring(x, y, hole) for hole in polygon[1:])


def check_splits(splits: Mapping[str, Sequence[str]]) -> None:
    """Refuse split lists that list a chip twice or break the held-out-event rule.

    The lists are used as they are; this only checks them.
    """
    unknown = set(splits) - set(SPLIT_FILES)
    if unknown:
        raise ValueError(f"unknown splits: {', '.join(sorted(unknown))}")
    counts = Counter(chip for chips in splits.values() for chip in chips)
    duplicates = sorted(chip for chip, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"chips listed more than once across the splits: {', '.join(duplicates)}")
    for split, chips in splits.items():
        for chip in chips:
            if (split == "bolivia") != (chip_event(chip) == HELD_OUT_EVENT):
                raise ValueError(f"{chip} is in the {split} split; {HELD_OUT_EVENT} chips belong in the bolivia split only")


def match_event(chip_id: str, lon: float | None, lat: float | None, events: Sequence[Event]) -> tuple[Event | None, str]:
    """The metadata event of a chip and how it was found ("name" or "footprint").

    Returns (None, reason) when no single event fits.
    """
    named = [e for e in events if e.location == chip_event(chip_id)]
    if len(named) == 1:
        return named[0], "name"
    if len(named) > 1:
        return None, f"{len(named)} metadata events are named {chip_event(chip_id)!r}"
    if lon is None or lat is None:
        return None, f"no metadata event named {chip_event(chip_id)!r} and no chip location to match a footprint"
    containing = [e for e in events if e.contains(lon, lat)]
    if len(containing) == 1:
        return containing[0], "footprint"
    if not containing:
        return None, f"no metadata event named {chip_event(chip_id)!r} and no event footprint contains the chip centre"
    names = ", ".join(sorted(e.location for e in containing))
    return None, f"no metadata event named {chip_event(chip_id)!r} and the chip centre is inside several footprints ({names})"


def build_chip_table(splits: Mapping[str, Sequence[str]], tif_path: Callable[[str], Path],
                     events: Sequence[Event]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per chip of the given splits, in split order then split-file order.

    Returns (table, issues). Errors in the issues mean a chip lacks a location,
    an event or a date; warnings point at data worth a second look.
    """
    check_splits(splits)
    issues = Issues()
    rows = []
    for split in (s for s in SPLIT_FILES if s in splits):
        for chip in splits[split]:
            lon = lat = None
            try:
                lon, lat = chip_center(tif_path(chip))
            except (OSError, ValueError) as exc:  # rasterio's open errors are OSError subclasses
                issues.add(chip, "error", f"no location: {exc}")

            event, how = match_event(chip, lon, lat, events)
            if event is None:
                issues.add(chip, "error", how)
            else:
                if event.s1_date is None:
                    issues.add(chip, "error", f"metadata event {event.location!r} has no valid s1_date")
                if event.s2_date is None:
                    issues.add(chip, "warning", f"metadata event {event.location!r} has no valid s2_date")
                if how == "name" and lon is not None and event.polygons and not event.contains(lon, lat):
                    issues.add(chip, "warning", f"centre is outside the footprint of event {event.location!r}")

            rows.append({
                "chip_id": chip,
                "event": chip_event(chip),
                "date": event.s1_date.isoformat() if event and event.s1_date else None,
                "lon": lon,
                "lat": lat,
                "split": split,
                "s2_date": event.s2_date.isoformat() if event and event.s2_date else None,
                "metadata_location": event.location if event else None,
                "metadata_match": how if event else None,
            })
    table = pd.DataFrame(rows, columns=list(CHIP_COLUMNS)).astype({"lon": "float64", "lat": "float64"})
    return table, issues.frame()


def hand_tif_path(root: Path, layer: str = "LabelHand") -> Callable[[str], Path]:
    """Path of one hand-labeled raster of a chip, e.g. .../LabelHand/Ghana_1_LabelHand.tif."""
    if layer not in HAND_LAYERS:
        raise ValueError(f"unknown hand-labeled layer {layer!r}; choose from {', '.join(HAND_LAYERS)}")
    return lambda chip: root / HAND_DIR / layer / f"{chip}_{layer}.tif"
