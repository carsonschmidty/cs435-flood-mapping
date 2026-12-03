import json
import math

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from floodmap.locations import (
    CHIP_COLUMNS,
    CHIPS_PATH,
    build_chip_table,
    check_splits,
    chip_center,
    hand_tif_path,
    load_events,
    match_event,
    parse_date,
)

MERCATOR_RADIUS = 6378137.0


def write_chip(path, crs="EPSG:4326", west=0.0, north=1.0, pixel=0.001, size=10):
    """A one-band GeoTIFF whose bounds are west..west+size*pixel by north-size*pixel..north."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "count": 1, "height": size, "width": size, "dtype": "int16",
               "transform": from_origin(west, north, pixel, pixel)}
    if crs is not None:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((1, size, size), dtype=np.int16))
    return path


def square(lon0, lat0, lon1, lat1):
    return {"type": "Polygon", "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]}


def feature(location, geometry, s1_date="2018/09/18", s2_date="2018/09/19"):
    properties = {"location": location}
    if s1_date is not None:
        properties["s1_date"] = s1_date
    if s2_date is not None:
        properties["s2_date"] = s2_date
    return {"type": "Feature", "properties": properties, "geometry": geometry}


def write_metadata(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "name": "Sen1Floods11_Metadata", "features": features}))
    return path


@pytest.fixture
def events(tmp_path):
    """Ghana and Bolivia are named like their chips; Cambodia is the event the chip ids call Mekong."""
    return load_events(write_metadata(tmp_path / "meta.geojson", [
        feature("Ghana", square(-1, 9, 1, 11)),
        feature("Bolivia", square(-66, -16, -64, -14), "2018/02/15", "2018/02/15"),
        feature("Cambodia", square(104, 10, 106, 12), "2018/08/05", "2018/08/04"),
    ]))


def chip_tifs(tmp_path, centres):
    """Write one chip per (chip id -> (lon, lat) centre) and return a path lookup."""
    for chip, (lon, lat) in centres.items():
        write_chip(tmp_path / f"{chip}.tif", west=lon - 0.005, north=lat + 0.005)
    return lambda chip: tmp_path / f"{chip}.tif"


# 1. Coordinates from GeoTIFF bounds


def test_centre_is_the_middle_of_the_bounds(tmp_path):
    path = write_chip(tmp_path / "chip.tif", west=10.0, north=5.0, pixel=0.01, size=20)
    assert chip_center(path) == pytest.approx((10.1, 4.9))


def test_centre_of_a_southern_western_chip_keeps_its_signs(tmp_path):
    path = write_chip(tmp_path / "chip.tif", west=-65.2, north=-14.8, pixel=0.0001, size=512)
    lon, lat = chip_center(path)
    assert lon == pytest.approx(-65.2 + 0.0256) and lat == pytest.approx(-14.8 - 0.0256)


# 2. Coordinate reference system conversion


def test_utm_chip_is_converted_to_longitude_latitude(tmp_path):
    # UTM zone 31N is centred on 3 degrees east; easting 500 km on the equator is (3, 0) exactly.
    path = write_chip(tmp_path / "utm.tif", crs="EPSG:32631", west=500_000 - 2560, north=2560, pixel=10, size=512)
    assert chip_center(path) == pytest.approx((3.0, 0.0), abs=1e-9)


def test_web_mercator_chip_matches_the_closed_form_inverse(tmp_path):
    x, y = 1_000_000.0, 2_000_000.0
    path = write_chip(tmp_path / "merc.tif", crs="EPSG:3857", west=x - 500, north=y + 500, pixel=10, size=100)
    lon, lat = chip_center(path)
    assert lon == pytest.approx(math.degrees(x / MERCATOR_RADIUS), abs=1e-9)
    assert lat == pytest.approx(math.degrees(math.atan(math.sinh(y / MERCATOR_RADIUS))), abs=1e-9)


def test_chip_without_crs_is_refused(tmp_path):
    path = write_chip(tmp_path / "nocrs.tif", crs=None)
    with pytest.raises(ValueError, match="no coordinate reference system"):
        chip_center(path)


# 3. Matching chip ids to metadata events


def test_dates_are_read_from_the_metadata_format():
    assert parse_date("2018/02/15").isoformat() == "2018-02-15"
    assert parse_date("2018-02-15").isoformat() == "2018-02-15"
    for bad in (None, "", "2018/13/01", "Feb 2018", 20180215):
        assert parse_date(bad) is None


def test_chips_match_their_event_by_name(events):
    event, how = match_event("Ghana_1", 0.0, 10.0, events)
    assert (event.location, how) == ("Ghana", "name")
    assert event.s1_date.isoformat() == "2018-09-18" and event.s2_date.isoformat() == "2018-09-19"


def test_name_match_does_not_depend_on_location(events):
    # A missing location must not stop a chip from getting its event and date.
    event, how = match_event("Bolivia_7", None, None, events)
    assert (event.location, how) == ("Bolivia", "name")


def test_mekong_chips_match_the_cambodia_footprint(events):
    event, how = match_event("Mekong_5", 105.0, 11.0, events)
    assert (event.location, how) == ("Cambodia", "footprint")


def test_event_without_name_or_footprint_is_not_guessed(events):
    event, reason = match_event("Mekong_5", 50.0, 50.0, events)
    assert event is None and "no event footprint contains" in reason
    event, reason = match_event("Mekong_5", None, None, events)
    assert event is None and "no chip location" in reason


def test_table_rows_carry_their_own_event_split_and_dates(tmp_path, events):
    tif = chip_tifs(tmp_path, {"Ghana_1": (0.0, 10.0), "Mekong_5": (105.0, 11.0), "Bolivia_7": (-65.0, -15.0)})
    table, issues = build_chip_table({"train": ["Ghana_1", "Mekong_5"], "bolivia": ["Bolivia_7"]}, tif, events)
    assert issues.empty
    rows = table.set_index("chip_id")
    assert rows.loc["Ghana_1", ["event", "date", "s2_date", "split"]].tolist() == ["Ghana", "2018-09-18", "2018-09-19", "train"]
    assert rows.loc["Mekong_5", ["event", "metadata_location", "metadata_match", "date"]].tolist() == \
        ["Mekong", "Cambodia", "footprint", "2018-08-05"]
    assert rows.loc["Bolivia_7", ["split", "date"]].tolist() == ["bolivia", "2018-02-15"]
    assert rows.loc["Bolivia_7", "lon"] == pytest.approx(-65.0) and rows.loc["Bolivia_7", "lat"] == pytest.approx(-15.0)


# 4. Missing or invalid metadata


def test_missing_raster_and_unmatched_event_are_reported_not_filled(tmp_path, events):
    tif = chip_tifs(tmp_path, {"Ghana_1": (0.0, 10.0), "Somalia_3": (45.0, 2.0)})
    splits = {"train": ["Ghana_1", "Ghana_2", "Somalia_3"]}
    table, issues = build_chip_table(splits, tif, events)
    rows = table.set_index("chip_id")
    assert rows.loc["Ghana_2", ["lon", "lat"]].isna().all()
    assert rows.loc["Ghana_2", "date"] == "2018-09-18"  # its event is known from the name
    assert pd.isna(rows.loc["Somalia_3", "date"]) and pd.isna(rows.loc["Somalia_3", "metadata_location"])
    assert rows.loc["Somalia_3", "lon"] == pytest.approx(45.0)
    errors = issues[issues["severity"] == "error"]
    assert set(errors["chip_id"]) == {"Ghana_2", "Somalia_3"}
    assert errors.set_index("chip_id").loc["Ghana_2", "problem"].startswith("no location")


def test_missing_and_malformed_dates_are_reported(tmp_path):
    events = load_events(write_metadata(tmp_path / "meta.geojson", [
        feature("Ghana", square(-1, 9, 1, 11), s1_date=None),
        feature("Spain", square(-2, 38, 0, 40), s1_date="2019/09/17", s2_date="not a date"),
    ]))
    tif = chip_tifs(tmp_path, {"Ghana_1": (0.0, 10.0), "Spain_2": (-1.0, 39.0)})
    table, issues = build_chip_table({"train": ["Ghana_1", "Spain_2"]}, tif, events)
    rows = table.set_index("chip_id")
    assert pd.isna(rows.loc["Ghana_1", "date"]) and rows.loc["Spain_2", "date"] == "2019-09-17"
    assert pd.isna(rows.loc["Spain_2", "s2_date"])
    found = {(r.chip_id, r.severity) for r in issues.itertuples()}
    assert ("Ghana_1", "error") in found and ("Spain_2", "warning") in found


def test_chip_outside_its_named_footprint_is_a_warning(tmp_path, events):
    tif = chip_tifs(tmp_path, {"Ghana_1": (20.0, 10.0)})
    table, issues = build_chip_table({"train": ["Ghana_1"]}, tif, events)
    assert table.loc[0, "date"] == "2018-09-18"
    assert issues[["severity"]].squeeze() == "warning" and "outside the footprint" in issues.loc[0, "problem"]


def test_metadata_must_be_a_wgs84_feature_collection_with_names(tmp_path):
    path = tmp_path / "meta.geojson"
    path.write_text(json.dumps({"type": "Feature"}))
    with pytest.raises(ValueError, match="FeatureCollection"):
        load_events(path)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [],
                                "crs": {"type": "name", "properties": {"name": "EPSG:3857"}}}))
    with pytest.raises(ValueError, match="expected WGS84"):
        load_events(path)
    write_metadata(path, [feature("", square(0, 0, 1, 1))])
    with pytest.raises(ValueError, match="no location name"):
        load_events(path)


# 5. Duplicates


def test_chip_listed_twice_is_refused():
    with pytest.raises(ValueError, match="more than once.*Ghana_1"):
        check_splits({"train": ["Ghana_1"], "valid": ["Ghana_1"]})
    with pytest.raises(ValueError, match="more than once"):
        check_splits({"train": ["Ghana_1", "Ghana_1"]})


def test_bolivia_split_boundary_is_checked_not_changed():
    with pytest.raises(ValueError, match="bolivia split only"):
        check_splits({"train": ["Bolivia_1"], "bolivia": []})
    with pytest.raises(ValueError, match="bolivia split only"):
        check_splits({"bolivia": ["Ghana_1"]})
    with pytest.raises(ValueError, match="unknown splits"):
        check_splits({"weak": ["Ghana_1"]})


def test_two_metadata_events_with_one_name_are_ambiguous(tmp_path):
    events = load_events(write_metadata(tmp_path / "meta.geojson", [
        feature("Ghana", square(-1, 9, 1, 11)), feature("Ghana", square(-1, 9, 1, 11), s1_date="2019/01/01"),
    ]))
    event, reason = match_event("Ghana_1", 0.0, 10.0, events)
    assert event is None and "2 metadata events" in reason


def test_overlapping_footprints_are_ambiguous(tmp_path):
    events = load_events(write_metadata(tmp_path / "meta.geojson", [
        feature("Cambodia", square(104, 10, 106, 12)), feature("Vietnam", square(105, 10, 107, 12)),
    ]))
    event, reason = match_event("Mekong_5", 105.5, 11.0, events)
    assert event is None and "several footprints" in reason


# 6. Output schema


def test_output_schema(tmp_path, events):
    tif = chip_tifs(tmp_path, {"Ghana_1": (0.0, 10.0)})
    table, issues = build_chip_table({"train": ["Ghana_1", "Ghana_2"]}, tif, events)
    assert tuple(table.columns) == CHIP_COLUMNS
    assert tuple(table.columns[:5]) == ("chip_id", "event", "date", "lon", "lat")
    assert table["lon"].dtype == "float64" and table["lat"].dtype == "float64"
    assert list(issues.columns) == ["chip_id", "severity", "problem"]

    out = tmp_path / "chips.csv"
    table.to_csv(out, index=False, float_format="%.6f")
    back = pd.read_csv(out)
    assert tuple(back.columns) == CHIP_COLUMNS and back["lon"].dtype == "float64"


def test_hand_tif_path_follows_the_bucket_layout(tmp_path):
    path = hand_tif_path(tmp_path, "S1Hand")("Ghana_1")
    assert path == tmp_path / "v1.1/data/flood_events/HandLabeled/S1Hand/Ghana_1_S1Hand.tif"
    with pytest.raises(ValueError, match="unknown hand-labeled layer"):
        hand_tif_path(tmp_path, "S1Weak")


# 7. Coverage of every hand-labeled chip


def test_every_split_chip_gets_exactly_one_row_in_split_order(tmp_path, events):
    splits = {"train": ["Ghana_2", "Ghana_1"], "valid": ["Ghana_3"], "test": ["Mekong_4"], "bolivia": ["Bolivia_5"]}
    tif = chip_tifs(tmp_path, {"Ghana_1": (0, 10), "Ghana_2": (0, 10), "Ghana_3": (0, 10),
                               "Mekong_4": (105, 11), "Bolivia_5": (-65, -15)})
    table, issues = build_chip_table(splits, tif, events)
    assert issues.empty
    assert table["chip_id"].tolist() == ["Ghana_2", "Ghana_1", "Ghana_3", "Mekong_4", "Bolivia_5"]
    assert table["split"].tolist() == ["train", "train", "valid", "test", "bolivia"]
    assert table[["date", "lon", "lat"]].notna().all().all()


def test_committed_chip_table_covers_every_hand_labeled_chip():
    """artifacts/chips.csv comes from scripts/chip_metadata.py on the full hand-labeled set."""
    table = pd.read_csv(CHIPS_PATH)
    assert tuple(table.columns) == CHIP_COLUMNS
    assert table["chip_id"].is_unique
    assert table["split"].value_counts().to_dict() == {"train": 252, "test": 90, "valid": 89, "bolivia": 15}
    assert (table["split"] == "bolivia").equals(table["event"] == "Bolivia")
    assert table[["event", "date", "lon", "lat"]].notna().all().all()
    assert table["lon"].between(-180, 180).all() and table["lat"].between(-90, 90).all()
