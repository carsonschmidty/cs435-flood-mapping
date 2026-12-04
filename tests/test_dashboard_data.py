import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from floodmap.dashboard_data import blend_overlay, load_chip_rasters, load_prediction_map, render_s1


def write_raster(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=array.shape[0],
        height=array.shape[1],
        width=array.shape[2],
        dtype=array.dtype,
        crs="EPSG:4326",
        transform=from_origin(-65.0, -14.0, 0.00009, 0.00009),
    ) as dataset:
        dataset.write(array)


@pytest.fixture
def dashboard_data(tmp_path):
    chip_id = "Bolivia_1"
    s1 = np.array(
        [
            [[-20, -18], [-16, np.nan]],
            [[-25, -23], [-21, -19]],
        ],
        dtype=np.float32,
    )
    rasters = {
        "S1Hand": (s1, "S1Hand"),
        "LabelHand": (np.array([[1, 0], [-1, 1]], dtype=np.int16), "LabelHand"),
        "JRCWaterHand": (np.array([[0, 1], [0, 0]], dtype=np.uint8), "JRCWaterHand"),
        "S1OtsuLabelHand": (np.array([[1, 0], [1, 0]], dtype=np.uint8), "S1OtsuLabelHand"),
    }
    for folder, (array, suffix) in rasters.items():
        write_raster(tmp_path / folder / f"{chip_id}_{suffix}.tif", array)
    return tmp_path, chip_id


def test_load_chip_rasters_reads_aligned_layers_and_valid_mask(dashboard_data):
    data_dir, chip_id = dashboard_data
    result = load_chip_rasters(data_dir, chip_id)

    assert result["s1"].shape == (2, 2, 2)
    assert result["radar_valid"].tolist() == [[True, True], [True, False]]
    assert result["hand"].tolist() == [[1, 0], [-1, 1]]
    assert result["jrc"].tolist() == [[0, 1], [0, 0]]


def test_prediction_map_requires_exactly_all_radar_valid_pixels(dashboard_data):
    data_dir, chip_id = dashboard_data
    rasters = load_chip_rasters(data_dir, chip_id)
    output = data_dir / "predictions"
    partition = output / "event=Bolivia"
    partition.mkdir(parents=True)
    pd.DataFrame(
        {
            "chip_id": [chip_id] * 3,
            "row": [0, 0, 1],
            "col": [0, 1, 0],
            "p_water": [0.8, 0.2, 0.7],
            "pred_water": [1, 0, 1],
        }
    ).to_parquet(partition / "part-0.parquet", index=False)

    probability, predicted = load_prediction_map(
        output, chip_id, rasters["radar_valid"].shape, rasters["radar_valid"]
    )
    assert probability[0, 0] == pytest.approx(0.8)
    assert predicted.tolist() == [[1, 0], [1, -1]]


def test_prediction_map_rejects_missing_valid_pixel(dashboard_data):
    data_dir, chip_id = dashboard_data
    rasters = load_chip_rasters(data_dir, chip_id)
    output = data_dir / "predictions"
    partition = output / "event=Bolivia"
    partition.mkdir(parents=True)
    pd.DataFrame(
        {
            "chip_id": [chip_id],
            "row": [0],
            "col": [0],
            "p_water": [0.8],
            "pred_water": [1],
        }
    ).to_parquet(partition / "part-0.parquet", index=False)

    with pytest.raises(ValueError, match="every and only radar-valid pixel"):
        load_prediction_map(output, chip_id, rasters["radar_valid"].shape, rasters["radar_valid"])


def test_render_and_blend_overlay_keep_invalid_pixels_black():
    s1 = np.array([[[-20.0, -10.0], [-15.0, -5.0]], [[-25, -15], [-20, -10]]], dtype=np.float32)
    valid = np.array([[True, True], [True, False]])
    image = render_s1(s1, valid, "VV")

    assert image.shape == (2, 2, 3) and image.dtype == np.uint8
    assert image[1, 1].tolist() == [0, 0, 0]
    overlay = blend_overlay(
        np.full((2, 2, 3), 100, dtype=np.uint8),
        np.ones((2, 2), dtype=np.float32),
        np.array([[True, False], [False, False]]),
        (200, 0, 0),
        0.5,
    )
    assert overlay[0, 0].tolist() == [150, 50, 50]
    assert overlay[0, 1].tolist() == [100, 100, 100]
