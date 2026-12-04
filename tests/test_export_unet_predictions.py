import numpy as np
import pandas as pd
import pytest
import torch

from floodmap.models.unet import UNet
from floodmap.segmentation import predict_chips
from scripts.export_unet_predictions import export

CHIPS = ["Ghana_1", "India_2"]
THRESHOLD = 0.4


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = UNet(in_channels=2, base_channels=4, depth=2)
    config = {"inputs": "s1", "in_channels": 2, "base_channels": 4, "depth": 2, "threshold": THRESHOLD}
    torch.save({"config": config, "state_dict": model.state_dict()}, tmp_path / "best.pt")
    return tmp_path / "best.pt", model.eval()


def test_export_writes_every_radar_valid_pixel_at_the_stored_threshold(tmp_path, reader, stats, checkpoint):
    path, model = checkpoint
    out = tmp_path / "predictions"
    table = export(path, out, reader, CHIPS, stats)

    assert len(table) == len(CHIPS) * (reader.size * reader.size - 1)
    assert (table["label"] == -1).any()
    np.testing.assert_array_equal(table["pred_water"], (table["p_water"] >= THRESHOLD).astype(np.int8))

    expected = dict(predict_chips(model, CHIPS, reader, stats))
    for chip_id in CHIPS:
        rows = table[table["chip_id"] == chip_id]
        at = (rows["row"].to_numpy(), rows["col"].to_numpy())
        np.testing.assert_allclose(rows["p_water"], expected[chip_id][at], rtol=0, atol=1e-6)

    saved = pd.read_parquet(out)
    assert len(saved) == len(table) and set(saved["chip_id"]) == set(CHIPS)


def test_export_refuses_to_overwrite(tmp_path, reader, stats, checkpoint):
    path, _ = checkpoint
    out = tmp_path / "predictions"
    out.mkdir()
    with pytest.raises(FileExistsError):
        export(path, out, reader, CHIPS, stats)
