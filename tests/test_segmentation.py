import numpy as np
import pytest
import torch

from floodmap.models.unet import UNet
from floodmap.segmentation import ChipDataset, load_unet, model_input, predict_chips

CHIPS = ["Ghana_1", "India_2"]


def test_model_input_is_standardized_with_gaps_filled(reader, stats):
    s1 = reader.s1("Ghana_1")
    x = model_input(s1, stats)
    assert x.shape == (2, reader.size, reader.size) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert x[0, 0, 0] == 0.0  # the pixel without radar becomes the band mean
    assert model_input(s1, stats, reader.s2("Ghana_1")).shape == (15, reader.size, reader.size)


def test_whole_chips_come_back_in_order_with_their_masks(reader, stats):
    dataset = ChipDataset(CHIPS, reader, stats)
    assert len(dataset) == 2
    x, target, valid = dataset[1]
    assert x.shape == (2, reader.size, reader.size)
    assert valid.dtype == torch.bool and int(valid.sum()) == reader.valid_per_chip
    assert not valid[0, 0] and not valid[-1].any()
    np.testing.assert_array_equal(target.numpy(), reader.label("India_2") == 1)


def test_training_crops_keep_input_target_and_mask_aligned(reader, stats):
    np.random.seed(0)
    dataset = ChipDataset(CHIPS, reader, stats, crop=8, repeats=3)
    assert len(dataset) == 6
    # Water is where VH is below -14 dB; the same cut-off in standardized units.
    cutoff = (-14 - stats.s1.mean[1]) / stats.s1.std[1]
    for index in range(len(dataset)):
        x, target, valid = dataset[index]
        assert x.shape == (2, 8, 8) and target.shape == valid.shape == (8, 8)
        # However the crop was turned or flipped, the three still describe the same pixels.
        assert torch.equal((x[1] < cutoff)[valid], target.bool()[valid])


def test_sentinel2_needs_hand_labeled_chips(reader, stats):
    reader.weak = True
    with pytest.raises(ValueError):
        ChipDataset(CHIPS, reader, stats, use_s2=True)


def test_checkpoint_round_trip_and_chip_scoring(tmp_path, reader, stats):
    torch.manual_seed(0)
    model = UNet(in_channels=2, base_channels=4, depth=2)
    config = {"inputs": "s1", "in_channels": 2, "base_channels": 4, "depth": 2, "threshold": 0.5}
    torch.save({"config": config, "state_dict": model.state_dict()}, tmp_path / "best.pt")

    loaded, loaded_config = load_unet(tmp_path / "best.pt")
    assert loaded_config == config and not loaded.training

    expected = dict(predict_chips(model, CHIPS, reader, stats))
    for chip_id, probability in predict_chips(loaded, CHIPS, reader, stats, batch_size=1):
        assert probability.shape == (reader.size, reader.size)
        assert probability.min() >= 0 and probability.max() <= 1
        np.testing.assert_allclose(probability, expected[chip_id], atol=1e-6)
