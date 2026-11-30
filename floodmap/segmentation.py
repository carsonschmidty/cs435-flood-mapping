"""Chip datasets and whole-chip prediction for the segmentation models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from floodmap.data import ChipReader, valid_mask
from floodmap.normalize import NormStats
from floodmap.models.unet import UNet


def model_input(s1: np.ndarray, stats: NormStats, s2: np.ndarray | None = None) -> np.ndarray:
    """Standardized network input, float32 (2 or 15, H, W).

    Missing radar pixels become 0, the band mean after standardization; they
    are excluded from the loss and from scoring through the valid mask.
    """
    x = stats.s1.standardize(s1)
    if s2 is not None:
        x = np.concatenate([x, stats.s2.standardize(s2)])
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


class ChipDataset(Dataset):
    """Chips as (input, target, valid) tensors.

    With `crop`, each item is a random crop with random flips and quarter
    turns, and every chip appears `repeats` times per epoch. Without it, items
    are whole chips in order, for validation.
    """

    def __init__(
        self,
        chip_ids: list[str],
        reader: ChipReader,
        stats: NormStats,
        use_s2: bool = False,
        crop: int | None = None,
        repeats: int = 1,
    ):
        if use_s2 and reader.weak:
            raise ValueError("Sentinel-2 imagery is only used with the hand-labeled chips")
        self.chip_ids, self.reader, self.stats = chip_ids, reader, stats
        self.use_s2, self.crop, self.repeats = use_s2, crop, repeats

    def __len__(self) -> int:
        return len(self.chip_ids) * self.repeats

    def __getitem__(self, index: int):
        chip_id = self.chip_ids[index % len(self.chip_ids)]
        s1 = self.reader.s1(chip_id)
        label = self.reader.label(chip_id)
        x = model_input(s1, self.stats, self.reader.s2(chip_id) if self.use_s2 else None)
        valid = valid_mask(label, s1)
        target = (label == 1).astype(np.float32)

        if self.crop is not None:
            height, width = label.shape
            top = np.random.randint(0, height - self.crop + 1)
            left = np.random.randint(0, width - self.crop + 1)
            window = (slice(top, top + self.crop), slice(left, left + self.crop))
            x, target, valid = x[(slice(None), *window)], target[window], valid[window]
            turns = np.random.randint(4)
            x, target, valid = np.rot90(x, turns, (1, 2)), np.rot90(target, turns), np.rot90(valid, turns)
            if np.random.rand() < 0.5:
                x, target, valid = x[:, :, ::-1], target[:, ::-1], valid[:, ::-1]

        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(target)),
            torch.from_numpy(np.ascontiguousarray(valid)),
        )


def load_unet(checkpoint: str | Path, device: str | torch.device = "cpu") -> tuple[UNet, dict]:
    """Rebuild a trained U-Net from a checkpoint written by scripts/train_unet.py.

    Returns the model in eval mode and its config; config["inputs"] is "s1" or
    "s1s2" and config["threshold"] is the validation-chosen decision threshold.
    """
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = saved["config"]
    model = UNet(config["in_channels"], config["base_channels"], config["depth"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), config


@torch.no_grad()
def predict_chips(
    model: torch.nn.Module,
    chip_ids: list[str],
    reader: ChipReader,
    stats: NormStats,
    use_s2: bool = False,
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (chip id, water probability map) for whole chips."""
    model.eval()
    for start in range(0, len(chip_ids), batch_size):
        batch_ids = chip_ids[start : start + batch_size]
        inputs = [model_input(reader.s1(c), stats, reader.s2(c) if use_s2 else None) for c in batch_ids]
        logits = model(torch.from_numpy(np.stack(inputs)).to(device))
        probs = torch.sigmoid(logits[:, 0]).float().cpu().numpy()
        yield from zip(batch_ids, probs)
