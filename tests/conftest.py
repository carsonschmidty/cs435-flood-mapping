"""Shared fixtures. Nothing in the tests needs the dataset."""

import numpy as np
import pytest

from floodmap.normalize import NormStats


class FakeReader:
    """Stands in for ChipReader with small random chips.

    Water is wherever VH is dark, every chip has one pixel without radar and
    one unlabeled row, so the valid-pixel rule has something to do.
    """

    weak = False
    size = 16

    def _rng(self, chip_id: str, salt: int) -> np.random.Generator:
        return np.random.default_rng([int(chip_id.split("_")[1]), salt])

    def s1(self, chip_id: str) -> np.ndarray:
        s1 = self._rng(chip_id, 0).normal(-12, 5, size=(2, self.size, self.size)).astype(np.float32)
        s1[0, 0, 0] = np.nan
        return s1

    def s2(self, chip_id: str) -> np.ndarray:
        return self._rng(chip_id, 1).uniform(1, 3000, size=(13, self.size, self.size)).astype(np.float32)

    def label(self, chip_id: str) -> np.ndarray:
        label = (self.s1(chip_id)[1] < -14).astype(np.int8)
        label[-1] = -1
        return label

    def permanent_water(self, chip_id: str) -> np.ndarray:
        return self._rng(chip_id, 2).random((self.size, self.size)) < 0.1

    @property
    def valid_per_chip(self) -> int:
        return self.size * (self.size - 1) - 1  # all but the unlabeled row and the radar gap


@pytest.fixture
def reader() -> FakeReader:
    return FakeReader()


@pytest.fixture
def stats() -> NormStats:
    return NormStats.load()
