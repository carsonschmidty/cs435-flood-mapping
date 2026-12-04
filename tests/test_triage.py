import json

import numpy as np
import pandas as pd
import pytest

from floodmap.triage import triage_quality, triage_table
from scripts.triage import write_triage


def chip_table(pred: list[float], true: list[float], entropy: list[float]) -> pd.DataFrame:
    n = len(pred)
    return pd.DataFrame(
        {
            "chip_id": [f"Ghana_{i}" for i in range(n)],
            "event": "Ghana",
            "valid_px": 1000,
            "pred_flood_px": [int(p * 1000) for p in pred],
            "true_flood_frac": true,
            "pred_flood_frac": pred,
            "mean_entropy": entropy,
        }
    )


def test_chips_are_ranked_by_predicted_flooded_share_and_the_least_certain_flagged():
    chips = chip_table(pred=[0.1, 0.7, 0.4, 0.0], true=[0.2, 0.6, 0.5, 0.0], entropy=[0.05, 0.10, 0.60, 0.02])
    table, cutoff = triage_table(chips, review_share=0.25)

    assert list(table["chip_id"]) == ["Ghana_1", "Ghana_2", "Ghana_0", "Ghana_3"]
    assert list(table["rank"]) == [1, 2, 3, 4]
    assert list(table["review"]) == [False, True, False, False]
    assert 0.10 < cutoff <= 0.60
    assert list(table["true_rank"]) == [1, 2, 3, 4]


def test_chips_without_a_valid_pixel_are_left_out():
    chips = chip_table(pred=[0.3, 0.0], true=[0.3, 0.0], entropy=[0.1, 0.0])
    chips.loc[1, ["valid_px", "pred_flood_frac", "true_flood_frac", "mean_entropy"]] = [0, np.nan, np.nan, np.nan]
    table, _ = triage_table(chips)
    assert list(table["chip_id"]) == ["Ghana_0"]
    assert list(table["review"]) == [True]  # at least one chip is always flagged


def test_tied_entropies_do_not_flag_more_than_the_share():
    chips = chip_table(pred=[0.5, 0.4, 0.3, 0.2, 0.1], true=[0.5, 0.4, 0.3, 0.2, 0.1], entropy=[0.2] * 5)
    table, cutoff = triage_table(chips, review_share=0.2)
    assert int(table["review"].sum()) == 1 and cutoff == pytest.approx(0.2)


def test_quality_of_a_perfect_and_of_a_reversed_ranking():
    true = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    entropy = [0.1] * 5 + [0.9]

    table, _ = triage_table(chip_table(true, true, entropy), review_share=0.2)
    quality = triage_quality(table, top_k=3)
    assert quality["rank_correlation"] == pytest.approx(1.0)
    assert (quality["top_k"], quality["top_k_found"]) == (3, 3)
    assert quality["review_chips"] == 1 and quality["area_error"] == 0

    table, _ = triage_table(chip_table(true[::-1], true, entropy), review_share=0.2)
    quality = triage_quality(table, top_k=3)
    assert quality["rank_correlation"] == pytest.approx(-1.0)
    assert quality["top_k_found"] == 0
    assert quality["area_error_review"] == pytest.approx(0.5)  # the flagged chip: 0.0 predicted, 0.5 true


def test_most_flooded_list_shrinks_when_few_chips_are_flooded():
    table, _ = triage_table(chip_table(pred=[0.5, 0.0, 0.0], true=[0.4, 0.0, 0.0], entropy=[0.1, 0.2, 0.3]))
    quality = triage_quality(table, top_k=10)
    assert (quality["top_k"], quality["top_k_found"]) == (1, 1)


def test_write_triage_covers_every_chip_table_in_the_run(tmp_path):
    chips = chip_table(pred=[0.1, 0.7, 0.4], true=[0.2, 0.6, 0.5], entropy=[0.05, 0.10, 0.60])
    chips.to_csv(tmp_path / "chips_valid.csv", index=False)
    chips.to_csv(tmp_path / "chips_bolivia.csv", index=False)

    summary = write_triage(tmp_path)
    assert set(summary["splits"]) == {"valid", "bolivia"}
    assert json.loads((tmp_path / "triage.json").read_text()) == summary
    saved = pd.read_csv(tmp_path / "triage_bolivia.csv")
    assert list(saved["chip_id"]) == ["Ghana_1", "Ghana_2", "Ghana_0"]

    with pytest.raises(FileNotFoundError):
        write_triage(tmp_path / "missing")
