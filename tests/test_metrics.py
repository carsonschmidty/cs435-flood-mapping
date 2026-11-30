import numpy as np
import pytest

from floodmap.metrics import ChipScores, Confusion


def test_confusion_metrics():
    c = Confusion(tp=6, fp=2, fn=4, tn=88)
    assert c.iou == pytest.approx(6 / 12)
    assert c.precision == pytest.approx(6 / 8)
    assert c.recall == pytest.approx(6 / 10)
    assert c.f1 == pytest.approx(12 / 18)
    assert np.isnan(Confusion(0, 0, 0, 10).iou)


def test_chip_scores_pool_events_and_thresholds():
    scores = ChipScores()
    # Chip A: 4 water pixels, 3 found at 0.5; 6 dry pixels, 1 false alarm.
    prob_a = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.1, 0.1, 0.3, 0.2, 0.1])
    label_a = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    permanent_a = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    # Added in two pieces, as a Parquet reader would deliver a chip split across batches.
    scores.add("Ghana_1", prob_a[:5], label_a[:5], permanent_a[:5])
    scores.add("Ghana_1", prob_a[5:], label_a[5:], permanent_a[5:])
    scores.add("India_2", np.array([0.95, 0.4, 0.05]), np.array([1, 1, 0]))

    pooled = scores.pooled(0.5)
    assert (pooled.tp, pooled.fp, pooled.fn, pooled.tn) == (4, 1, 2, 6)
    events = scores.per_event(0.5)
    assert events["Ghana"].iou == pytest.approx(3 / 5)
    assert events["India"].iou == pytest.approx(1 / 2)

    # A threshold of 0.2 recovers every water pixel at the cost of more false alarms.
    assert scores.pooled(0.2).recall == pytest.approx(1.0)
    assert scores.best_threshold() in scores.thresholds

    table = scores.chip_table(0.5).set_index("chip_id")
    assert table.loc["Ghana_1", "true_water_px"] == 4
    assert table.loc["Ghana_1", "pred_water_px"] == 4
    assert table.loc["Ghana_1", "true_flood_px"] == 3  # one water pixel is permanent water
    assert table.loc["Ghana_1", "pred_flood_px"] == 3  # 0.8, 0.6 and the false alarm at 0.7
    assert 0 < table.loc["Ghana_1", "mean_entropy"] < 1

    with pytest.raises(ValueError):
        scores.pooled(0.123)
