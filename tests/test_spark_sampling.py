import pytest

from floodmap.spark_sampling import source_class_fractions


def test_source_class_fractions_respect_requested_rows_mix_and_class_share():
    fractions = source_class_fractions(
        {
            ("hand", 0): 9_000_000,
            ("hand", 1): 1_000_000,
            ("weak", 0): 90_000_000,
            ("weak", 1): 10_000_000,
        },
        rows=1_000,
        water_share=0.5,
        weak_share=0.25,
    )

    assert fractions == {
        "hand_0": 375 / 9_000_000,
        "hand_1": 375 / 1_000_000,
        "weak_0": 125 / 90_000_000,
        "weak_1": 125 / 10_000_000,
    }


def test_source_class_fractions_require_each_requested_stratum():
    with pytest.raises(ValueError, match="only 10 available"):
        source_class_fractions(
            {("weak", 0): 10, ("weak", 1): 10},
            rows=30,
            water_share=0.5,
            weak_share=1.0,
        )


def test_source_class_fractions_reject_invalid_mix():
    with pytest.raises(ValueError, match="water_share"):
        source_class_fractions({}, rows=100, water_share=1.0, weak_share=0.5)
