"""Sampling helpers for source-aware Spark model training."""

from __future__ import annotations


def source_class_fractions(
    counts: dict[tuple[str, int], int],
    rows: int,
    water_share: float,
    weak_share: float,
) -> dict[str, float]:
    """Sampling fractions for a fixed hand/weak mix and class share."""
    if rows < 1:
        raise ValueError("rows must be positive")
    if not 0 < water_share < 1 or not 0 <= weak_share <= 1:
        raise ValueError("water_share must be between 0 and 1 and weak_share between 0 and 1")

    weak_rows = round(rows * weak_share)
    source_rows = {"hand": rows - weak_rows, "weak": weak_rows}
    fractions = {}
    for source, source_count in source_rows.items():
        if source_count == 0:
            continue
        water_rows = round(source_count * water_share)
        targets = {0: source_count - water_rows, 1: water_rows}
        for label, target in targets.items():
            if target == 0:
                continue
            available = counts.get((source, label), 0)
            if available < target:
                raise ValueError(
                    f"cannot sample {target:,} {source} label={label} rows; only {available:,} available"
                )
            fractions[f"{source}_{label}"] = target / available
    return fractions
