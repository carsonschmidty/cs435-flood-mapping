"""Triage list: which chips to look at first, and which predictions to double-check.

Built from the per-chip table that floodmap.metrics writes (chips_<split>.csv),
so it works for any model. Chips are ranked by the predicted flooded share of
their valid pixels, and the chips whose predictions are least certain are
flagged for a person to review.
"""

from __future__ import annotations

import pandas as pd

# Share of chips flagged for review, fixed before any held-out chips were ranked.
REVIEW_SHARE = 0.15
TOP_K = 10


def triage_table(chips: pd.DataFrame, review_share: float = REVIEW_SHARE) -> tuple[pd.DataFrame, float]:
    """Rank chips by predicted flooded share and flag the least certain ones.

    Chips without a valid pixel are left out. The review_share of the chips
    with the highest mean entropy are flagged, at least one. Returns the
    ranked table and the cut-off, the lowest mean entropy among flagged chips.
    """
    if not 0 < review_share < 1:
        raise ValueError("review_share must be between 0 and 1")
    scored = chips[chips["valid_px"] > 0]
    if scored.empty:
        raise ValueError("no chip has a valid pixel")
    ranked = scored.sort_values(["pred_flood_frac", "chip_id"], ascending=[False, True]).reset_index(drop=True)
    flagged = ranked["mean_entropy"].nlargest(max(1, round(review_share * len(ranked)))).index
    cutoff = float(ranked.loc[flagged, "mean_entropy"].min())

    table = pd.DataFrame(
        {
            "rank": ranked.index + 1,
            "chip_id": ranked["chip_id"],
            "event": ranked["event"],
            "pred_flood_frac": ranked["pred_flood_frac"],
            "pred_flood_px": ranked["pred_flood_px"],
            "mean_entropy": ranked["mean_entropy"],
            "review": ranked.index.isin(flagged),
        }
    )
    # The reference columns exist only where the chips have labels; a real run would not have them.
    if "true_flood_frac" in ranked:
        table["true_flood_frac"] = ranked["true_flood_frac"]
        table["true_rank"] = ranked["true_flood_frac"].rank(ascending=False, method="min").astype(int)
    return table, cutoff


def triage_quality(table: pd.DataFrame, top_k: int = TOP_K) -> dict:
    """How well the ranking and the review flag match the reference labels.

    rank_correlation is the Spearman correlation between predicted and true
    flooded share. top_k_found counts how many of the top_k truly most flooded
    chips are among the first top_k of the list; chips with no true flooding
    never count as most flooded, so top_k can be smaller than asked for.
    The area errors are mean absolute differences in flooded share.
    """
    predicted, true = table["pred_flood_frac"], table["true_flood_frac"]
    flooded = table[true > 0]
    k = min(top_k, len(flooded))
    most_flooded = set(flooded.nlargest(k, "true_flood_frac")["chip_id"])
    listed_first = set(table.nsmallest(k, "rank")["chip_id"])
    error = (predicted - true).abs()
    review = table["review"]
    return {
        "chips": int(len(table)),
        "rank_correlation": float(predicted.rank().corr(true.rank())),
        "top_k": int(k),
        "top_k_found": int(len(most_flooded & listed_first)),
        "review_chips": int(review.sum()),
        "area_error": float(error.mean()),
        "area_error_review": float(error[review].mean()),
        "area_error_other": float(error[~review].mean()),
    }
