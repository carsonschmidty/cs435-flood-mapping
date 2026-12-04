"""Write the Bolivia per-pixel prediction table from a saved U-Net checkpoint.

    python scripts/export_unet_predictions.py --checkpoint results/unet_final/best.pt \
        --out data/floodmap-dashboard/bolivia/predictions/unet_s2index_weak1008

Nothing is trained and nothing is tuned. The checkpoint's weights and the
validation threshold stored with them are applied to the 15 Bolivia chips, and
every radar-valid pixel gets a row (label is -1 where there is no hand label),
which is the table scripts/visualization/app.py reads. Use this, not
train_unet.py --final, to get dashboard predictions from a model that has
already been scored.

Needs the hand-labeled dataset: set SEN1FLOODS11_ROOT if it is not in
~/data/sen1floods11. A CPU is enough; the 15 chips take a few seconds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from floodmap.data import HELD_OUT_EVENT, ChipReader, data_root, split_chips
from floodmap.normalize import NormStats
from floodmap.predictions import prediction_table, write_prediction_table
from floodmap.segmentation import load_unet, predict_chips


def export(
    checkpoint: Path,
    out: Path,
    reader: ChipReader,
    chip_ids: list[str],
    stats: NormStats,
    device: str | torch.device = "cpu",
) -> pd.DataFrame:
    """Predict the chips with a saved model at its stored threshold and write the table."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new folder for these predictions")
    model, config = load_unet(checkpoint, device)
    use_s2 = config["inputs"] == "s1s2"
    predictions = list(predict_chips(model, chip_ids, reader, stats, use_s2, device))
    table = prediction_table(predictions, reader, config["threshold"], include_unlabeled=True)
    write_prediction_table(table, out)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt written by scripts/train_unet.py")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the Parquet prediction table")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new folder")

    root = data_root()
    chips = split_chips(HELD_OUT_EVENT.lower(), root)
    table = export(args.checkpoint, args.out, ChipReader(root), chips, NormStats.load(), args.device)
    print(f"{len(chips)} chips, {len(table):,} rows written to {args.out}")


if __name__ == "__main__":
    main()
