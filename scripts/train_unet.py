"""Train the U-Net and score it on the validation chips.

    python scripts/train_unet.py                              # Sentinel-1, hand labels
    python scripts/train_unet.py --inputs s1s2                # + 13 Sentinel-2 bands
    python scripts/train_unet.py --train-on both              # hand + weakly labeled chips
    python scripts/train_unet.py --train-on weak --out results/unet_s1_weak
    python scripts/train_unet.py --init results/unet_s1_weak/best.pt --lr 3e-4   # fine-tune on hand labels

Training uses random 256 x 256 crops with flips and quarter turns. Validation
uses whole hand-labeled chips; the checkpoint with the best validation IoU is
kept, and its decision threshold is the one with the best validation IoU.

Weakly labeled chips from the held-out Bolivia event are never used. The test
chips and the Bolivia event are scored only with --final, which is for the one
model chosen on validation:

    python scripts/train_unet.py --final --bolivia-predictions predictions/bolivia_unet

--bolivia-predictions also writes the Bolivia per-pixel probabilities for the
dashboard (see floodmap/predictions.py), including radar-valid pixels without
hand labels; those reference labels are stored as -1.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler

from floodmap.data import HELD_OUT_SPLITS, ChipReader, data_root, split_chips, weak_chips
from floodmap.metrics import score_chips
from floodmap.models.unet import UNet, masked_bce_dice
from floodmap.normalize import NormStats
from floodmap.predictions import prediction_table, write_prediction_table
from floodmap.segmentation import ChipDataset, predict_chips

RESULTS = Path(__file__).resolve().parent.parent / "results"


class MixedSampler(Sampler):
    """Every epoch: all `n_fixed` leading items plus a fresh random draw of the remaining ones."""

    def __init__(self, n_fixed: int, n_pool: int, pool_per_epoch: int, generator: torch.Generator):
        self.n_fixed, self.n_pool, self.generator = n_fixed, n_pool, generator
        self.pool_per_epoch = min(pool_per_epoch, n_pool) if pool_per_epoch > 0 else n_pool

    def __len__(self) -> int:
        return self.n_fixed + self.pool_per_epoch

    def __iter__(self):
        pool = self.n_fixed + torch.randperm(self.n_pool, generator=self.generator)[: self.pool_per_epoch]
        items = torch.cat([torch.arange(self.n_fixed), pool])
        return iter(items[torch.randperm(len(items), generator=self.generator)].tolist())


def seed_worker(_worker_id: int) -> None:
    # Each loader worker needs its own numpy stream, or all workers draw the same crops.
    np.random.seed(torch.utils.data.get_worker_info().seed % 2**32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", choices=("s1", "s1s2"), default="s1")
    parser.add_argument("--train-on", choices=("hand", "weak", "both"), default="hand")
    parser.add_argument("--weak-labels", choices=("otsu", "s2index"), default="s2index",
                        help="label source for weakly labeled chips")
    parser.add_argument("--weak-per-epoch", type=int, default=2000, help="weak chips drawn per epoch (0 = all)")
    parser.add_argument("--init", type=Path, help="start from this checkpoint, e.g. to fine-tune on hand labels")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of the one-cycle schedule")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=4, help="random crops per hand-labeled chip per epoch")
    parser.add_argument("--pos-weight", type=float, default=1.0, help="cross-entropy weight of the water class")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default: results/unet_<inputs>[_<train-on>])")
    parser.add_argument("--final", action="store_true", help="also score the held-out test chips and Bolivia")
    parser.add_argument("--bolivia-predictions", type=Path,
                        help="with --final, write Bolivia per-pixel predictions to this new folder")
    args = parser.parse_args()
    if args.bolivia_predictions and not args.final:
        parser.error("--bolivia-predictions requires --final")
    if args.bolivia_predictions and args.bolivia_predictions.exists():
        parser.error(f"{args.bolivia_predictions} already exists; choose a new folder")
    return args


def build_train_loader(args, root: Path, stats: NormStats, generator: torch.Generator) -> DataLoader:
    use_s2 = args.inputs == "s1s2"
    datasets, n_hand = [], 0
    if args.train_on in ("hand", "both"):
        hand = ChipDataset(split_chips("train", root), ChipReader(root), stats, use_s2, args.crop, args.repeats)
        datasets.append(hand)
        n_hand = len(hand)
    n_weak = 0
    if args.train_on in ("weak", "both"):
        weak_reader = ChipReader(root, weak=True, weak_labels=args.weak_labels)
        weak = ChipDataset(weak_chips(root), weak_reader, stats, use_s2, args.crop)
        datasets.append(weak)
        n_weak = len(weak)
    sampler = MixedSampler(n_hand, n_weak, args.weak_per_epoch, generator)
    return DataLoader(
        ConcatDataset(datasets),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        persistent_workers=args.workers > 0,
        pin_memory=True,
        drop_last=True,
    )


@torch.no_grad()
def validation_iou(model, loader, device, amp: bool) -> float:
    """Pooled water IoU at a 0.5 threshold over whole validation chips."""
    model.eval()
    tp = fp = fn = 0
    for x, target, valid in loader:
        x, target, valid = x.to(device), target.to(device), valid.to(device)
        with torch.autocast(device.type, enabled=amp):
            pred = model(x)[:, 0] > 0
        truth = target > 0.5
        tp += int((pred & truth & valid).sum())
        fp += int((pred & ~truth & valid).sum())
        fn += int((~pred & truth & valid).sum())
    return tp / max(tp + fp + fn, 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    use_s2 = args.inputs == "s1s2"

    suffix = "" if args.train_on == "hand" else f"_{args.train_on}"
    out = args.out or RESULTS / f"unet_{args.inputs}{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    root = data_root()
    reader = ChipReader(root)
    stats = NormStats.load()
    valid_chips = split_chips("valid", root)
    train_loader = build_train_loader(args, root, stats, generator)
    valid_loader = DataLoader(ChipDataset(valid_chips, reader, stats, use_s2), batch_size=8, num_workers=args.workers)

    config = {"inputs": args.inputs, "in_channels": 15 if use_s2 else 2, "base_channels": args.base_channels, "depth": args.depth}
    model = UNet(config["in_channels"], args.base_channels, args.depth).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True)["state_dict"])
    model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler(enabled=amp)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"U-Net {args.inputs}: {parameters / 1e6:.1f}M parameters, {len(train_loader)} steps/epoch, "
          f"train on {args.train_on}, device {device}", flush=True)

    best_iou, best_epoch, history, started = -1.0, 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, steps = 0.0, 0
        for x, target, valid in train_loader:
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            target, valid = target.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)[:, 0]
            loss = masked_bce_dice(logits.float(), target, valid, args.pos_weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running, steps = running + loss.item(), steps + 1
        iou = validation_iou(model, valid_loader, device, amp)
        history.append({"epoch": epoch, "train_loss": running / steps, "valid_iou": iou, "seconds": time.time() - started})
        marker = ""
        if iou > best_iou:
            best_iou, best_epoch, marker = iou, epoch, " *"
            torch.save({"config": config, "state_dict": model.state_dict()}, out / "best.pt")
        print(f"epoch {epoch:3d}  loss {running / steps:.4f}  valid IoU {iou:.4f}{marker}", flush=True)
    train_seconds = time.time() - started

    with open(out / "history.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Score the best checkpoint in full, and store its threshold with the weights.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["state_dict"])
    scores = score_chips(predict_chips(model, valid_chips, reader, stats, use_s2, device), reader)
    threshold = scores.best_threshold()
    config["threshold"] = threshold
    torch.save({"config": config, "state_dict": model.state_dict()}, out / "best.pt")
    metrics = {
        "model": "unet",
        **config,
        "parameters": parameters,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 1),
        "valid": scores.summary(),
    }
    scores.chip_table(threshold).to_csv(out / "chips_valid.csv", index=False)

    if args.final:
        print("scoring held-out splits; do this once, for the final model only")
        for split in HELD_OUT_SPLITS:
            predictions = list(predict_chips(model, split_chips(split, root), reader, stats, use_s2, device))
            held_out = score_chips(predictions, reader)
            metrics[split] = {"threshold": threshold, **held_out.pooled(threshold).as_dict(),
                              "per_event": {e: c.as_dict() for e, c in held_out.per_event(threshold).items()}}
            held_out.chip_table(threshold).to_csv(out / f"chips_{split}.csv", index=False)
            if split == "bolivia" and args.bolivia_predictions:
                write_prediction_table(
                    prediction_table(predictions, reader, threshold, include_unlabeled=True),
                    args.bolivia_predictions,
                )
                metrics["bolivia_predictions"] = str(args.bolivia_predictions)
                print(f"wrote Bolivia per-pixel predictions to {args.bolivia_predictions}")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    at_half, best = scores.pooled(0.5), scores.pooled(threshold)
    print(f"validation  IoU {at_half.iou:.4f} at 0.5  |  IoU {best.iou:.4f}, precision {best.precision:.4f}, "
          f"recall {best.recall:.4f} at {threshold:.2f}  (best epoch {best_epoch}, {train_seconds:.0f}s)")
    for event, c in scores.per_event(threshold).items():
        print(f"  {event:10s} IoU {c.iou:.4f}  precision {c.precision:.4f}  recall {c.recall:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
