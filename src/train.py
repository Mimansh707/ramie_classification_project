"""Train and evaluate a single (architecture, split, seed) configuration.

Example:
    python -m src.train --model resnet50 --split grouped --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.constants import CLASS_TO_IDX, CLASSES
from src.data import build_dataloaders
from src.metrics import compute_metrics
from src.models import MODEL_DEFAULTS, build_model, count_parameters

LOGGER = logging.getLogger(__name__)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    """One pass over ``loader``; trains if an optimizer is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            seen += targets.size(0)
    return loss_sum / seen, correct / seen


@torch.no_grad()
def predict_proba(model, loader, device) -> np.ndarray:
    """Return P(diseased) for each sample, in loader order."""
    model.eval()
    outputs = [torch.softmax(model(images.to(device)), dim=1)[:, 1].cpu() for images, _ in loader]
    return torch.cat(outputs).numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ramie disease classifier.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_DEFAULTS))
    parser.add_argument(
        "--split",
        default="grouped",
        help="name of a manifest in --splits-dir (grouped, random, extrapolation, lighting)",
    )
    parser.add_argument("--train-frac", type=float, default=1.0,
                        help="fraction of training images to keep, stratified by class")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/runs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7, help="early stopping on val loss")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=None, help="overrides the architecture default")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    set_seed(args.seed)
    device = resolve_device()
    split_tag = args.split
    if args.train_frac < 1.0:
        split_tag = f"{args.split}_frac{round(args.train_frac * 100)}"
    run_dir = args.out / split_tag / args.model / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders, frames = build_dataloaders(
        args.splits_dir / f"{args.split}.csv",
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        train_frac=args.train_frac,
        seed=args.seed,
    )

    model = build_model(args.model, num_classes=len(CLASSES)).to(device)
    hparams = dict(MODEL_DEFAULTS[args.model])
    if args.lr is not None:
        hparams["lr"] = args.lr

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), **hparams)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    LOGGER.info("%s  split %s  seed %d  device %s  params %.2fM",
                args.model, args.split, args.seed, device, count_parameters(model) / 1e6)

    history = []
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        LOGGER.info("epoch %02d  train_loss %.4f  train_acc %.3f  val_loss %.4f  val_acc %.3f",
                    epoch, train_loss, train_acc, val_loss, val_acc)

        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= args.patience:
                LOGGER.info("early stop at epoch %d, best epoch %d", epoch, best_epoch)
                break
    train_seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    torch.save(best_state, run_dir / "best.pt")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    test_frame = frames["test"]
    y_true = test_frame["label"].map(CLASS_TO_IDX).to_numpy()
    y_prob = predict_proba(model, loaders["test"], device)
    metrics = compute_metrics(y_true, y_prob)

    test_frame.assign(prob_diseased=y_prob, pred=(y_prob >= 0.5).astype(int)).to_csv(
        run_dir / "predictions.csv", index=False
    )
    summary = {
        "model": args.model,
        "split": args.split,
        "train_frac": args.train_frac,
        "train_images": len(frames["train"]),
        "seed": args.seed,
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 1),
        **hparams,
        **metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    LOGGER.info("test  acc %.4f  f1 %.4f  auc %.4f",
                metrics["accuracy"], metrics["f1"], metrics["roc_auc"])


if __name__ == "__main__":
    main()
