"""Train and evaluate YOLOv8n-cls on one split with one seed.

Ultralytics expects an ImageFolder layout, which ``split_dataset.py`` already
writes to ``data/image_folder/<split>/{train,val,test}/{healthy,diseased}``.
Outputs are written in the same format as ``src.train`` so that
``src.evaluate`` can aggregate all models together.

Example:
    python -m src.train_yolo --split grouped --seed 0
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.constants import CLASS_TO_IDX
from src.metrics import compute_metrics

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "yolov8n_cls"


def resolve_device() -> str:
    """Device string in the form Ultralytics expects ("0" for the first GPU)."""
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8n-cls.")
    parser.add_argument("--split", default="grouped")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-folder", type=Path, default=Path("data/image_folder"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/runs"))
    parser.add_argument("--work-dir", type=Path, default=Path("results/yolo_work"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    device = resolve_device()

    run_dir = args.out / args.split / MODEL_NAME / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    work_name = f"{args.split}_seed{args.seed}"

    model = YOLO("yolov8n-cls.pt")
    start = time.perf_counter()
    model.train(
        data=str((args.image_folder / args.split).resolve()),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.image_size,
        batch=args.batch_size,
        optimizer="AdamW",
        lr0=args.lr,
        weight_decay=args.weight_decay,
        cos_lr=True,
        seed=args.seed,
        deterministic=True,
        device=device,
        workers=args.num_workers,
        project=str(args.work_dir.resolve()),
        name=work_name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    train_seconds = time.perf_counter() - start

    best_weights = args.work_dir / work_name / "weights" / "best.pt"
    shutil.copy(best_weights, run_dir / "best.pt")
    trained = YOLO(str(best_weights))

    # Score test images in manifest order, matching the PyTorch models.
    manifest = pd.read_csv(args.splits_dir / f"{args.split}.csv")
    test_frame = manifest[manifest["split"] == "test"].reset_index(drop=True)
    # Ultralytics sorts class folders alphabetically, so its index for "diseased"
    # differs from CLASS_TO_IDX.
    diseased_idx = {v: k for k, v in trained.names.items()}["diseased"]

    probs = []
    for result in trained.predict(test_frame["path"].tolist(), imgsz=args.image_size,
                                  device=device, stream=True, verbose=False):
        probs.append(float(result.probs.data[diseased_idx]))
    y_prob = np.asarray(probs)
    y_true = test_frame["label"].map(CLASS_TO_IDX).to_numpy()
    metrics = compute_metrics(y_true, y_prob)

    history_src = args.work_dir / work_name / "results.csv"
    if history_src.exists():
        shutil.copy(history_src, run_dir / "history_ultralytics.csv")
    test_frame.assign(prob_diseased=y_prob, pred=(y_prob >= 0.5).astype(int)).to_csv(
        run_dir / "predictions.csv", index=False
    )
    summary = {
        "model": MODEL_NAME,
        "split": args.split,
        "train_frac": 1.0,
        "train_images": int((manifest["split"] == "train").sum()),
        "seed": args.seed,
        "params": sum(p.numel() for p in trained.model.parameters()),
        "train_seconds": round(train_seconds, 1),
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        **metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    LOGGER.info("test  acc %.4f  f1 %.4f  auc %.4f",
                metrics["accuracy"], metrics["f1"], metrics["roc_auc"])


if __name__ == "__main__":
    main()
