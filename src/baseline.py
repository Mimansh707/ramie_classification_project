"""Non-deep baseline: HSV color histogram features with logistic regression.

If this baseline approaches the accuracy of the deep models, the task can be
solved from global color statistics alone, which points to a dataset shortcut
rather than learned symptom features.

Example:
    python -m src.baseline --splits grouped random extrapolation lighting
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.constants import CLASS_TO_IDX
from src.metrics import compute_metrics

LOGGER = logging.getLogger(__name__)


def hsv_histogram(path: str, bins: int, size: int) -> np.ndarray:
    """Normalized joint HSV histogram, flattened to ``bins**3`` features."""
    with Image.open(path) as img:
        hsv = np.asarray(img.convert("RGB").resize((size, size)).convert("HSV"))
    hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=bins, range=[(0, 256)] * 3)
    return (hist / hist.sum()).ravel()


def featurize(frame: pd.DataFrame, bins: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    features = np.stack([hsv_histogram(p, bins, size) for p in frame["path"]])
    return features, frame["label"].map(CLASS_TO_IDX).to_numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Color histogram baseline.")
    parser.add_argument("--splits", nargs="+",
                        default=["random", "grouped", "extrapolation", "lighting"])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/baseline"))
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in args.splits:
        manifest = pd.read_csv(args.splits_dir / f"{split}.csv")
        train = manifest[manifest["split"] == "train"]
        test = manifest[manifest["split"] == "test"]
        x_train, y_train = featurize(train, args.bins, args.image_size)
        x_test, y_test = featurize(test, args.bins, args.image_size)

        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(x_train, y_train)
        metrics = compute_metrics(y_test, clf.predict_proba(x_test)[:, 1])
        rows.append({"model": "hsv_logreg", "split": split, **metrics})
        LOGGER.info("%-13s  acc %.4f  f1 %.4f  auc %.4f",
                    split, metrics["accuracy"], metrics["f1"], metrics["roc_auc"])

    (args.out / "hsv_logreg.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
