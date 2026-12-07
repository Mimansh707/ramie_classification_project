"""Evaluate trained classifiers under synthetic image corruptions.

Each corruption models a condition a field drone is likely to encounter and is
applied to the test images at five increasing severities. Models are not
retrained; only the test inputs change.

Example:
    python -m src.robustness --split grouped
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.constants import CLASS_TO_IDX, CLASSES, IMAGENET_MEAN, IMAGENET_STD
from src.metrics import compute_metrics
from src.models import MODEL_DEFAULTS, build_model
from src.train import predict_proba, resolve_device

LOGGER = logging.getLogger(__name__)

# Severity levels 1-5 for each corruption, ordered from mild to severe.
SEVERITIES: dict[str, tuple[float, ...]] = {
    "motion_blur": (3, 7, 11, 17, 25),           # horizontal kernel length (px)
    "downscale": (160, 112, 80, 56, 40),         # intermediate resolution (px)
    "darken": (0.8, 0.6, 0.45, 0.3, 0.2),        # brightness factor
    "gaussian_noise": (0.02, 0.05, 0.08, 0.12, 0.18),  # std on [0, 1] scale
    "jpeg": (60, 30, 15, 8, 4),                  # JPEG quality
}


def motion_blur(img: torch.Tensor, length: int) -> torch.Tensor:
    """Horizontal box blur of a (3, H, W) tensor; ``length`` is odd so the size is kept."""
    kernel = torch.zeros(3, 1, length, length)
    kernel[:, 0, length // 2, :] = 1.0 / length
    return F.conv2d(img.unsqueeze(0), kernel, padding=length // 2, groups=3).squeeze(0)


def apply_corruption(
    image: Image.Image, name: str, level: float, size: int, rng: np.random.Generator
) -> torch.Tensor:
    """Return a corrupted image as a float tensor in [0, 1]."""
    image = image.resize((size, size), Image.BILINEAR)
    if name == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(level))
        image = Image.open(buffer).convert("RGB")
    elif name == "downscale":
        low = int(level)
        image = image.resize((low, low), Image.BILINEAR).resize((size, size), Image.BILINEAR)

    tensor = TF.to_tensor(image)
    if name == "motion_blur":
        tensor = motion_blur(tensor, int(level))
    elif name == "darken":
        tensor = tensor * level
    elif name == "gaussian_noise":
        tensor = tensor + torch.from_numpy(rng.normal(0.0, level, tensor.shape)).float()
    return tensor.clamp(0.0, 1.0)


class CorruptedDataset(Dataset):
    """Test images with one corruption applied; ``name=None`` gives clean inputs."""

    def __init__(
        self, frame: pd.DataFrame, name: str | None, level: float, size: int, seed: int = 0
    ) -> None:
        self.paths = frame["path"].tolist()
        self.targets = frame["label"].map(CLASS_TO_IDX).tolist()
        self.name, self.level, self.size, self.seed = name, level, size, seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        # Per-image generator so noise is identical across models and runs.
        rng = np.random.default_rng(self.seed + index)
        with Image.open(self.paths[index]) as img:
            image = img.convert("RGB")
        if self.name is None:
            tensor = TF.to_tensor(image.resize((self.size, self.size), Image.BILINEAR))
        else:
            tensor = apply_corruption(image, self.name, self.level, self.size, rng)
        return TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD), self.targets[index]


def iter_conditions():
    """Yield (corruption, severity, level), starting with the clean condition."""
    yield "clean", 0, None
    for name, levels in SEVERITIES.items():
        for severity, level in enumerate(levels, start=1):
            yield name, severity, level


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corruption robustness evaluation.")
    parser.add_argument("--split", default="grouped")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/robustness"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    device = resolve_device()

    manifest = pd.read_csv(args.splits_dir / f"{args.split}.csv")
    test_frame = manifest[manifest["split"] == "test"].reset_index(drop=True)
    y_true = test_frame["label"].map(CLASS_TO_IDX).to_numpy()

    # YOLO checkpoints use the Ultralytics format and are evaluated separately.
    checkpoints = sorted(p for p in (args.runs_dir / args.split).glob("*/seed*/best.pt")
                         if p.parent.parent.name in MODEL_DEFAULTS)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints under {args.runs_dir / args.split}")

    records = []
    for ckpt in checkpoints:
        model_name, seed = ckpt.parent.parent.name, ckpt.parent.name
        model = build_model(model_name, num_classes=len(CLASSES))
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.to(device).eval()

        for corruption, severity, level in iter_conditions():
            dataset = CorruptedDataset(test_frame, None if corruption == "clean" else corruption,
                                       level or 0.0, args.image_size)
            loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
            metrics = compute_metrics(y_true, predict_proba(model, loader, device))
            records.append({"model": model_name, "seed": seed, "corruption": corruption,
                            "severity": severity, "level": level,
                            **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
            LOGGER.info("%-12s %s  %-14s s%d  acc %.4f  f1 %.4f",
                        model_name, seed, corruption, severity, metrics["accuracy"], metrics["f1"])

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / f"{args.split}.csv"
    pd.DataFrame.from_records(records).to_csv(out_csv, index=False)
    (args.out / f"{args.split}_severities.json").write_text(json.dumps(SEVERITIES, indent=2))
    LOGGER.info("wrote %s", out_csv)


if __name__ == "__main__":
    main()
