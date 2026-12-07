#!/usr/bin/env python3
"""Generate run-level and image-level data splits for the synthetic ramie dataset.

Each subdirectory of the dataset root corresponds to a single Unity simulation
run and follows the naming scheme ``<class>_alt<altitude>[_light<k>]``.
Four partitioning strategies are produced:

* ``random``: a stratified image-level split that mirrors the protocol used in
  prior work and serves as a reference for quantifying split leakage.
* ``grouped``: whole runs assigned by altitude; altitude 9 is held out
  (interpolation between seen altitudes).
* ``extrapolation``: train on altitudes 6-7, validate on 8, test on 11.
* ``lighting``: every run rendered under lighting setting 3 is held out.

In all run-level strategies, no run contributes images to more than one
partition.

For each strategy, a manifest CSV and an ImageFolder-compatible directory tree
of symbolic links (used by Ultralytics YOLOv8-cls) are written to ``--out``.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
RUN_PATTERN = re.compile(
    r"^(?P<label>healthy|diseased)_alt(?P<alt>\d+)(?:_light(?P<light>\d+))?$"
)

VAL_ALTITUDES = frozenset({8})
TEST_ALTITUDES = frozenset({9})


def build_manifest(root: Path) -> pd.DataFrame:
    """Index all images under ``root`` along with run-level metadata."""
    records = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        match = RUN_PATTERN.match(run_dir.name)
        if match is None:
            LOGGER.warning("skipping unrecognized directory %s", run_dir.name)
            continue
        for image_path in sorted(run_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            records.append(
                {
                    "path": str(image_path.resolve()),
                    "label": match["label"],
                    "run": run_dir.name,
                    "altitude": int(match["alt"]),
                    "lighting": int(match["light"] or 1),
                }
            )
    if not records:
        raise FileNotFoundError(f"No images found under {root}")
    return pd.DataFrame.from_records(records)


def assign_by_mask(
    manifest: pd.DataFrame, val_mask: pd.Series, test_mask: pd.Series
) -> pd.DataFrame:
    """Assign whole runs to partitions using boolean masks over run metadata."""
    # Overlapping masks would silently leak runs between val and test.
    if (val_mask & test_mask).any():
        raise ValueError("Validation and test masks overlap")
    out = manifest.copy()
    out["split"] = "train"
    out.loc[val_mask, "split"] = "val"
    out.loc[test_mask, "split"] = "test"
    return out


def assign_grouped(manifest: pd.DataFrame) -> pd.DataFrame:
    """Hold out an intermediate altitude (interpolation setting)."""
    return assign_by_mask(
        manifest,
        manifest["altitude"].isin(VAL_ALTITUDES),
        manifest["altitude"].isin(TEST_ALTITUDES),
    )


def assign_extrapolation(manifest: pd.DataFrame) -> pd.DataFrame:
    """Train on low altitudes and test on the highest one (extrapolation setting).

    Altitude 9 is excluded entirely so the gap between training and test
    altitudes is as large as the dataset allows.
    """
    out = assign_by_mask(
        manifest,
        manifest["altitude"].eq(8),
        manifest["altitude"].eq(11),
    )
    return out[out["altitude"] != 9].reset_index(drop=True)


def assign_lighting(manifest: pd.DataFrame) -> pd.DataFrame:
    """Hold out every run rendered under lighting setting 3."""
    test_mask = manifest["lighting"].eq(3)
    val_mask = manifest["altitude"].eq(8) & ~test_mask
    return assign_by_mask(manifest, val_mask, test_mask)


def assign_random(
    manifest: pd.DataFrame, seed: int, val_frac: float, test_frac: float
) -> pd.DataFrame:
    """Stratified image-level partition, ignoring run membership."""
    out = manifest.copy()
    holdout = val_frac + test_frac
    train_idx, rest_idx = train_test_split(
        out.index, test_size=holdout, stratify=out["label"], random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=test_frac / holdout,
        stratify=out.loc[rest_idx, "label"],
        random_state=seed,
    )
    out.loc[train_idx, "split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    return out


def materialize_image_folder(split_df: pd.DataFrame, dest: Path) -> None:
    """Create a ``split/label/`` tree of symlinks for ImageFolder-style loaders."""
    for row in split_df.itertuples(index=False):
        link = dest / row.split / row.label / f"{row.run}__{Path(row.path).name}"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            os.symlink(row.path, link)


def summarize(split_df: pd.DataFrame) -> pd.DataFrame:
    """Image counts per class and run counts for each partition."""
    counts = split_df.groupby(["split", "label"]).size().unstack(fill_value=0)
    counts["runs"] = split_df.groupby("split")["run"].nunique()
    return counts.reindex(["train", "val", "test"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="dataset root directory")
    parser.add_argument("--out", type=Path, default=Path("data"), help="output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    manifest = build_manifest(args.data)
    LOGGER.info("indexed %d images from %d runs", len(manifest), manifest["run"].nunique())

    strategies = {
        "grouped": assign_grouped(manifest),
        "random": assign_random(manifest, args.seed, args.val_frac, args.test_frac),
        "extrapolation": assign_extrapolation(manifest),
        "lighting": assign_lighting(manifest),
    }

    (args.out / "splits").mkdir(parents=True, exist_ok=True)
    for name, split_df in strategies.items():
        split_df.to_csv(args.out / "splits" / f"{name}.csv", index=False)
        materialize_image_folder(split_df, args.out / "image_folder" / name)
        LOGGER.info("%s split:\n%s", name, summarize(split_df).to_string())


if __name__ == "__main__":
    main()
