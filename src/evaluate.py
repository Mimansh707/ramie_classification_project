"""Aggregate experiment outputs into report tables and figures.

Reads every ``results/runs/<split>/<model>/seed*/metrics.json`` along with the
baseline, robustness, and timing outputs when they exist, then writes:

    results/tables/summary.csv         mean and std per (split, model)
    results/tables/summary.tex         LaTeX table body for the report
    results/tables/gap.csv             F1 drop from the random split
    results/figures/confusion_<split>.png
    results/figures/robustness.png
    results/figures/accuracy_vs_latency.png

Example:
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOGGER = logging.getLogger(__name__)

MODEL_ORDER = ["hsv_logreg", "cnn", "mobilenet_v2", "resnet50", "vit_s16", "yolov8n_cls"]
DISPLAY = {
    "hsv_logreg": "Color baseline",
    "cnn": "Custom CNN",
    "mobilenet_v2": "MobileNetV2",
    "resnet50": "ResNet50",
    "vit_s16": "ViT-Small/16",
    "yolov8n_cls": "YOLOv8n-cls",
}
SPLIT_ORDER = ["random", "grouped", "lighting", "extrapolation"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
CORRUPTION_NAMES = {
    "motion_blur": "Motion blur",
    "downscale": "Downscaling",
    "darken": "Low light",
    "gaussian_noise": "Gaussian noise",
    "jpeg": "JPEG compression",
}
MARKERS = {"cnn": "o", "mobilenet_v2": "s", "resnet50": "^", "vit_s16": "D", "yolov8n_cls": "v"}


def load_runs(runs_dir: Path) -> pd.DataFrame:
    """Load per-seed metrics, excluding the reduced-data (train_frac < 1) runs."""
    rows = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("*/*/seed*/metrics.json"))]
    if not rows:
        raise FileNotFoundError(f"No metrics.json files under {runs_dir}")
    frame = pd.DataFrame(rows)
    return frame[frame.get("train_frac", 1.0).fillna(1.0) >= 1.0]


def load_baseline(path: Path) -> pd.DataFrame:
    """Load the color baseline, which is deterministic and has a single seed."""
    if not path.exists():
        return pd.DataFrame()
    frame = pd.DataFrame(json.loads(path.read_text()))
    frame["seed"] = 0
    return frame


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of each metric per (split, model), in report order."""
    grouped = runs.groupby(["split", "model"])
    summary = grouped[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    summary["split"] = pd.Categorical(summary["split"], SPLIT_ORDER, ordered=True)
    summary["model"] = pd.Categorical(summary["model"], MODEL_ORDER, ordered=True)
    return summary.sort_values(["split", "model"]).reset_index(drop=True)


def fmt(mean: float, std: float, n: int) -> str:
    """Format a LaTeX table cell; std is omitted for single-seed rows."""
    if n > 1 and not np.isnan(std):
        return f"{mean:.3f} $\\pm$ {std:.3f}"
    return f"{mean:.3f}"


def to_latex_rows(summary: pd.DataFrame) -> str:
    """Table body with one block per split, separated by ``\\midrule``."""
    lines, previous = [], None
    for row in summary.itertuples(index=False):
        split = str(row.split)
        if previous is not None and split != previous:
            lines.append("\\midrule")
        label = split.capitalize() if split != previous else ""
        cells = [fmt(getattr(row, f"{m}_mean"), getattr(row, f"{m}_std"), row.n_seeds)
                 for m in ("accuracy", "f1", "roc_auc")]
        model = DISPLAY[str(row.model)]
        lines.append(f"{label} & {model} & {' & '.join(cells)} & {row.n_seeds} \\\\")
        previous = split
    return "\n".join(lines) + "\n"


def generalization_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean F1 per split and its drop relative to the random split."""
    pivot = summary.pivot_table(index="model", columns="split", values="f1_mean", observed=True)
    if "random" not in pivot:
        return pd.DataFrame()
    gaps = pivot.drop(columns="random").rsub(pivot["random"], axis=0)
    gaps.columns = [f"gap_{c}" for c in gaps.columns]
    return pivot.join(gaps).reset_index()


def plot_confusions(runs_dir: Path, split: str, out: Path) -> None:
    """One confusion matrix per model, summed over seeds."""
    models = [m for m in MODEL_ORDER if (runs_dir / split / m).exists()]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.8), squeeze=False)
    for ax, model in zip(axes[0], models):
        matrices = [np.asarray(json.loads(p.read_text())["confusion_matrix"])
                    for p in sorted((runs_dir / split / model).glob("seed*/metrics.json"))]
        cm = np.sum(matrices, axis=0)
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.sum(axis=1).max())
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, int(value), ha="center", va="center", fontsize=11,
                    color="white" if value > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["healthy", "diseased"], fontsize=8)
        ax.set_yticks([0, 1], ["healthy", "diseased"], fontsize=8)
        ax.set_title(f"{DISPLAY[model]} (n={len(matrices)})", fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
    axes[0][0].set_ylabel("True", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_robustness(csv: Path, out: Path) -> None:
    """F1 against corruption severity, one panel per corruption."""
    if not csv.exists():
        return
    data = pd.read_csv(csv)
    clean = data[data["corruption"] == "clean"]
    corruptions = [c for c in data["corruption"].unique() if c != "clean"]
    fig, axes = plt.subplots(
        1, len(corruptions), figsize=(3.0 * len(corruptions), 3.0), sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, corruption in zip(axes, corruptions):
        for model in [m for m in MODEL_ORDER if m in data["model"].unique()]:
            # Clean results are plotted as severity 0 on every panel.
            corrupted = data[(data["corruption"] == corruption) & (data["model"] == model)]
            subset = pd.concat([clean[clean["model"] == model], corrupted])
            curve = subset.groupby("severity")["f1"].agg(["mean", "std"]).reset_index()
            ax.errorbar(curve["severity"], curve["mean"], yerr=curve["std"].fillna(0),
                        marker=MARKERS.get(model, "o"), markersize=4, capsize=2,
                        linewidth=1.2, label=DISPLAY[model])
        ax.set_title(CORRUPTION_NAMES.get(corruption, corruption), fontsize=10)
        ax.set_xlabel("Severity (0 = clean)", fontsize=9)
        ax.set_xticks(range(6))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test F1", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_accuracy_vs_latency(
    summary: pd.DataFrame, timing_csv: Path, split: str, out: Path
) -> None:
    """Test F1 against per-image latency; marker area grows with model size."""
    if not timing_csv.exists():
        return
    timing = pd.read_csv(timing_csv)
    f1 = summary[summary["split"] == split][["model", "f1_mean"]].astype({"model": str})
    merged = timing.merge(f1, on="model")
    if merged.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for row in merged.itertuples(index=False):
        ax.scatter(row.latency_ms_mean, row.f1_mean, s=30 + row.size_mb,
                   marker=MARKERS.get(row.model, "o"), color="black", alpha=0.75)
        ax.annotate(DISPLAY[row.model], (row.latency_ms_mean, row.f1_mean),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Inference time per image (ms)")
    ax.set_ylabel(f"Test F1 ({split} split)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate results into tables and figures.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--latency-split", default="extrapolation")
    parser.add_argument("--timing-device", default="mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs_dir = args.results / "runs"
    tables, figures = args.results / "tables", args.results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    runs = load_runs(runs_dir)
    baseline = load_baseline(args.results / "baseline" / "hsv_logreg.json")
    summary = summarize(pd.concat([runs, baseline], ignore_index=True))

    summary.to_csv(tables / "summary.csv", index=False)
    (tables / "summary.tex").write_text(to_latex_rows(summary))
    gap = generalization_gap(summary)
    if not gap.empty:
        gap.to_csv(tables / "gap.csv", index=False)

    for split in SPLIT_ORDER:
        plot_confusions(runs_dir, split, figures / f"confusion_{split}.png")
    plot_robustness(args.results / "robustness" / "grouped.csv", figures / "robustness.png")
    plot_accuracy_vs_latency(summary, args.results / f"timing_{args.timing_device}.csv",
                             args.latency_split, figures / "accuracy_vs_latency.png")

    view = summary[["split", "model", "accuracy_mean", "f1_mean", "roc_auc_mean", "n_seeds"]]
    LOGGER.info("\n%s", view.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    LOGGER.info("\ntables in %s, figures in %s", tables, figures)


if __name__ == "__main__":
    main()
