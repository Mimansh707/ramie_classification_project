"""Measure single-image inference latency and model size.

Latency is measured with batch size 1, since a drone processes frames as they
arrive. Each model runs ``--warmup`` forward passes that are discarded, then
``--iters`` timed passes. Device queues are synchronized around every pass so
that asynchronous GPU execution is fully counted.

Example:
    python -m src.timing --device mps
"""

from __future__ import annotations

import argparse
import io
import logging
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from src.models import build_model, count_parameters

LOGGER = logging.getLogger(__name__)
TORCH_MODELS = ("cnn", "mobilenet_v2", "resnet50", "vit_s16")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def state_dict_mb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 2**20


@torch.no_grad()
def measure(model: torch.nn.Module, device: torch.device, size: int, warmup: int, iters: int) -> list[float]:
    model.to(device).eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(x)
    synchronize(device)
    times_ms = []
    for _ in range(iters):
        start = time.perf_counter()
        model(x)
        synchronize(device)
        times_ms.append((time.perf_counter() - start) * 1e3)
    return times_ms


def load_yolo(weights: Path) -> torch.nn.Module:
    from ultralytics import YOLO

    source = str(weights) if weights.exists() else "yolov8n-cls.pt"
    if not weights.exists():
        LOGGER.warning("Trained YOLO weights not found; timing the ImageNet checkpoint instead")
    return YOLO(source).model.float()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference latency benchmark.")
    parser.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--yolo-weights", type=Path, default=Path("results/runs/grouped/yolov8n_cls/seed0/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/timing.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    device = torch.device(args.device)

    candidates = {name: (lambda n=name: build_model(n, num_classes=2)) for name in TORCH_MODELS}
    candidates["yolov8n_cls"] = lambda: load_yolo(args.yolo_weights)

    rows = []
    for name, factory in candidates.items():
        model = factory()
        times = measure(model, device, args.image_size, args.warmup, args.iters)
        rows.append({
            "model": name,
            "device": args.device,
            "params": count_parameters(model),
            "size_mb": round(state_dict_mb(model), 2),
            "latency_ms_mean": round(statistics.mean(times), 3),
            "latency_ms_std": round(statistics.stdev(times), 3),
            "latency_ms_median": round(statistics.median(times), 3),
            "fps": round(1e3 / statistics.mean(times), 1),
        })
        LOGGER.info("%-12s %.2f ms/img (%.1f fps), %.1f MB",
                    name, rows[-1]["latency_ms_mean"], rows[-1]["fps"], rows[-1]["size_mb"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = args.out.with_name(f"{args.out.stem}_{args.device}{args.out.suffix}")
    pd.DataFrame(rows).to_csv(out, index=False)
    LOGGER.info("Wrote %s", out)


if __name__ == "__main__":
    main()
