# Ramie Disease Classification from Simulated Drone Imagery

CSC699 final project. Author: Mimansha Khadka.

This repository trains and evaluates image classifiers that label ramie plants
as healthy or diseased. The images come from a Unity simulation of a drone
flying over a field. The main question is how well the models generalize to
altitudes and lighting conditions they did not see during training.

## Data

The images were captured in a Unity scene (`LowPolyFarmLite_Demo`). A drone
follows a loop of waypoints (`Waypoint.cs`, `WaypointMover.cs`) and a dedicated
`SnapshotCamera` saves 1280 x 720 screenshots. In the editor, `P` starts the
flight and `G` takes a snapshot. The Unity project is not part of this
repository.

The dataset is not shared. Each folder in the dataset root holds one
simulation run and is named `<class>_alt<altitude>[_light<k>]`, for example
`diseased_alt8_light2`. Runs without a `_light` suffix use lighting setting 1.

## Splits

`split_dataset.py` writes four splits to `data/splits/`:

| Split | Train | Val | Test |
|-------|-------|-----|------|
| `random` | 70% of images | 15% | 15% |
| `grouped` | other altitudes | altitude 8 | altitude 9 |
| `extrapolation` | altitudes 6 and 7 | altitude 8 | altitude 11 |
| `lighting` | other runs | altitude 8 | lighting setting 3 |

`random` splits individual images, so frames from one run can land in both
train and test. It mirrors the protocol of prior work and shows how much that
leakage inflates scores. The other three splits assign whole runs, so no run
appears in more than one partition. `extrapolation` drops altitude 9 to make
the gap between train and test altitudes as large as possible.

## Models

| Name | Model | Init |
|------|-------|------|
| `hsv_logreg` | HSV color histogram + logistic regression | n/a |
| `cnn` | 4-stage VGG-style CNN | from scratch |
| `mobilenet_v2` | MobileNetV2 | ImageNet |
| `resnet50` | ResNet50 | ImageNet |
| `vit_s16` | ViT-Small/16 | ImageNet |
| `yolov8n_cls` | YOLOv8n-cls (Ultralytics) | ImageNet |

The color baseline tests for a shortcut. If it scores close to the deep
models, the task can be solved from global color alone.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run all commands from the repository root.

```bash
# 1. Build the splits and the ImageFolder symlink tree used by YOLO.
python split_dataset.py --data plant_dataset

# 2. Train all models. grouped and extrapolation use three seeds;
#    random and lighting use one. Finished runs are skipped.
MODELS="cnn mobilenet_v2 resnet50 vit_s16 yolov8n_cls" \
SPLITS="grouped extrapolation" SEEDS="0 1 2" \
./scripts/run_grid.sh

MODELS="cnn mobilenet_v2 resnet50 vit_s16 yolov8n_cls" \
SPLITS="random lighting" SEEDS="0" \
./scripts/run_grid.sh

# 3. Color baseline.
python -m src.baseline

# 4. Corruption robustness on the grouped split.
python -m src.robustness --split grouped

# 5. Inference latency (batch size 1).
python -m src.timing --device mps

# 6. Tables and figures.
python -m src.evaluate
```

To train a single configuration:

```bash
python -m src.train --model resnet50 --split grouped --seed 0
python -m src.train_yolo --split grouped --seed 0
```

`scripts/run_experiments.sh` is the original grid (four PyTorch models, the
`grouped` and `random` splits, three seeds). `scripts/run_grid.sh` does the
same by default and can be configured through environment variables.

## Layout

```
split_dataset.py      build splits from the raw dataset
src/data.py           dataset, transforms and loaders
src/models.py         model factory and optimizer defaults
src/train.py          training loop for the PyTorch models
src/train_yolo.py     training for YOLOv8n-cls
src/baseline.py       HSV histogram baseline
src/robustness.py     evaluation under image corruptions
src/timing.py         latency and model size
src/evaluate.py       aggregate tables and figures
src/metrics.py        shared metrics
scripts/              experiment grids
data/splits/          split manifests (CSV)
results/              metrics, predictions, tables and figures
```

Each training run writes `metrics.json`, `predictions.csv` and a training
history to `results/runs/<split>/<model>/seed<k>/`. Checkpoints (`best.pt`)
are not tracked in git.
