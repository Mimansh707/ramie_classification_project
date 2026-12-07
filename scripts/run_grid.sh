#!/usr/bin/env bash
# Experiment grid: architectures x split strategies x seeds.
# Override the defaults with environment variables, for example:
#   SPLITS="extrapolation lighting" MODELS="cnn yolov8n_cls" ./scripts/run_grid.sh --epochs 20
# Extra arguments are forwarded to the training script.
set -euo pipefail

read -r -a MODELS <<< "${MODELS:-cnn mobilenet_v2 resnet50 vit_s16}"
read -r -a SPLITS <<< "${SPLITS:-grouped random}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"

for split in "${SPLITS[@]}"; do
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if [[ -f "results/runs/${split}/${model}/seed${seed}/metrics.json" ]]; then
        echo "skip ${split}/${model}/seed${seed} (already complete)"
        continue
      fi
      if [[ "${model}" == "yolov8n_cls" ]]; then
        python -m src.train_yolo --split "${split}" --seed "${seed}" "$@"
      else
        python -m src.train --model "${model}" --split "${split}" --seed "${seed}" "$@"
      fi
    done
  done
done
