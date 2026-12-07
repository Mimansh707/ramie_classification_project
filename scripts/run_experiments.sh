#!/usr/bin/env bash
# Full experiment grid: 4 architectures x 2 split strategies x 3 seeds.
# Extra arguments are forwarded to src.train (e.g. --epochs 20).
set -euo pipefail

MODELS=(cnn mobilenet_v2 resnet50 vit_s16)
SPLITS=(grouped random)
SEEDS=(0 1 2)

for split in "${SPLITS[@]}"; do
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if [[ -f "results/runs/${split}/${model}/seed${seed}/metrics.json" ]]; then
        echo "skip ${split}/${model}/seed${seed} (already complete)"
        continue
      fi
      python -m src.train --model "${model}" --split "${split}" --seed "${seed}" "$@"
    done
  done
done
