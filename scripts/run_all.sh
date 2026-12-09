#!/usr/bin/env bash
# Train every condition with 3 seeds (21 runs).
# Finished runs (metrics.json exists) are skipped, so the script can be stopped and restarted.
# Usage (from the project root): caffeinate -i bash scripts/run_all.sh

set -euo pipefail

CONDITIONS="none lee5 median5 gaussian5 bilateral5 lee3 lee7"
mkdir -p results/logs

ffor seed in 0 1 2 3 4; do
  for condition in $CONDITIONS; do
    if [ -f "results/runs/${condition}_seed${seed}/metrics.json" ]; then
      echo "skip: ${condition} seed ${seed} (already done)"
      continue
    fi
    echo "=== ${condition} seed ${seed} ==="
    python scripts/train.py --condition "$condition" --seed "$seed" 2>&1 \
      | tee "results/logs/${condition}_seed${seed}.log"
  done
done

echo "All runs finished."