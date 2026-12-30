#!/usr/bin/env bash
# Leave-one-event-out: 10 events x 3 conditions x 3 seeds = 90 runs.
# Bolivia needs no new run: results/runs already holds models trained without it.
# Finished runs (metrics.json exists) are skipped, so the script can be stopped and restarted.
# All events are done for seed 0 first, then seed 1, then seed 2.
# Usage (from the project root): caffeinate -i bash scripts/run_loeo.sh

set -euo pipefail

EVENTS="Ghana India Mekong Nigeria Pakistan Paraguay Somalia Spain Sri-Lanka USA"
CONDITIONS="none lee5 gaussian5"   # fixed on 2026-12-30, before any leave-one-event-out result
mkdir -p results/logs_loeo

for seed in 0 1 2; do
  for event in $EVENTS; do
    for condition in $CONDITIONS; do
      name="${event}_${condition}_seed${seed}"
      if [ -f "results/loeo/${name}/metrics.json" ]; then
        echo "skip: ${name} (already done)"
        continue
      fi
      echo "=== ${name} ($(date '+%H:%M')) ==="
      python scripts/train_loeo.py --event "$event" --condition "$condition" --seed "$seed" 2>&1 \
        | tee "results/logs_loeo/${name}.log"
    done
  done
done

echo "All leave-one-event-out runs finished."