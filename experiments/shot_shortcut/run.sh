#!/bin/sh
# Train the 12 runs of docs/SHORTCUT_PLAN.md, score them on validation and apply the rule.
# About 3 hours on an Apple M4 Pro. Finished runs are skipped, so it can be started again.
# It needs `make setup`, and uses that Python directly so that a cleaned uv cache cannot stop it.
set -eu
cd "$(dirname "$0")/../.."
for seed in 0 1 2; do
  for run in random more_photos shot_negatives same_shot; do
    [ -f "results/shot_shortcut/$run-seed$seed.json" ] && continue
    echo "$(date +%T) $run seed $seed"
    .venv/bin/python -m catalog_search.training.train "$run" --seed "$seed"
  done
done
.venv/bin/python -m catalog_search.training.shortcut score
.venv/bin/python -m catalog_search.training.shortcut choose
