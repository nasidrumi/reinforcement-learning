#!/usr/bin/env bash
# Four-way comparison: Naive / TN / ER / TN+ER — 5 seeds × 1M steps each
set -euo pipefail

PYTHON="${PYTHON:-venv/bin/python}"

run_seeds() {
    for seed in 1 2 3 4 5; do
        echo "  seed $seed"
        $PYTHON -m src.train --seed "$seed" --total_steps 1000000 "$@"
    done
}

echo "=== Naive (no TN, no ER) ==="
run_seeds --use_target_network false --use_replay_buffer false

echo "=== Target Network only ==="
run_seeds --use_target_network true --use_replay_buffer false

echo "=== Experience Replay only ==="
run_seeds --use_target_network false --use_replay_buffer true

echo "=== Target Network + Experience Replay ==="
run_seeds --use_target_network true --use_replay_buffer true

echo "All comparison runs complete."
