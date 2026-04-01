#!/usr/bin/env bash
# Naive DQN (no target network, no replay buffer) — 5 seeds × 1M steps
set -euo pipefail

PYTHON="${PYTHON:-venv/bin/python}"
RESULTS_DIR="results"

echo "=== Naive DQN ==="
for seed in 1 2 3 4 5; do
    echo "--- seed $seed ---"
    $PYTHON -m src.train \
        --seed "$seed" \
        --total_steps 1000000 \
        --use_target_network false \
        --use_replay_buffer false
done

echo "All naive runs complete. Results in $RESULTS_DIR/"
