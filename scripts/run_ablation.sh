#!/usr/bin/env bash
# Hyperparameter ablation — 5 seeds × 1M steps per config
set -euo pipefail

PYTHON="${PYTHON:-venv/bin/python}"

run_seeds() {
    # Usage: run_seeds [extra args...]
    for seed in 1 2 3 4 5; do
        echo "  seed $seed"
        $PYTHON -m src.train --seed "$seed" --total_steps 1000000 "$@"
    done
}

# ── Learning rate ────────────────────────────────────────────────────────────
echo "=== Ablation: learning rate ==="
for lr in 1e-4 1e-3 1e-2; do
    echo "-- lr=$lr"
    run_seeds --lr "$lr"
done

# ── Update-to-data ratio (update_every) ─────────────────────────────────────
echo "=== Ablation: update_every ==="
for ue in 1 4 16; do
    echo "-- update_every=$ue"
    run_seeds --update_every "$ue"
done

# ── Network size ─────────────────────────────────────────────────────────────
echo "=== Ablation: hidden_sizes ==="
echo "-- hidden_sizes=32"
run_seeds --hidden_sizes 32

echo "-- hidden_sizes=64 64"
run_seeds --hidden_sizes 64 64

echo "-- hidden_sizes=128 128 128"
run_seeds --hidden_sizes 128 128 128

# ── Exploration schedule ─────────────────────────────────────────────────────
echo "=== Ablation: epsilon_decay_steps ==="
for eps_decay in 10000 50000 200000; do
    echo "-- epsilon_decay_steps=$eps_decay"
    run_seeds --epsilon_decay_steps "$eps_decay"
done

echo "All ablation runs complete."
