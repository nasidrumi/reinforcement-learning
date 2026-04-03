# Deep Q-Learning on CartPole

Assignment 2 — Deep Reinforcement Learning

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

All commands below assume the virtualenv is active (`source venv/bin/activate`).

---

## Task 2.1 — Naive DQN (5 seeds × 1M steps)

```bash
bash scripts/run_naive.sh
```

Runs the baseline DQN (no target network, no experience replay) with seeds 1–5.
Results saved to `results/noer_notn_lr0.001_ue1_hs64x64_eps50000_seed{1..5}.json`.

---

## Task 2.2 — Hyperparameter Ablation (5 seeds × 1M steps each config)

```bash
bash scripts/run_ablation.sh
```

Sweeps one hyperparameter at a time, holding all others at their default values:

| Hyperparameter | Values tested |
|---|---|
| Learning rate (`--lr`) | `1e-4`, `1e-3`, `1e-2` |
| Update frequency (`--update_every`) | `1`, `4`, `16` |
| Network size (`--hidden_sizes`) | `32`, `64 64`, `128 128 128` |
| Exploration decay (`--epsilon_decay_steps`) | `10000`, `50000`, `200000` |

---

## Tasks 2.3 & 2.4 — Four-Way Comparison (5 seeds × 1M steps each variant)

```bash
bash scripts/run_comparison.sh
```

Trains all four DQN variants:

| Variant | Flags |
|---|---|
| Naive | _(none)_ |
| Target Network only | `--use_target_network true` |
| Experience Replay only | `--use_replay_buffer true` |
| TN + ER | `--use_target_network true --use_replay_buffer true` |

---

## Generate All Plots

```bash
python scripts/plot_all.py
```

Reads all JSON files from `results/` and writes to `plots/`:

| File | Contents |
|---|---|
| `naive_learning_curve.png` | Mean ± std return across 5 seeds (Task 2.1) |
| `ablation_lr.png` | Learning rate sweep |
| `ablation_update_ratio.png` | Update frequency sweep |
| `ablation_network_size.png` | Network size sweep |
| `ablation_exploration.png` | Exploration schedule sweep |
| `four_way_comparison.png` | Naive vs TN vs ER vs TN+ER (Tasks 2.3/2.4) |

---

## Run Everything End-to-End

```bash
bash scripts/run_naive.sh
bash scripts/run_ablation.sh
bash scripts/run_comparison.sh
python scripts/plot_all.py
```

---

## Key Hyperparameters (defaults)

| Parameter | Value |
|---|---|
| Learning rate | `1e-3` |
| Discount factor γ | `0.99` |
| Epsilon start / end | `1.0` / `0.01` |
| Epsilon decay steps | `50 000` |
| Hidden layers | `[64, 64]` |
| Batch size | `64` |
| Replay buffer capacity | `50 000` |
| Target network sync freq | `1 000` steps |
| Eval interval | `5 000` steps |
| Total steps per run | `1 000 000` |
