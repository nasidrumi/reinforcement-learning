"""
Load all JSON results from results/ and generate all plots into plots/.
Usage: python scripts/plot_all.py [--results_dir results] [--plots_dir plots]
"""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 150, "font.size": 11})


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_results(results_dir: str) -> list[dict]:
    runs = []
    for p in sorted(Path(results_dir).glob("*.json")):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def group_by(runs: list[dict], key_fn) -> dict:
    groups = defaultdict(list)
    for r in runs:
        groups[key_fn(r)].append(r)
    return dict(groups)


def filter_group(group: list[dict]) -> list[dict]:
    """Keep only runs whose actual step count matches the group maximum.

    This drops short test/debug runs (e.g. seed42 at 10K) from groups where
    the canonical runs are 1M steps, so they don't truncate the x-axis.
    """
    max_steps = max(r["steps"][-1] for r in group)
    return [r for r in group if r["steps"][-1] == max_steps]


def stack_returns(group: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (steps, returns_2d) where returns_2d has shape (n_seeds, n_evals).

    After filtering short runs, interpolate every run onto the grid of the
    run with the most evaluation points so the full x-range is preserved.
    """
    group = filter_group(group)
    all_steps = [np.array(r["steps"]) for r in group]
    # Use the densest (longest) step array as the common grid
    common_steps = all_steps[np.argmax([len(s) for s in all_steps])]

    interp_returns = []
    for r in group:
        s = np.array(r["steps"])
        v = np.array(r["returns"])
        interp_returns.append(np.interp(common_steps, s, v))

    return common_steps, np.array(interp_returns)


def plot_group(groups: dict, title: str, out_path: str,
               xlabel: str = "Environment steps", ylabel: str = "Mean return"):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, group) in enumerate(groups.items()):
        steps, returns = stack_returns(group)
        mean = returns.mean(axis=0)
        std = returns.std(axis=0)
        c = colors[i % len(colors)]
        ax.plot(steps, mean, label=label, color=c)
        ax.fill_between(steps, mean - std, mean + std, alpha=0.2, color=c)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved → {out_path}")


# ── Key extractors ────────────────────────────────────────────────────────────

def variant_label(r: dict) -> str:
    cfg = r["config"]
    er = cfg["use_replay_buffer"]
    tn = cfg["use_target_network"]
    if tn and er:   return "TN + ER"
    if tn:          return "TN only"
    if er:          return "ER only"
    return "Naive"


def is_default(cfg: dict, skip_key: str) -> bool:
    """True if all HPs are at their defaults except skip_key."""
    defaults = dict(
        lr=1e-3,
        update_every=1,
        hidden_sizes=[64, 64],
        epsilon_decay_steps=50000,
        use_target_network=False,
        use_replay_buffer=False,
    )
    for k, v in defaults.items():
        if k == skip_key:
            continue
        if cfg.get(k) != v:
            return False
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main(results_dir: str, plots_dir: str):
    runs = load_results(results_dir)
    if not runs:
        print(f"No JSON files found in {results_dir}/")
        return

    # ── Naive learning curve ─────────────────────────────────────────────────
    naive_runs = [r for r in runs
                  if not r["config"]["use_target_network"]
                  and not r["config"]["use_replay_buffer"]]
    if naive_runs:
        plot_group(
            {"Naive DQN": naive_runs},
            title="Naive DQN on CartPole",
            out_path=f"{plots_dir}/naive_learning_curve.png",
        )

    # ── Ablation: learning rate ───────────────────────────────────────────────
    lr_runs = [r for r in runs if is_default(r["config"], "lr")]
    if lr_runs:
        groups = group_by(lr_runs, lambda r: f"lr={r['config']['lr']}")
        plot_group(groups, title="Ablation: Learning Rate",
                   out_path=f"{plots_dir}/ablation_lr.png")

    # ── Ablation: update_every ────────────────────────────────────────────────
    ue_runs = [r for r in runs if is_default(r["config"], "update_every")]
    if ue_runs:
        groups = group_by(ue_runs, lambda r: f"update_every={r['config']['update_every']}")
        plot_group(groups, title="Ablation: Update-to-Data Ratio",
                   out_path=f"{plots_dir}/ablation_update_ratio.png")

    # ── Ablation: network size ────────────────────────────────────────────────
    hs_runs = [r for r in runs if is_default(r["config"], "hidden_sizes")]
    if hs_runs:
        def hs_label(r):
            return "hidden=" + "×".join(str(h) for h in r["config"]["hidden_sizes"])
        groups = group_by(hs_runs, hs_label)
        plot_group(groups, title="Ablation: Network Size",
                   out_path=f"{plots_dir}/ablation_network_size.png")

    # ── Ablation: exploration ─────────────────────────────────────────────────
    eps_runs = [r for r in runs if is_default(r["config"], "epsilon_decay_steps")]
    if eps_runs:
        groups = group_by(eps_runs,
                          lambda r: f"eps_decay={r['config']['epsilon_decay_steps']}")
        plot_group(groups, title="Ablation: Exploration Schedule",
                   out_path=f"{plots_dir}/ablation_exploration.png")

    # ── Four-way comparison ───────────────────────────────────────────────────
    # Include runs at default HPs (lr, update_every, hidden_sizes, eps_decay)
    def is_default_hp(r):
        cfg = r["config"]
        return (cfg["lr"] == 1e-3
                and cfg["update_every"] == 1
                and cfg["hidden_sizes"] == [64, 64]
                and cfg["epsilon_decay_steps"] == 50000)

    comp_runs = [r for r in runs if is_default_hp(r)]
    if comp_runs:
        groups = group_by(comp_runs, variant_label)
        # Consistent order
        ordered = {k: groups[k] for k in ["Naive", "TN only", "ER only", "TN + ER"]
                   if k in groups}
        plot_group(ordered, title="Four-Way Comparison: DQN Variants",
                   out_path=f"{plots_dir}/four_way_comparison.png")

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--plots_dir", default="plots")
    args = parser.parse_args()
    main(args.results_dir, args.plots_dir)
