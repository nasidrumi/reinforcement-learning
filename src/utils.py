import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curve(steps, returns, label: str = "", ax=None, color=None):
    """Plot a single learning curve. returns can be 1-D or 2-D (seeds × evals)."""
    returns = np.array(returns)
    if ax is None:
        _, ax = plt.subplots()

    if returns.ndim == 2:
        mean = returns.mean(axis=0)
        std = returns.std(axis=0)
        ax.plot(steps, mean, label=label, color=color)
        ax.fill_between(steps, mean - std, mean + std, alpha=0.2, color=color)
    else:
        ax.plot(steps, returns, label=label, color=color)

    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean return")
    return ax


def plot_comparison(results: dict, title: str = "DQN variants on CartPole"):
    """
    results: {label: (steps_array, returns_array)}
    returns_array may be 1-D or 2-D (seeds × evals).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (label, (steps, returns)) in enumerate(results.items()):
        plot_learning_curve(steps, returns, label=label, ax=ax,
                            color=colors[i % len(colors)])
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig
