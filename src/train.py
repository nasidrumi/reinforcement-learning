import argparse
import json
import os
import numpy as np
import torch
import gymnasium as gym

from .config import Config
from .agent import DQNAgent


def evaluate(agent: DQNAgent, env: gym.Env, n_episodes: int = 5) -> float:
    returns = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            action = agent.greedy_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


def train(cfg: Config):
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = gym.make("CartPole-v1")
    env.reset(seed=cfg.seed)

    agent = DQNAgent(cfg)

    steps_log = []   # environment step counts at each eval
    returns_log = [] # mean eval return at each eval

    state, _ = env.reset()
    episode_return = 0.0
    episode = 0
    step = 0

    while step < cfg.total_steps:
        action = agent.select_action(state, step)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.observe(state, action, reward, next_state, done, step)

        state = next_state
        episode_return += reward
        step += 1

        if done:
            episode += 1
            state, _ = env.reset()
            episode_return = 0.0

        if step % cfg.eval_interval == 0:
            mean_return = evaluate(agent, gym.make("CartPole-v1"))
            steps_log.append(step)
            returns_log.append(mean_return)
            eps = agent.epsilon(step)
            print(f"step {step:>8d} | eval return {mean_return:6.1f} | eps {eps:.3f}")

    env.close()
    return np.array(steps_log), np.array(returns_log)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN on CartPole")
    defaults = Config()
    for field_name, field_val in defaults.__dict__.items():
        arg_type = type(field_val)
        if arg_type == bool:
            parser.add_argument(f"--{field_name}", type=lambda x: x.lower() == "true",
                                default=field_val)
        elif arg_type == tuple:
            parser.add_argument(f"--{field_name}", type=int, nargs="+",
                                default=list(field_val))
        else:
            parser.add_argument(f"--{field_name}", type=arg_type, default=field_val)
    return parser.parse_args()


def make_run_name(cfg: Config) -> str:
    """Build a descriptive filename stem from the config."""
    er = "er" if cfg.use_replay_buffer else "noer"
    tn = "tn" if cfg.use_target_network else "notn"
    hs = "x".join(str(h) for h in cfg.hidden_sizes)
    return (
        f"{er}_{tn}"
        f"_lr{cfg.lr}"
        f"_ue{cfg.update_every}"
        f"_hs{hs}"
        f"_eps{cfg.epsilon_decay_steps}"
        f"_seed{cfg.seed}"
    )


def save_results(steps, returns, cfg: Config, out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    name = make_run_name(cfg)
    path = os.path.join(out_dir, f"{name}.json")
    data = {
        "run_name": name,
        "config": cfg.__dict__,
        "steps": steps.tolist(),
        "returns": returns.tolist(),
    }
    # tuple not JSON-serialisable — convert hidden_sizes
    data["config"]["hidden_sizes"] = list(cfg.hidden_sizes)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved → {path}")
    return path


if __name__ == "__main__":
    args = parse_args()
    cfg = Config(**vars(args))
    if isinstance(cfg.hidden_sizes, list):
        cfg.hidden_sizes = tuple(cfg.hidden_sizes)
    steps, returns = train(cfg)
    save_results(steps, returns, cfg)
    print(f"\nDone. Final eval return: {returns[-1]:.1f}")
