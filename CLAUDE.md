# Project Context

This is a university assignment on Deep Q-Learning (DQN) for CartPole.

## Tech Stack
- Python 3.10+, PyTorch, Gymnasium, NumPy, Matplotlib

## Key Requirements
- ~1,000,000 environment steps per run
- 5 random seeds per configuration
- Toggleable Experience Replay (ER) and Target Network (TN)
- Hyperparameter ablation: learning rate, update-to-data ratio, network size, exploration
- Learning curves: mean return over environment steps with std shading
- Final comparison plot: Naive vs TN vs ER vs TN+ER

## Code Structure
- src/networks.py — Q-network (MLP)
- src/replay_buffer.py — circular replay buffer
- src/agent.py — DQN agent with epsilon-greedy
- src/train.py — training loop
- src/utils.py — plotting utilities
- src/config.py — hyperparameter dataclass
```

