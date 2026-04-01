from dataclasses import dataclass, field


@dataclass
class Config:
    state_dim: int = 4
    action_dim: int = 2
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 50000
    hidden_sizes: tuple = (64, 64)
    batch_size: int = 64
    buffer_capacity: int = 50000
    target_update_freq: int = 1000
    use_target_network: bool = False
    use_replay_buffer: bool = False
    update_every: int = 1
    total_steps: int = 1000000
    seed: int = 42
    eval_interval: int = 5000
