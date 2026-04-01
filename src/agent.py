import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .networks import QNetwork
from .replay_buffer import ReplayBuffer
from .config import Config


class DQNAgent:
    def __init__(self, config: Config):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.online = QNetwork(config.state_dim, config.action_dim, list(config.hidden_sizes)).to(self.device)
        self.optimizer = optim.Adam(self.online.parameters(), lr=config.lr)

        if config.use_target_network:
            self.target = QNetwork(config.state_dim, config.action_dim, list(config.hidden_sizes)).to(self.device)
            self.target.load_state_dict(self.online.state_dict())
            self.target.eval()
        else:
            self.target = None

        if config.use_replay_buffer:
            self.buffer = ReplayBuffer(config.buffer_capacity)
        else:
            self.buffer = None

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def epsilon(self, step: int) -> float:
        cfg = self.cfg
        fraction = min(step / cfg.epsilon_decay_steps, 1.0)
        return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)

    def select_action(self, state: np.ndarray, step: int) -> int:
        if np.random.random() < self.epsilon(step):
            return np.random.randint(self.cfg.action_dim)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online(state_t).argmax(dim=1).item()

    def greedy_action(self, state: np.ndarray) -> int:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online(state_t).argmax(dim=1).item()

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def _update_from_batch(self, states, actions, rewards, next_states, dones):
        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        q_values = self.online(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        bootstrap = self.target if self.target is not None else self.online
        with torch.no_grad():
            next_q = bootstrap(next_states_t).max(dim=1).values
            targets = rewards_t + self.cfg.gamma * next_q * (1.0 - dones_t)

        loss = nn.functional.mse_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def observe(self, state, action, reward, next_state, done, step: int):
        """Called every environment step. Returns loss if an update was performed."""
        if self.buffer is not None:
            self.buffer.push(state, action, reward, next_state, done)
            if len(self.buffer) < self.cfg.batch_size:
                return None
            if step % self.cfg.update_every != 0:
                return None
            batch = self.buffer.sample(self.cfg.batch_size)
        else:
            # Online update on single transition
            if step % self.cfg.update_every != 0:
                return None
            batch = (
                state[np.newaxis],
                np.array([action]),
                np.array([reward], dtype=np.float32),
                next_state[np.newaxis],
                np.array([float(done)], dtype=np.float32),
            )

        loss = self._update_from_batch(*batch)

        if self.target is not None and step % self.cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss
