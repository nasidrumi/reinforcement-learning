import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .networks import QNetwork
from .replay_buffer import ReplayBuffer
from .config import Config

# Small ring buffer used for online (no-ER) updates to reduce variance
_ONLINE_BUFFER_SIZE = 1000


class DQNAgent:
    def __init__(self, config: Config):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.online = QNetwork(
            config.state_dim, config.action_dim, list(config.hidden_sizes)
        ).to(self.device)
        self.optimizer = optim.Adam(self.online.parameters(), lr=config.lr)

        if config.use_target_network:
            self.target = QNetwork(
                config.state_dim, config.action_dim, list(config.hidden_sizes)
            ).to(self.device)
            self.target.load_state_dict(self.online.state_dict())
            self.target.eval()
        else:
            self.target = None

        if config.use_replay_buffer:
            self.buffer = ReplayBuffer(config.buffer_capacity)
            self._online_buf = None
        else:
            self.buffer = None
            # Small recent-transitions buffer to reduce single-step update variance
            self._online_buf = ReplayBuffer(_ONLINE_BUFFER_SIZE)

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
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online(state_t).argmax(dim=1).item()

    def greedy_action(self, state: np.ndarray) -> int:
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online(state_t).argmax(dim=1).item()

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def _update_from_batch(self, states, actions, rewards, next_states, dones):
        # Explicit float32 conversion — CartPole obs are float64 by default
        states_t      = torch.tensor(np.array(states),      dtype=torch.float32).to(self.device)
        actions_t     = torch.tensor(np.array(actions),     dtype=torch.long).to(self.device)
        rewards_t     = torch.tensor(np.array(rewards),     dtype=torch.float32).to(self.device)
        next_states_t = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        dones_t       = torch.tensor(np.array(dones),       dtype=torch.float32).to(self.device)

        # Q(s, a) for the taken actions only
        q_values = self.online(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target: r + γ * max_a' Q_target(s', a') * (1 - done)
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
        """Store transition and (conditionally) perform a gradient update."""
        if self.buffer is not None:
            # ── Experience Replay path ────────────────────────────────────
            self.buffer.push(state, action, reward, next_state, done)
            # Wait until the buffer has enough transitions to form a full batch
            if len(self.buffer) < self.cfg.batch_size:
                return None
            if step % self.cfg.update_every != 0:
                return None
            batch = self.buffer.sample(self.cfg.batch_size)
        else:
            # ── Online path: keep a small ring buffer for variance reduction ─
            self._online_buf.push(state, action, reward, next_state, done)
            if step % self.cfg.update_every != 0:
                return None
            buf_size = len(self._online_buf)
            if buf_size < self.cfg.batch_size:
                # Fall back to whatever is available (at least 1)
                batch_size = buf_size
            else:
                batch_size = self.cfg.batch_size
            batch = self._online_buf.sample(batch_size)

        loss = self._update_from_batch(*batch)

        # Sync target network — re-assert eval mode after load_state_dict
        if self.target is not None and step % self.cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.target.eval()

        return loss
