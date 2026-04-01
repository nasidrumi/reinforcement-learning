import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.states = np.empty((capacity,), dtype=object)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.next_states = np.empty((capacity,), dtype=object)
        self.dones = np.empty((capacity,), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def push(self, state, action, reward, next_state, done):
        self.states[self._ptr] = state
        self.actions[self._ptr] = action
        self.rewards[self._ptr] = reward
        self.next_states[self._ptr] = next_state
        self.dones[self._ptr] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self._size, size=batch_size)
        return (
            np.stack(self.states[idxs]),
            self.actions[idxs],
            self.rewards[idxs],
            np.stack(self.next_states[idxs]),
            self.dones[idxs],
        )

    def __len__(self):
        return self._size
