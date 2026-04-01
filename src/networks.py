import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: list[int] = [64, 64]):
        super().__init__()

        layers = []
        in_size = state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        layers.append(nn.Linear(in_size, action_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, state):
        return self.net(state)
