import torch
import torch.nn as nn
import math
from torch.distributions import Normal


def init_weights(module, gain=1.0):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(256, act_dim)
        self.log_std_head = nn.Linear(256, act_dim)

        self.net.apply(lambda m: init_weights(m, gain=1.0))
        init_weights(self.mean_head, gain=0.01)
        init_weights(self.log_std_head, gain=0.01)

        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2

    def forward(self, obs):
        x = self.net(obs)
        mean = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def get_action(self, obs):
        mean, log_std = self.forward(obs)
        dist = Normal(mean, log_std.exp())
        raw_action = dist.rsample()

        action = torch.tanh(raw_action)

        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        log_prob -= (2 * (math.log(2) - raw_action - torch.nn.functional.softplus(-2 * raw_action))).sum(dim=-1)

        return action, log_prob

    def get_deterministic_action(self, obs):
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

        self.net.apply(lambda m: init_weights(m, gain=1.0))
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.01)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x).squeeze(-1)