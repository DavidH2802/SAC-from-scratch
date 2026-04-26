import copy
import torch
import torch.nn.functional as F
from model import Actor, QNetwork


class SACAgent:
    def __init__(self, obs_dim, act_dim, cfg):
        self.cfg = cfg
        self.device = cfg.device

        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.q1 = QNetwork(obs_dim, act_dim).to(self.device)
        self.q2 = QNetwork(obs_dim, act_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        # freeze targets
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=cfg.lr_critic)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=cfg.lr_critic)

        # entropy tuning
        self.target_entropy = -act_dim
        self.log_alpha = torch.tensor(
            [cfg.init_alpha], dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs):
        action, _ = self.actor.get_action(obs)
        return action

    def update(self, buffer):
        obs, action, reward, next_obs, done = buffer.sample(self.cfg.batch_size)

        with torch.no_grad():
            next_action, next_log_prob = self.actor.get_action(next_obs)
            q1_target_val = self.q1_target(next_obs, next_action)