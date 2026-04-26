import copy
import torch
import torch.nn.functional as F
from model import Actor, QNetwork


class SACAgent:
    def __init__(self, obs_dim, act_dim, cfg):
        self.cfg = cfg
        self.device = cfg.device

        # networks
        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.q1 = QNetwork(obs_dim, act_dim).to(self.device)
        self.q2 = QNetwork(obs_dim, act_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        # freeze targets — no gradients
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

        # optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=cfg.lr_critic)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=cfg.lr_critic)

        # automatic entropy tuning
        self.target_entropy = -act_dim  # heuristic: -dim(A)
        self.log_alpha = torch.tensor(
            [cfg.init_alpha], dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs):
        """Select action for env interaction — no gradients."""
        action, _ = self.actor.get_action(obs)
        return action

    def update(self, buffer):
        """One full SAC update: Q-networks, policy, alpha, target networks."""
        obs, action, reward, next_obs, done = buffer.sample(self.cfg.batch_size)

        # --- Q-network update ---
        with torch.no_grad():
            next_action, next_log_prob = self.actor.get_action(next_obs)
            q1_target_val = self.q1_target(next_obs, next_action)
            q2_target_val = self.q2_target(next_obs, next_action)
            min_q_target = torch.min(q1_target_val, q2_target_val)
            target_q = reward + self.cfg.gamma * (1.0 - done) * (min_q_target - self.alpha.detach() * next_log_prob)

        q1_val = self.q1(obs, action)
        q2_val = self.q2(obs, action)
        q1_loss = F.mse_loss(q1_val, target_q)
        q2_loss = F.mse_loss(q2_val, target_q)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        # --- Policy update ---
        new_action, log_prob = self.actor.get_action(obs)
        q1_new = self.q1(obs, new_action)
        q2_new = self.q2(obs, new_action)
        min_q_new = torch.min(q1_new, q2_new)

        actor_loss = (self.alpha.detach() * log_prob - min_q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._soft_update(self.q1, self.q1_target)
        self._soft_update(self.q2, self.q2_target)

        return {
            "q1_loss": q1_loss.item(),
            "q2_loss": q2_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "log_prob": log_prob.mean().item(),
        }

    def _soft_update(self, source, target):
        # Polyak averaging: target = tau * source + (1 - tau) * target
        with torch.no_grad():
            for sp, tp in zip(source.parameters(), target.parameters()):
                tp.data.mul_(1.0 - self.cfg.tau)
                tp.data.add_(self.cfg.tau * sp.data)