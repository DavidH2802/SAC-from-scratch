import torch


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, num_envs, device="cuda"):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = device
        self.size = 0
        self.ptr = 0

        # pre-allocate on GPU
        self.obs = torch.zeros(capacity, obs_dim, device=device)
        self.action = torch.zeros(capacity, act_dim, device=device)
        self.reward = torch.zeros(capacity, device=device)
        self.next_obs = torch.zeros(capacity, obs_dim, device=device)
        self.done = torch.zeros(capacity, device=device)

    def add(self, obs, action, reward, next_obs, done):
        batch = obs.shape[0]

        if self.ptr + batch <= self.capacity:
            idx = slice(self.ptr, self.ptr + batch)
            self.obs[idx] = obs
            self.action[idx] = action
            self.reward[idx] = reward
            self.next_obs[idx] = next_obs
            self.done[idx] = done.float()
        else:
            first = self.capacity - self.ptr
            self.obs[self.ptr:] = obs[:first]
            self.action[self.ptr:] = action[:first]
            self.reward[self.ptr:] = reward[:first]
            self.next_obs[self.ptr:] = next_obs[:first]
            self.done[self.ptr:] = done[:first].float()

            remaining = batch - first
            self.obs[:remaining] = obs[first:]
            self.action[:remaining] = action[first:]
            self.reward[:remaining] = reward[first:]
            self.next_obs[:remaining] = next_obs[first:]
            self.done[:remaining] = done[first:].float()

        self.ptr = (self.ptr + batch) % self.capacity
        self.size = min(self.size + batch, self.capacity)

    def sample(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[idx],
            self.action[idx],
            self.reward[idx],
            self.next_obs[idx],
            self.done[idx],
        )

    def ready(self, batch_size):
        return self.size >= batch_size