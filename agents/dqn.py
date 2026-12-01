"""
Double DQN agent (value-based, off-policy).

Ideas in a nutshell
  * A neural network Q(s, a) predicts the expected future reward of each of the 9 actions.
  * Experience (s, a, r, s', done) is stored in a replay buffer and sampled randomly,
    which breaks the correlation between consecutive steps.
  * A slowly-updated TARGET network makes the learning target stable.
  * "Double" DQN: the ONLINE network picks the best next action, the TARGET network
    evaluates it. This reduces the over-estimation of Q-values of plain DQN.
  * Optional dueling head (V(s) + A(s,a)) = an "advanced variant" (config: dueling=True).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(256, 256), dueling=False):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.value = nn.Linear(last, 1)
            self.adv = nn.Linear(last, n_actions)
        else:
            self.q = nn.Linear(last, n_actions)

    def forward(self, x):
        z = self.body(x)
        if self.dueling:
            a = self.adv(z)
            return self.value(z) + a - a.mean(dim=1, keepdim=True)
        return self.q(z)


class ReplayBuffer:
    """Fixed-size circular buffer stored in numpy arrays (fast and memory friendly)."""

    def __init__(self, capacity, obs_dim):
        self.capacity, self.idx, self.size = capacity, 0, 0
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.disc = np.zeros(capacity, np.float32)   # discount to apply to the bootstrap value (gamma^steps)
        self.done = np.zeros(capacity, np.float32)   # 1 only for TRUE termination (not time-limit)

    def add(self, s, a, r, s2, disc, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i] = s, a, r, s2
        self.disc[i], self.done[i] = disc, done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ix = np.random.randint(0, self.size, size=batch_size)
        return (torch.from_numpy(self.s[ix]), torch.from_numpy(self.a[ix]),
                torch.from_numpy(self.r[ix]), torch.from_numpy(self.s2[ix]),
                torch.from_numpy(self.disc[ix]), torch.from_numpy(self.done[ix]))


class DQNAgent:
    def __init__(self, obs_dim, n_actions, hp):
        self.n_actions = n_actions
        self.hp = hp
        self.online = QNetwork(obs_dim, n_actions, hp["hidden"], hp["dueling"])
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=hp["lr"])
        self.obs_dim = obs_dim

    # -- acting ---------------------------------------------------------------
    @torch.no_grad()
    def greedy_act(self, obs):
        q = self.online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs, epsilon):
        """epsilon-greedy: random action with probability epsilon, otherwise the best one."""
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)
        return self.greedy_act(obs)

    # -- learning -------------------------------------------------------------
    def update(self, batch):
        s, a, r, s2, disc, done = batch
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_next = self.online(s2).argmax(dim=1, keepdim=True)          # online picks
            q_next = self.target(s2).gather(1, best_next).squeeze(1)         # target evaluates
            y = r + disc * (1.0 - done) * q_next          # r is the n-step return
        loss = F.smooth_l1_loss(q, y)                                        # Huber loss
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.hp["grad_clip"])
        self.opt.step()
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    # -- persistence ----------------------------------------------------------
    def save(self, path, extra=None):
        torch.save(dict(state_dict=self.online.state_dict(), obs_dim=self.obs_dim,
                        n_actions=self.n_actions, hp=self.hp, extra=extra or {}), path)

    @staticmethod
    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = DQNAgent(ck["obs_dim"], ck["n_actions"], ck["hp"])
        agent.online.load_state_dict(ck["state_dict"])
        agent.sync_target()
        agent.online.eval()
        return agent, ck
