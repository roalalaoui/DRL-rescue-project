"""
PPO agent (Proximal Policy Optimisation) - an Actor-Critic, on-policy algorithm.

Ideas in a nutshell
  * ACTOR  : network that outputs a probability for each of the 9 actions (the policy).
  * CRITIC : network that estimates the state value V(s) (how good is this situation).
  * We collect a batch of experience with the CURRENT policy, compute ADVANTAGES with
    GAE (how much better was an action than expected), then improve the policy for a few
    epochs. The "clipped" objective stops each update from changing the policy too much,
    which makes training stable.
  * An entropy bonus keeps the policy exploring.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _mlp(inp, hidden, out, out_gain):
    layers, last = [], inp
    for h in hidden:
        lin = nn.Linear(last, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        last = h
    head = nn.Linear(last, out)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden, n_actions, 0.01)   # small init -> near-uniform policy
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)

    def dist_and_value(self, obs):
        return Categorical(logits=self.actor(obs)), self.critic(obs).squeeze(-1)


class RunningMeanStd:
    """Running mean/variance (used to scale rewards, a standard PPO trick)."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_n = x.mean(), x.var(), x.size
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
        self.var, self.count = m2 / tot, tot


class PPOAgent:
    def __init__(self, obs_dim, n_actions, hp):
        self.hp, self.obs_dim, self.n_actions = hp, obs_dim, n_actions
        self.net = ActorCritic(obs_dim, n_actions, hp["hidden"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=hp["lr"], eps=1e-5)

    # -- acting ---------------------------------------------------------------
    @torch.no_grad()
    def act_batch(self, obs):
        """Sample actions for a batch of observations. Returns actions, log-probs, values."""
        dist, value = self.net.dist_and_value(torch.as_tensor(obs, dtype=torch.float32))
        a = dist.sample()
        return a.numpy(), dist.log_prob(a).numpy(), value.numpy()

    @torch.no_grad()
    def value(self, obs):
        _, v = self.net.dist_and_value(torch.as_tensor(obs, dtype=torch.float32))
        return v.numpy()

    @torch.no_grad()
    def greedy_act(self, obs):
        """Deterministic action (most probable one) - used for evaluation."""
        logits = self.net.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(logits.argmax(dim=1).item())

    @torch.no_grad()
    def sample_act(self, obs):
        logits = self.net.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(Categorical(logits=logits).sample().item())

    # -- learning -------------------------------------------------------------
    def update(self, obs, actions, old_logp, advantages, returns, lr):
        """One PPO update on a flat batch (numpy arrays). Returns diagnostics."""
        hp = self.hp
        for g in self.opt.param_groups:
            g["lr"] = lr
        obs = torch.as_tensor(obs, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.int64)
        old_logp = torch.as_tensor(old_logp, dtype=torch.float32)
        adv = torch.as_tensor(advantages, dtype=torch.float32)
        ret = torch.as_tensor(returns, dtype=torch.float32)
        n = obs.shape[0]
        stats = dict(pg=0.0, vf=0.0, ent=0.0, kl=0.0, n=0)
        for _ in range(hp["epochs"]):
            perm = torch.randperm(n)
            for start in range(0, n, hp["minibatch_size"]):
                ix = perm[start:start + hp["minibatch_size"]]
                dist, value = self.net.dist_and_value(obs[ix])
                logp = dist.log_prob(actions[ix])
                ratio = torch.exp(logp - old_logp[ix])
                a = adv[ix]
                a = (a - a.mean()) / (a.std() + 1e-8)               # normalise advantages
                pg = -torch.min(ratio * a,
                                torch.clamp(ratio, 1 - hp["clip_eps"], 1 + hp["clip_eps"]) * a).mean()
                vf = 0.5 * (value - ret[ix]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pg + hp["vf_coef"] * vf - hp["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), hp["max_grad_norm"])
                self.opt.step()
                stats["pg"] += pg.item(); stats["vf"] += vf.item(); stats["ent"] += ent.item()
                stats["kl"] += (old_logp[ix] - logp).mean().item(); stats["n"] += 1
        return {k: v / stats["n"] for k, v in stats.items() if k != "n"}

    # -- persistence ----------------------------------------------------------
    def save(self, path, extra=None):
        torch.save(dict(state_dict=self.net.state_dict(), obs_dim=self.obs_dim,
                        n_actions=self.n_actions, hp=self.hp, extra=extra or {}), path)

    @staticmethod
    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        agent = PPOAgent(ck["obs_dim"], ck["n_actions"], ck["hp"])
        agent.net.load_state_dict(ck["state_dict"])
        agent.net.eval()
        return agent, ck
