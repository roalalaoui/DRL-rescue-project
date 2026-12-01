"""
Environment visualisations and agent trajectories.

    python visualize.py --envs                 # static vs dynamic maps (no models needed)
    python visualize.py --trajectories         # paths of the trained agents
    python visualize.py --gif dqn_static       # animated episode: dqn_static | dqn_dynamic | ppo_dynamic
Outputs go to figures/.
"""
import argparse
import os

os.environ.setdefault("MPLBACKEND", "Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from environments.factory import make_env
from environments.rescue_envs import arena_legend_handles, draw_arena
from evaluation import run_episodes


def plot_environments():
    """Static map and the dynamic map at several times (fires grow, obstacles move)."""
    st, dy = make_env("static").unwrapped, make_env("dynamic").unwrapped
    st.reset(seed=0, options={"layout_seed": config.LAYOUT_SEED})
    dy.reset(seed=0, options={"layout_seed": config.LAYOUT_SEED})
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.8))
    draw_arena(axes[0], st, title="STATIC environment (t = any)")
    for ax, t in zip(axes[1:], (0, 30, 70)):
        draw_arena(ax, dy, t=t, title=f"DYNAMIC environment, t = {t} s")
    fig.legend(handles=arena_legend_handles(), loc="lower center", ncol=6, fontsize=8)
    fig.subplots_adjust(bottom=0.1)
    path = f"{config.FIGURES_DIR}/environments_overview.png"
    fig.savefig(path, dpi=130); plt.close(fig); print("saved", path)


def _load_policies():
    pol = {}
    p = f"{config.MODELS_DIR}/dqn_static_best.pt"
    if os.path.exists(p):
        a, _ = DQNAgent.load(p)
        pol["DQN (trained static)"] = (a.greedy_act, "static"), (a.greedy_act, "dynamic")
    p = f"{config.MODELS_DIR}/ppo_dynamic_best.pt"
    if os.path.exists(p):
        a, _ = PPOAgent.load(p)
        pol["PPO (trained dynamic)"] = ((a.greedy_act, "dynamic"),)
    return pol


def plot_trajectories(n_episodes=5):
    """Draw the path of the robot (colour = time) for a few evaluation episodes."""
    cases = []
    p = f"{config.MODELS_DIR}/dqn_static_best.pt"
    if os.path.exists(p):
        a, _ = DQNAgent.load(p)
        cases += [("DQN in STATIC", a.greedy_act, "static"), ("DQN in DYNAMIC (no retraining)", a.greedy_act, "dynamic")]
    p = f"{config.MODELS_DIR}/ppo_dynamic_best.pt"
    if os.path.exists(p):
        a, _ = PPOAgent.load(p)
        cases += [("PPO in DYNAMIC", a.greedy_act, "dynamic")]
    if not cases:
        print("no trained models found"); return
    fig, axes = plt.subplots(1, len(cases), figsize=(6.5 * len(cases), 7))
    axes = np.atleast_1d(axes)
    for ax, (title, pol, kind) in zip(axes, cases):
        eps = run_episodes(pol, kind, config.EVAL_SEEDS[:n_episodes], record_traj=True)
        env = make_env(kind).unwrapped
        env.reset(seed=0, options={"layout_seed": config.LAYOUT_SEED})
        draw_arena(ax, env, t=0)
        for e in eps:
            tr = np.array(e["traj"])
            ax.plot(tr[:, 0], tr[:, 1], lw=1.6, alpha=0.85, color="#06d6a0" if e["success"] else "#ef233c", zorder=9)
            ax.plot(*tr[-1], "s", color="black", ms=5, zorder=10)
        ok = sum(e["success"] for e in eps)
        ax.set_title(f"{title}\n{n_episodes} episodes: green = success ({ok}/{n_episodes}), red = failure", fontsize=10)
    fig.tight_layout()
    path = f"{config.FIGURES_DIR}/trajectories.png"
    fig.savefig(path, dpi=130); plt.close(fig); print("saved", path)


def make_gif(which, every=4, seed=1000):
    """Animated GIF of one episode. `which` in {dqn_static, dqn_dynamic, ppo_dynamic}."""
    if which.startswith("dqn"):
        agent, _ = DQNAgent.load(f"{config.MODELS_DIR}/dqn_static_best.pt")
    else:
        agent, _ = PPOAgent.load(f"{config.MODELS_DIR}/ppo_dynamic_best.pt")
    kind = which.split("_")[1]
    env = make_env(kind, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed, layout_seed=config.LAYOUT_SEED)
    frames, done, t = [env.unwrapped.render()], False, 0
    with torch.no_grad():
        while not done:
            obs, _, term, trunc, _ = env.step(agent.greedy_act(obs))
            done, t = term or trunc, t + 1
            if t % every == 0 or done:
                frames.append(env.unwrapped.render())
    path = f"{config.FIGURES_DIR}/episode_{which}.gif"
    imageio.mimsave(path, frames, duration=0.08, loop=0)
    print(f"saved {path} ({len(frames)} frames, success={env.unwrapped.success})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", action="store_true")
    ap.add_argument("--trajectories", action="store_true")
    ap.add_argument("--gif", choices=["dqn_static", "dqn_dynamic", "ppo_dynamic"])
    a = ap.parse_args()
    if a.envs: plot_environments()
    if a.trajectories: plot_trajectories()
    if a.gif: make_gif(a.gif)
    if not (a.envs or a.trajectories or a.gif):
        plot_environments(); plot_trajectories()
