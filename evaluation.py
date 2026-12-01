"""
Evaluation helpers - the SAME function is used for every agent and every environment,
which guarantees identical evaluation conditions.

Rules of a fair evaluation (enforced here):
  * the environment uses its ORIGINAL reward (no overrides),
  * the policy is frozen (torch.no_grad, no learning, no exploration noise),
  * every agent is tested on the same episode seeds and the same layout.
"""
import torch

import config
from environments.factory import make_env
from utils import step_repeat


def run_episodes(policy_fn, env_kind, seeds, layout_seeds=None, record_traj=False):
    """
    policy_fn   : function obs -> action (int)
    env_kind    : "static" | "dynamic"
    seeds       : list of episode seeds (control the robot's initial heading)
    layout_seeds: None -> the TP maze (LAYOUT_SEED) for every episode,
                  or a list (same length as seeds) of layout seeds (unseen mazes).
    Returns a list of dicts (one per episode). If record_traj, each dict also has "traj".
    """
    env = make_env(env_kind)                        # original reward, no overrides
    rows = []
    with torch.no_grad():
        for i, seed in enumerate(seeds):
            layout = config.LAYOUT_SEED if layout_seeds is None else layout_seeds[i]
            obs, _ = env.reset(seed=seed, layout_seed=layout)
            traj = [env.unwrapped.pos.copy()] if record_traj else None
            done = False
            while not done:
                # same action repeat as in training
                obs, _, term, trunc, info, _ = step_repeat(env, policy_fn(obs), config.ACTION_REPEAT)
                done = term or trunc
                if record_traj:
                    traj.append(env.unwrapped.pos.copy())
            row = dict(info["episode"], seed=seed, layout_seed=layout)
            if record_traj:
                row["traj"] = traj
            rows.append(row)
    return rows


def summarize(rows):
    """Mean metrics of a list of episode dicts (used for the quick validation logs)."""
    n = len(rows)
    return dict(
        success=sum(r["success"] for r in rows) / n,
        ret=sum(r["ret"] for r in rows) / n,
        steps=sum(r["steps"] for r in rows) / n,
        collisions=sum(r["collisions"] for r in rows) / n,
    )
