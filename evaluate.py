"""
STAGES 2 and 4 - Evaluate the trained agents with IDENTICAL conditions.

    python evaluate.py --agent dqn      # stage 2: DQN (trained on static) in static AND dynamic
    python evaluate.py --agent ppo      # stage 4: PPO (trained on dynamic) in dynamic (+ static as extra)
    python evaluate.py --agent all
    python evaluate.py --agent all --ckpt final     # use the final weights instead of the best ones

Protocol
  primary  : the TP maze (layout seed 21), 100 episodes with seeds 1000..1099
  heldout  : 30 UNSEEN mazes (layout seeds 10000..10029) -> generalisation (extra analysis)
The DQN is evaluated in the dynamic environment WITHOUT retraining: we compute a hash of
its weights before and after and assert that they are identical.
Original environment rewards are used (no reward overrides) so returns are comparable.
"""
import argparse
import csv
import os

import config
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from environments.factory import check_env_unchanged
from evaluation import run_episodes
from utils import state_dict_hash

FIELDS = ["agent", "train_env", "eval_env", "protocol", "seed", "layout_seed", "ret", "steps", "success",
          "rescued", "died", "final_health", "wall_bumps", "mover_hits", "fire_steps", "collisions"]


def evaluate_agent(name, policy_fn, train_env, eval_envs, include_heldout=True):
    rows = []
    for eval_env in eval_envs:
        for protocol in (["primary", "heldout"] if include_heldout else ["primary"]):
            if protocol == "primary":
                eps = run_episodes(policy_fn, eval_env, config.EVAL_SEEDS)
            else:
                seeds = list(range(len(config.HELDOUT_LAYOUTS)))
                eps = run_episodes(policy_fn, eval_env, seeds, layout_seeds=config.HELDOUT_LAYOUTS)
            for e in eps:
                rows.append(dict(agent=name, train_env=train_env, eval_env=eval_env, protocol=protocol,
                                 **{k: e[k] for k in FIELDS if k in e}))
            sr = sum(e["success"] for e in eps) / len(eps)
            mr = sum(e["ret"] for e in eps) / len(eps)
            mc = sum(e["collisions"] for e in eps) / len(eps)
            print(f"  {name:>4} trained on {train_env:<7} -> eval {eval_env:<7} [{protocol:<7}] "
                  f"success={sr:5.1%}  return={mr:8.2f}  collisions/ep={mc:7.1f}", flush=True)
    return rows


def save_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["dqn", "ppo", "all"], default="all")
    p.add_argument("--ckpt", choices=["best", "final"], default="best")
    p.add_argument("--stochastic-ppo", action="store_true", help="sample PPO actions instead of argmax")
    p.add_argument("--no-heldout", action="store_true", help="skip the unseen-maze test")
    args = p.parse_args()
    check_env_unchanged()

    if args.agent in ("dqn", "all"):
        path = f"{config.MODELS_DIR}/dqn_static_{args.ckpt}.pt"
        agent, _ = DQNAgent.load(path)
        before = state_dict_hash(agent.online.state_dict())
        print(f"DQN weights SHA-256 before evaluation: {before[:16]}...")
        rows = evaluate_agent("DQN", agent.greedy_act, "static", ["static", "dynamic"], not args.no_heldout)
        after = state_dict_hash(agent.online.state_dict())
        assert before == after, "DQN weights changed during evaluation!"
        print(f"DQN weights SHA-256 after  evaluation: {after[:16]}...  -> identical, NO retraining")
        save_rows(f"{config.RESULTS_DIR}/eval_dqn.csv", rows)

    if args.agent in ("ppo", "all"):
        path = f"{config.MODELS_DIR}/ppo_dynamic_{args.ckpt}.pt"
        agent, _ = PPOAgent.load(path)
        policy = agent.sample_act if args.stochastic_ppo else agent.greedy_act
        rows = evaluate_agent("PPO", policy, "dynamic", ["dynamic", "static"], not args.no_heldout)
        save_rows(f"{config.RESULTS_DIR}/eval_ppo.csv", rows)


if __name__ == "__main__":
    main()
