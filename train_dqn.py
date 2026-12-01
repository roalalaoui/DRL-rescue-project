"""
STAGE 1 - Train a Double DQN agent in the STATIC environment.

    python train_dqn.py                      # default budget from config.py
    python train_dqn.py --steps 100000       # shorter run
Outputs:
    models/dqn_static_best.pt   best checkpoint (chosen on validation episodes)
    models/dqn_static_final.pt  weights at the end of training
    logs/dqn_train_episodes.csv per-episode training log
    logs/dqn_validation.csv     periodic greedy validation
"""
import argparse
import time
from collections import deque

import numpy as np

import config
from agents.dqn import DQNAgent, ReplayBuffer
from environments.factory import check_env_unchanged, make_env
from evaluation import run_episodes, summarize
from utils import CSVLogger, fmt_time, set_seed, step_repeat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=config.DQN_HP["total_steps"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dueling", action="store_true", help="use the dueling-DQN head")
    args = p.parse_args()

    hp = dict(config.DQN_HP, total_steps=args.steps)
    if args.dueling:
        hp["dueling"] = True
    check_env_unchanged()
    set_seed(args.seed)

    env = make_env("static", config.REWARD_OVERRIDES)       # training env (reward overrides, if any)
    agent = DQNAgent(env.obs_dim, env.n_actions, hp)
    buffer = ReplayBuffer(hp["buffer_size"], env.obs_dim)
    ep_log = CSVLogger(f"{config.LOGS_DIR}/dqn_train_episodes.csv")
    val_log = CSVLogger(f"{config.LOGS_DIR}/dqn_validation.csv")

    K = config.ACTION_REPEAT
    gamma_d = hp["gamma"] ** K                        # discount per DECISION (K env steps)
    n = hp["n_step"]
    pending = deque()                                 # last (obs, action, reward) decisions awaiting n-step return

    def flush(next_obs, terminated, final):
        """Turn the oldest pending decision(s) into n-step transitions and store them."""
        while pending and (len(pending) >= n or final):
            m = min(len(pending), n)                  # number of decisions in this return
            G = sum((gamma_d ** i) * pending[i][2] for i in range(m))
            o0, a0, _ = pending[0]
            buffer.add(o0, a0, G, next_obs, gamma_d ** m, float(terminated))
            pending.popleft()

    ep_counter = 0
    obs, _ = env.reset(seed=config.TRAIN_SEED_BASE + ep_counter, layout_seed=config.LAYOUT_SEED)
    best_score, t0, last_loss = (-1, -1e9), time.time(), float("nan")
    step, n_updates, next_eval, last_target = 0, 0, hp["eval_every"], 0
    print(f"Training Double DQN for {hp['total_steps']:,} env steps (action repeat {K}, {n}-step returns, "
          f"dueling={hp['dueling']}) in the STATIC environment (obs_dim={env.obs_dim}, actions={env.n_actions})")

    while step < hp["total_steps"]:
        # 1) epsilon-greedy action (epsilon decays linearly with env steps)
        frac = min(1.0, step / (hp["eps_decay_frac"] * hp["total_steps"]))
        eps = hp["eps_start"] + frac * (hp["eps_end"] - hp["eps_start"])
        action = agent.act(obs, eps)

        # 2) apply the action for K env steps, store the n-step transition.
        #    `terminated` = real end (no bootstrap). A time-limit cut (truncated) is NOT terminal.
        nobs, reward, terminated, truncated, info, used = step_repeat(env, action, K)
        step += used
        pending.append((obs, action, reward))
        done = terminated or truncated
        flush(nobs, terminated, final=done)
        obs = nobs

        # 3) learn
        if step >= hp["learning_starts"]:
            last_loss = agent.update(buffer.sample(hp["batch_size"]))
            n_updates += 1
        if step // hp["target_update"] > last_target:
            last_target = step // hp["target_update"]
            agent.sync_target()

        # 4) end of episode: log and reset
        if done:
            ep_counter += 1
            ep_log.log(dict(step=step, episode=ep_counter, epsilon=round(eps, 4), loss=last_loss,
                            **info["episode"]))
            obs, _ = env.reset(seed=config.TRAIN_SEED_BASE + ep_counter, layout_seed=config.LAYOUT_SEED)

        # 5) periodic greedy validation on separate seeds -> keep the best checkpoint
        if step >= next_eval or step >= hp["total_steps"]:
            next_eval += hp["eval_every"]
            agent.online.eval()
            s = summarize(run_episodes(agent.greedy_act, "static", config.VAL_SEEDS))
            agent.online.train()
            val_log.log(dict(step=step, **s))
            score = (s["success"], s["ret"])
            tag = ""
            if score > best_score:
                best_score = score
                agent.save(f"{config.MODELS_DIR}/dqn_static_best.pt", extra=dict(step=step, val=s))
                tag = "  <- new best"
            print(f"[{step:>8,}/{hp['total_steps']:,}] eps={eps:.2f} episodes={ep_counter} "
                  f"val_success={s['success']:.2f} val_return={s['ret']:7.2f} "
                  f"val_collisions={s['collisions']:.0f} elapsed={fmt_time(time.time() - t0)}{tag}", flush=True)

    agent.save(f"{config.MODELS_DIR}/dqn_static_final.pt", extra=dict(step=hp["total_steps"]))
    ep_log.close(); val_log.close()
    print("Done. Best validation (success, return):", best_score)


if __name__ == "__main__":
    main()
