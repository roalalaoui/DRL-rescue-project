"""
STAGE 3 - Train a PPO (Actor-Critic) agent DIRECTLY in the DYNAMIC environment.

    python train_ppo.py
    python train_ppo.py --steps 100000
Outputs:
    models/ppo_dynamic_best.pt, models/ppo_dynamic_final.pt
    logs/ppo_train_episodes.csv, logs/ppo_validation.csv
"""
import argparse
import time

import numpy as np

import config
from agents.ppo import PPOAgent, RunningMeanStd
from environments.factory import check_env_unchanged, make_env
from evaluation import run_episodes, summarize
from utils import CSVLogger, fmt_time, set_seed, step_repeat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=config.PPO_HP["total_steps"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--tag", default="", help="write outputs to models/sweep, logs/sweep")
    args = p.parse_args()
    hp = dict(config.PPO_HP, total_steps=args.steps)
    for kv in args.set:
        k, v = kv.split("=")
        assert k in hp, f"unknown hyper-parameter {k}"
        hp[k] = type(hp[k])(v)
    mdir, ldir = ((f"{config.MODELS_DIR}/sweep", f"{config.LOGS_DIR}/sweep") if args.tag
                  else (config.MODELS_DIR, config.LOGS_DIR))
    mname = f"ppo_dynamic_{args.tag}" if args.tag else "ppo_dynamic"
    lname = f"ppo_{args.tag}" if args.tag else "ppo"
    check_env_unchanged()
    set_seed(args.seed)

    envs = [make_env("dynamic", config.REWARD_OVERRIDES) for _ in range(hp["n_envs"])]
    obs_dim, n_actions = envs[0].obs_dim, envs[0].n_actions
    agent = PPOAgent(obs_dim, n_actions, hp)
    ep_log = CSVLogger(f"{config.LOGS_DIR}/ppo_train_episodes.csv")
    val_log = CSVLogger(f"{config.LOGS_DIR}/ppo_validation.csv")

    N, T = hp["n_envs"], hp["rollout_len"]
    ep_counter = 0
    obs = np.zeros((N, obs_dim), np.float32)
    for i, e in enumerate(envs):                       # each env starts with its own seed
        obs[i], _ = e.reset(seed=config.TRAIN_SEED_BASE + ep_counter, layout_seed=config.LAYOUT_SEED)
        ep_counter += 1

    K = config.ACTION_REPEAT                           # same action repeat as DQN
    gamma_d = hp["gamma"] ** K                         # discount per DECISION (K env steps)
    ret_rms, run_ret = RunningMeanStd(), np.zeros(N)   # for reward scaling
    best_score, t0, steps_done, update = (-1, -1e9), time.time(), 0, 0
    print(f"Training PPO for {hp['total_steps']:,} env steps (action repeat {K}) in the DYNAMIC environment")

    while steps_done < hp["total_steps"]:
        update += 1
        b_obs = np.zeros((T, N, obs_dim), np.float32)
        b_act = np.zeros((T, N), np.int64)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)          # 1 when the episode ended (term OR trunc)

        for t in range(T):
            actions, logp, values = agent.act_batch(obs)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, actions, logp, values
            raw_rewards = np.zeros(N)
            trunc_boot = np.zeros(N)
            for i, e in enumerate(envs):
                o2, r, term, trunc, info, used = step_repeat(e, actions[i], K)
                steps_done += used
                raw_rewards[i] = r
                if term or trunc:
                    if trunc and not term:             # time-limit: bootstrap with V(final obs)
                        trunc_boot[i] = agent.value(o2[None])[0]
                    ep_log.log(dict(step=steps_done, episode=ep_counter, **info["episode"]))
                    b_done[t, i] = 1.0
                    o2, _ = e.reset(seed=config.TRAIN_SEED_BASE + ep_counter, layout_seed=config.LAYOUT_SEED)
                    ep_counter += 1
                obs[i] = o2
            # reward scaling by the running std of the discounted return
            run_ret = run_ret * gamma_d + raw_rewards
            ret_rms.update(run_ret)
            scaled = np.clip(raw_rewards / np.sqrt(ret_rms.var + 1e-8), -10, 10)
            b_rew[t] = scaled + gamma_d * trunc_boot   # trunc_boot already in value (scaled) units
            run_ret[b_done[t] == 1.0] = 0.0

        # --- GAE advantages (walk backwards through the rollout) ---
        last_val = agent.value(obs)
        adv = np.zeros((T, N), np.float32)
        gae = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            next_val = last_val if t == T - 1 else b_val[t + 1]
            nonterminal = 1.0 - b_done[t]
            delta = b_rew[t] + gamma_d * next_val * nonterminal - b_val[t]
            gae = delta + gamma_d * hp["gae_lambda"] * nonterminal * gae
            adv[t] = gae
        returns = adv + b_val

        lr = hp["lr"] * max(0.05, 1.0 - steps_done / hp["total_steps"])   # linear learning-rate decay
        stats = agent.update(b_obs.reshape(-1, obs_dim), b_act.reshape(-1), b_logp.reshape(-1),
                             adv.reshape(-1), returns.reshape(-1), lr)

        if update % hp["eval_every_updates"] == 0 or steps_done >= hp["total_steps"]:
            s = summarize(run_episodes(agent.greedy_act, "dynamic", config.VAL_SEEDS))
            val_log.log(dict(step=steps_done, **s, entropy=stats["ent"]))
            score = (s["success"], s["ret"])
            tag = ""
            if score > best_score:
                best_score = score
                agent.save(f"{config.MODELS_DIR}/ppo_dynamic_best.pt", extra=dict(step=steps_done, val=s))
                tag = "  <- new best"
            print(f"[{steps_done:>8,}/{hp['total_steps']:,}] episodes={ep_counter} entropy={stats['ent']:.2f} "
                  f"val_success={s['success']:.2f} val_return={s['ret']:7.2f} "
                  f"val_collisions={s['collisions']:.0f} elapsed={fmt_time(time.time() - t0)}{tag}", flush=True)

    agent.save(f"{config.MODELS_DIR}/ppo_dynamic_final.pt", extra=dict(step=steps_done))
    ep_log.close(); val_log.close()
    print("Done. Best validation (success, return):", best_score)


if __name__ == "__main__":
    main()
