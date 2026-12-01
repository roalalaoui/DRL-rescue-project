# Autonomous Rescue with Deep RL — CSAI TP4 (Master 2 SDIA)

Double/Dueling **DQN** (trained on the *static* maze, then tested on the *dynamic* maze **without retraining**)
versus **PPO** (Actor-Critic, trained directly on the *dynamic* maze), in PyTorch.

> **Status:** the code is complete, but the final training runs, the evaluation and the comparison have
> **not been executed yet**. This README contains **no result numbers on purpose**. Run the stages below and the
> tables/plots are generated from your real runs. See section 8, "What was actually run".

## 1. Project structure
```
rescue_drl/
├── config.py               all seeds, hyper-parameters, reward overrides (one place)
├── environments/
│   ├── rescue_envs.py      PROVIDED environment code, copied verbatim from the notebook (never edited)
│   ├── factory.py          builds Static / Dynamic envs like the notebook + SHA-256 "unchanged" check
│   └── wrappers.py         read-only metrics wrapper (wall bumps, mover hits, fire contact)
├── agents/dqn.py           Double DQN (+dueling, n-step buffer)
├── agents/ppo.py           PPO actor-critic (GAE, clipping)
├── train_dqn.py            stage 1
├── evaluate.py             stages 2 and 4 (identical protocol for every agent)
├── train_ppo.py            stage 3
├── compare.py              stage 5: tables + plots
├── visualize.py            environment maps, trajectories, GIFs
├── evaluation.py, utils.py shared helpers
└── models/ results/ figures/ logs/   (filled when you run the stages)
```

## 2. The provided environments (what the notebook defines)
* One class `RescueArenaEnv` (continuous actions); `DiscreteRescueArenaEnv` adds **Discrete(9)** actions
  (thrust ∈ {-1,0,1} × steering ∈ {-1,0,1}). Both algorithms use the discrete one.
* **Static** = `level=0, n_movers=0` (fixed fires). **Dynamic** = `level=1, n_movers=4` (fires ignite at scheduled
  times and grow, 4 moving obstacles). Same 20×20 maze (`layout_seed=21`), 1 victim, 5 fires, 16 rays,
  `max_steps=1000` (dt = 0.1 s).
* Observation: 45 floats in [-1,1] = 16 wall rays, 16 hazard rays, victim beacon (active, cos, sin, dist, time-left),
  exit beacon (cos, sin, dist), self state (speed, turn rate, health, time left, fraction rescued).
* API: `reset(seed, options={"layout_seed": k})`, `step(a) -> obs, reward, terminated, truncated, info`;
  `info` has `rescued, health, success, died, mover_contacts`.
* Success = victim rescued **and** exit reached. Layout seeds 10000–10099 are reserved by the env for testing.
* Geometry of this maze (measured): start→victim = 3 cells, start→exit = 25, victim→exit = 22.

**The environment is not modified.** `environments/rescue_envs.py` is the notebook cell verbatim; every script
verifies its SHA-256 and prints `provided environment file unchanged: OK`. Collisions are measured by a
*read-only* wrapper (it records the env's own `_resolve` bump flag, `mover_contacts`, and the same fire-overlap
test the env uses). It never changes actions, observations or rewards.

## 3. Install
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# CPU-only PyTorch is enough:  pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 4. Run each stage
```bash
python visualize.py --envs               # 0  static vs dynamic maps             -> figures/environments_overview.png
python train_dqn.py                      # 1  DQN in STATIC                      -> models/dqn_static_best.pt, logs/dqn_*.csv
python evaluate.py --agent dqn           # 2  DQN in static AND dynamic, NO retraining -> results/eval_dqn.csv
python train_ppo.py                      # 3  PPO in DYNAMIC                     -> models/ppo_dynamic_best.pt, logs/ppo_*.csv
python evaluate.py --agent ppo           # 4  PPO in dynamic (+ static as extra) -> results/eval_ppo.csv
python compare.py                        # 5  tables + plots                     -> results/*.md|csv, figures/*.png
python visualize.py --trajectories       # 6  paths of the agents                -> figures/trajectories.png
python visualize.py --gif ppo_dynamic    # optional animation (dqn_static | dqn_dynamic | ppo_dynamic)
# or everything:  ./run_all.sh
```
Quick test: `python train_dqn.py --steps 20000` and `python train_ppo.py --steps 20000`.
Speeds measured in a pilot on one CPU core: about 2,000 env steps/s for DQN and about 1,500 for PPO, so
500k steps should take on the order of 5–12 minutes per agent.

## 5. Fair-evaluation protocol (enforced in code)
* Same function (`evaluation.run_episodes`) for every agent; **original reward**, policy frozen, greedy actions
  (PPO: argmax; `--stochastic-ppo` to sample).
* Primary test: the TP maze, **100 episodes, seeds 1000–1099** (the seed only sets the robot's initial heading;
  layout and fire/mover schedule are fixed by `layout_seed=21`). Validation seeds 5000–5007 (checkpoint selection)
  and training seeds ≥100000 never overlap with test seeds.
* Same training budget (500k env steps) and same action repeat for both agents.
* DQN→dynamic: `evaluate.py` hashes the weights before and after and **asserts they are identical** (no retraining).
* Extra: 30 **unseen mazes** (layout seeds 10000–10029) to measure generalisation. Both agents are trained on a
  single maze, so low scores there are plausible and should be reported as they are.
* Metrics: cumulative reward, rescue success rate (Wilson 95% CI), collisions (wall bumps + moving-obstacle hits +
  steps in fire; per episode and per 100 steps), average steps per episode (raw env steps).

## 6. Modifications (all documented)
**Reward: none.** `config.REWARD_OVERRIDES = {}`; both agents train on the original reward and evaluation always
uses it.

**Agent-side / hyper-parameter choices** (environment untouched):

| Change | Value | Why |
|---|---|---|
| Action repeat | 4 env steps (0.4 s) per decision, both algorithms, training and evaluation | A first DQN attempt (1-step returns, no repeat) did **not** learn in a pilot: validation success stayed 0%, returns ≈ −3 (idling). The distance shaping points through walls, so wall-hugging after the rescue is punished and idling looks best. Action repeat shortens the effective horizon (1000 → 250 decisions) and makes exploration more coherent |
| n-step returns | n = 3 (DQN) | faster propagation of the exit reward over a ~200-step trip |
| Dueling head | on | "advanced variant" allowed by the TP |
| γ | 0.995 per env step (≈0.98 per decision) | victim→exit trip ≈ 200 steps |
| DQN lr | 3e-4 (was 5e-4) | stability |
| PPO | 8 envs × 128 decisions, 10 epochs, clip 0.2, GAE λ 0.95, entropy 0.01, lr 3e-4 annealed, reward scaling by running std, time-limit bootstrap | standard PPO setup |
| Model selection | best checkpoint on 8 validation episodes (same rule for both) | checkpoints are noisy |

All values live in `config.py`; change them there and re-run.

## 7. Known limitations
* Agents are trained on **one** maze, so they can memorise it; use the held-out table to judge generalisation.
* With a fixed layout only the initial heading varies between episodes, and the dynamic world is deterministic
  (same fire/mover schedule each episode), so the 100 test episodes are less diverse than they look.
* A single training seed per agent; for a stronger claim repeat with `--seed 1`, `--seed 2`, … and report mean ± std.
* "Collision" mixes three event types of different duration (fire is counted per step in contact); the breakdown
  table/plot separates them.

## 8. What was actually run (honest log)
* Environment code extracted and smoke-tested; `visualize.py --envs` produced `figures/environments_overview.png`.
* Pilot A: DQN with 1-step returns and no action repeat, stopped at about 330k steps: no learning (see section 6).
* Pilot B: DQN with action repeat + 3-step + dueling, 200k steps: validation success reached 100% on the 8
  validation seeds in the static environment. This is validation only, not the final test, and those weights were
  discarded.
* PPO: only a 16k-step smoke test (the code runs).
* **Not executed:** the final DQN and PPO trainings, `evaluate.py`, `compare.py`, trajectories and GIFs. Those
  scripts have not been run end to end, so expect to fix small errors on the first run.
