# Autonomous Rescue with Deep RL — CSAI TP4 (Master 2 SDIA)

Double/Dueling **DQN** (trained on the *static* maze, then tested on the *dynamic* maze **without retraining**)
versus **PPO** (Actor-Critic, trained directly on the *dynamic* maze), implemented in PyTorch.
All numbers below come from runs executed on the author's machine and can be regenerated with the commands in section 4.

## 1. Project structure
```
rescue_drl/
├── config.py               seeds, hyper-parameters, reward overrides (one place)
├── environments/
│   ├── rescue_envs.py      PROVIDED environment code, verbatim from the notebook (never edited)
│   ├── factory.py          builds Static / Dynamic envs + SHA-256 "unchanged" check
│   └── wrappers.py         read-only metrics wrapper (wall bumps, mover hits, fire contact)
├── agents/dqn.py           Double DQN (+dueling, n-step buffer)
├── agents/ppo.py           PPO actor-critic (GAE, clipping)
├── train_dqn.py            stage 1        train_ppo.py   stage 3
├── evaluate.py             stages 2 and 4 (identical protocol for every agent)
├── compare.py              tables + plots        aggregate.py   mean ± std across training seeds
├── visualize.py            environment maps, trajectories, GIFs
├── evaluation.py, utils.py shared helpers
├── models/  logs/  results/  figures/   outputs of the runs
├── runs/seed*/             per-seed copies of models, logs and results
└── baseline_ppo/           the PPO run with the ORIGINAL hyper-parameters (kept as evidence)
```

## 2. The provided environments
* `DiscreteRescueArenaEnv` with **Discrete(9)** actions (thrust × steering). **Static** = `level=0, n_movers=0`;
  **Dynamic** = `level=1, n_movers=4` (fires ignite on a schedule and grow, 4 moving obstacles).
  Same 20×20 maze (`layout_seed=21`), 1 victim, 5 fires, 16 rays, `max_steps=1000` (dt = 0.1 s).
* Observation: 45 floats (16 wall rays, 16 hazard rays, victim beacon, exit beacon, self state).
* Success = victim rescued **and** exit reached. Layout seeds 10000–10099 are reserved by the environment for testing.
* This maze: start→victim = 3 cells, start→exit = 25, victim→exit = 22.
* **The environment is not modified.** `environments/rescue_envs.py` is the notebook cell verbatim; every script
  verifies its SHA-256 (`1b1ca270…`) and prints `provided environment file unchanged: OK`.
  Collisions are measured by a read-only wrapper (the env's own bump flag, `mover_contacts`, and the same
  fire-overlap test the env uses); it never changes actions, observations or rewards.

## 3. Install (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Dependencies: numpy, pandas, matplotlib, torch (CPU is enough), gymnasium (optional), imageio (GIFs only),
tabulate (markdown tables). Tested with Python <<your Python version>> and torch <<your torch version>>.

## 4. How to run, stage by stage (from the `rescue_drl` folder)
```powershell
python visualize.py --envs               # 0  environment maps          -> figures/environments_overview.png
python train_dqn.py                      # 1  DQN in STATIC             -> models/dqn_static_*.pt, logs/dqn_*.csv
python evaluate.py --agent dqn           # 2  DQN in static AND dynamic, NO retraining -> results/eval_dqn.csv
python train_ppo.py                      # 3  PPO in DYNAMIC            -> models/ppo_dynamic_*.pt, logs/ppo_*.csv
python evaluate.py --agent ppo           # 4  PPO evaluation            -> results/eval_ppo.csv
python compare.py                        # 5  tables + plots            -> results/summary_*.md, figures/*.png
python visualize.py --trajectories       # 6  agent paths               -> figures/trajectories.png
python aggregate.py                      # 7  (optional) mean ± std over runs/seed*  -> results/summary_multiseed.md
```
Other seeds: `python train_ppo.py --seed 1` (copy results into `runs\seed1\...` before the next run, because every
run overwrites `models/`, `logs/` and `results/`).

## 5. Evaluation protocol (enforced in code)
* One function (`evaluation.run_episodes`) for every agent; **original reward**; frozen policy; greedy actions
  (PPO: argmax).
* Primary test: the TP maze, **100 episodes, seeds 1000–1099** (the seed only sets the initial heading;
  the layout and the fire/mover schedule are fixed). Validation seeds 5000–5007 (checkpoint selection) and
  training seeds ≥ 100000 never overlap with test seeds.
* Same training budget (500k environment steps) and same action repeat for both agents.
* DQN→dynamic: `evaluate.py` hashes the weights before and after and asserts they are identical (**no retraining**);
  the printed hashes were <<paste the two identical hashes>>.
* Extra: 30 unseen mazes (layout seeds 10000–10029) for generalisation. <<State whether PPO was evaluated on them.>>
* Metrics: cumulative reward, rescue success rate (Wilson 95% CI), collisions (wall bumps + moving-obstacle hits +
  steps in fire), average steps per episode, steps on successful episodes only.

## 6. Modifications (documented)
**Reward: none.** `REWARD_OVERRIDES = {}`; both agents train on the original reward and evaluation always uses it.

| Change | Value | Why |
|---|---|---|
| Action repeat (both agents, train and eval) | 4 env steps per decision | A first DQN attempt (1-step returns, no repeat) did not learn in a pilot: validation success stayed 0% and the agent idled. Action repeat shortens the effective horizon (1000 → 250 decisions) |
| n-step returns, dueling head (DQN) | n = 3, dueling on | faster reward propagation over the ~200-step trip; "advanced variant" allowed by the TP |
| γ | 0.995 per env step | victim→exit trip ≈ 200 steps |
| DQN lr | 3e-4 | stability |
| **PPO entropy bonus** | 0.01 → **0.03** | the original PPO collapsed (0% success; entropy fell to ≈1.0 and the agent idled after the rescue) |
| **PPO rollout length** | 128 → **64** decisions per env | more frequent, smaller updates for the same sample budget |
| PPO validation interval | 6 → 12 updates | keeps validation about every 25k env steps |
| Model selection | best checkpoint on 8 validation episodes, same rule for both | checkpoints are noisy |

**PPO tuning, in the order tried.** Validation only (8 episodes); test seeds were never used for selection.

| PPO configuration | Best validation success | Source |
|---|---|---|
| original (`ent_coef=0.01`, rollout 128) | 0.00 (0 of 21 checkpoints > 0) | author's machine, `baseline_ppo/` |
| `ent_coef=0.03`, rollout 64 (final) | 0.25 (first run), 0.75 (second run) | author's machine |
| exploratory sweep: `ent_coef=0.03` / + γ 0.998, λ 0.99 / `ent_coef=0.03`, rollout 64 | 0.50 / 0.00 / 0.88 | one seed each, run in a separate Linux environment, **logs not included** |

## 7. Results
Main table (TP maze, 100 episodes per row, `results/summary_primary.md`):

<<PASTE results/summary_primary.md HERE>>

Mean ± std across training seeds (`results/summary_multiseed.md`; DQN is a single run):

<<PASTE results/summary_multiseed.md HERE, or delete this block if you did not run aggregate.py>>

Figures (`figures/`): `comparison_metrics.png` (the four required metrics), `return_boxplot.png`,
`collision_breakdown.png`, `training_curves.png`, `trajectories.png`, `environments_overview.png`,
`comparison_heldout.png`.

Numbers measured before the final PPO evaluation:
* DQN→static: 100.0% success on 100 episodes. DQN→dynamic, no retraining: 57.0% [47–66%], 37% deaths.
* Original PPO in the dynamic environment: 0.0% [0–4%], reward −1.71 ± 0.60, ≈997 steps per episode.
* Final PPO training: best validation (success, return) = (0.25, −0.36) for the first run and (0.75, 4.32) for the
  second. Validation uses only 8 episodes, so these are optimistic selection scores, **not** test results.

## 8. Analysis
**Effect of the dynamic environment on DQN.** Without retraining, DQN's success drops from 100% to 57%, and deaths
rise from 0% to 37%. In the five plotted episodes (`trajectories.png`), the failures concentrate in one corridor
where a moving obstacle patrols and the robot oscillates in front of it. The policy was never exposed to moving
hazards, so it has no learned response to them.

**PPO.** With the original settings PPO rescued the victim in every episode and then idled (0% success). Raising the
entropy bonus and using more frequent updates made it learn to reach the exit, but slowly: in the first tuned run,
training success was 0.00 for the first 300k steps and still rising at the end of the budget. <<Add the final test
success, reward, collisions and steps from the main table and compare them with DQN→dynamic.>>

**Why PPO was harder to train here (hypotheses, not isolated by ablation).** (1) PPO is on-policy and discards
experience after each update, whereas DQN replays rare successes; (2) the exit is far, the reward is sparse, and
the straight-line distance bonus points through walls; (3) exploration collapsed early with the original entropy
bonus; (4) the dynamic environment ends exploration with deaths.

**Which approach is better.** <<Write one or two sentences from your table: compare success, reward, collisions and
steps of PPO→dynamic against DQN→dynamic, and note that DQN was trained in the static environment.>>

## 9. Limitations
* Few training seeds: DQN has one run, PPO <<number>>. The same PPO configuration gave validation scores of 0.25 and
  0.75, so single-run differences should not be over-interpreted.
* Both agents are trained on one maze and memorise it; on unseen mazes DQN reaches only <<heldout success>>.
* The fixed layout and deterministic fire/mover schedule mean the 100 test episodes differ only in the initial heading.
* Validation uses 8 episodes, so checkpoint selection is noisy.
* PPO was tuned after a failed first attempt (DQN also needed fixes). The exploratory sweep ran in a separate
  environment and its logs are not part of this submission.
* "Collision" combines three event types of different duration; the breakdown separates them.

## 10. Run log (honest)
* Executed on the author's machine: DQN training and evaluation, original-PPO training and evaluation, tuned-PPO
  training (<<number>> runs), `compare.py`, `visualize.py`<<, `aggregate.py`>>.
* Not executed: <<list anything you skipped, e.g. unseen-maze evaluation of PPO, 1M-step PPO run>>.