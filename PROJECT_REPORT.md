# Autonomous Rescue with Deep Reinforcement Learning

## Academic Project Report

**Project type:** comparative deep reinforcement-learning study  
**Implementation:** Python, PyTorch, Gymnasium-style environments  
**Repository snapshot examined:** 1 December 2026  
**Primary analysis script:** [`aggregate.py`](./aggregate.py)

## Abstract

This project investigates autonomous rescue navigation with deep reinforcement learning. An agent must navigate a 20 × 20 maze, locate and rescue a victim, and reach an exit while avoiding walls, fire, and—when operating in the dynamic setting—moving obstacles and spreading hazards. The study compares Double/Dueling Deep Q-Network (DQN) trained in a static environment with Proximal Policy Optimization (PPO), an actor–critic method trained in a dynamic environment. Both agents receive the same 45-dimensional sensor representation, use the same nine discrete motor commands, receive the original environment reward during evaluation, and are evaluated with a common episode runner.

The project’s main experimental result is that DQN solves the fixed training maze reliably (100% success over 100 episodes) and retains partial competence when transferred to the dynamic version of that maze (57% success). PPO, as represented by the recorded primary evaluation, achieves 6% success in the dynamic maze. Generalisation to 30 unseen layouts is weak for all methods: success is 6.7% for DQN in static conditions, 10.0% for DQN in dynamic conditions, and 3.3% for PPO in dynamic conditions. The results therefore demonstrate strong memorisation or specialization to the training maze, but limited evidence of general-purpose rescue navigation.

The supplied [`aggregate.py`](./aggregate.py) script is the final statistical aggregation stage. It discovers evaluation CSV files under `runs/seed*/results/`, filters to the primary protocol, computes one mean per agent/environment and training seed, writes [`per_seed_results.csv`](./results/per_seed_results.csv), and reports means and standard deviations in [`summary_multiseed.csv`](./results/summary_multiseed.csv). Because only one DQN training seed is currently available, its standard deviation is undefined (`NaN`) and should not be interpreted as evidence of seed stability.

## 1. Introduction

Autonomous rescue is a sequential decision problem under partial observability. A successful controller must balance exploration, collision avoidance, hazard management, victim acquisition, and goal completion. The project is designed as a controlled comparison of two standard value-based and policy-gradient approaches:

1. **DQN:** learns action values and is trained on the static maze before transfer to the dynamic maze without retraining.
2. **PPO:** learns a stochastic actor and state-value critic and is trained directly in the dynamic maze.

The experimental design intentionally separates training and evaluation environments. This makes it possible to study both in-distribution performance and robustness to environmental dynamics. The repository also includes visualisation, logging, checkpointing, evaluation, comparison, and multi-seed aggregation utilities.

## 2. Research questions

The implementation addresses the following questions:

- Can DQN learn a reliable rescue policy in a static maze?
- How much does DQN performance degrade when moving obstacles and dynamic hazards are introduced without retraining?
- Can PPO trained directly in the dynamic maze solve the same task?
- Do policies trained on one fixed layout generalise to unseen layouts?
- How variable are the results across training seeds?
- What types of collisions and failures dominate the task?

## 3. System overview

The project is organized into five functional layers:

| Layer | Main files | Responsibility |
|---|---|---|
| Configuration | [`config.py`](./config.py) | Paths, environment parameters, seeds, reward policy, and hyperparameters |
| Environment | [`environments/rescue_envs.py`](./environments/rescue_envs.py), [`environments/factory.py`](./environments/factory.py) | Provided rescue simulator, static/dynamic construction, and integrity checking |
| Metrics | [`environments/wrappers.py`](./environments/wrappers.py) | Read-only collision and episode statistics |
| Learning | [`agents/dqn.py`](./agents/dqn.py), [`agents/ppo.py`](./agents/ppo.py), [`train_dqn.py`](./train_dqn.py), [`train_ppo.py`](./train_ppo.py) | Agent implementations and training loops |
| Analysis | [`evaluation.py`](./evaluation.py), [`evaluate.py`](./evaluate.py), [`compare.py`](./compare.py), [`aggregate.py`](./aggregate.py) | Common evaluation, tables, plots, and multi-seed summaries |

The environment file is treated as supplied experimental infrastructure. [`factory.py`](./environments/factory.py) checks its SHA-256 digest against the value recorded in [`config.py`](./config.py), preserving the claim that the environment itself was not modified.

## 4. Environment and task formulation

### 4.1 Markov decision process

The task can be represented as a partially observable Markov decision process. At time (t), the agent receives observation (o_t), selects action (a_t), receives reward (r_t), and transitions to a new state. The policy seeks to maximize discounted return:

\[
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}.
\]

The simulator advances at 0.1 seconds per raw environment step and truncates an episode after 1,000 raw steps, corresponding to 100 seconds.

### 4.2 Environment variants

Both variants use the same 20 × 20 maze layout with layout seed 21, one victim, five fires, 16 sensor rays, 42 loops, and a maximum of 1,000 raw steps.

| Variant | Level | Moving obstacles | Fire behaviour | Training use |
|---|---:|---:|---|---|
| Static | 0 | 0 | Fixed fires | DQN training |
| Dynamic | 1 | 4 | Scheduled ignition and spreading | PPO training; DQN transfer evaluation |

The geometry recorded by the project is approximately three cells from start to victim, 25 cells from start to exit, and 22 cells from victim to exit. The same maze is used for the primary protocol; only the initial heading varies between primary episodes.

### 4.3 Action space

The underlying simulator supports continuous thrust and steering in ([-1,1]^2). The experiment uses [`DiscreteRescueArenaEnv`](./environments/rescue_envs.py), which maps the Cartesian product of thrust and steering values \\({-1,0,1\\}^2\\) to nine discrete actions. Both DQN and PPO therefore solve the same discrete-control problem.

An action is repeated for four raw environment steps. Consequently, one policy decision represents 0.4 seconds and the 1,000-step horizon is reduced to at most 250 decisions. Rewards are summed across the repeated steps, while episode steps and collision counts remain measured in raw simulator steps.

### 4.4 Observation space

The observation is a 45-dimensional floating-point vector clipped to ([-1,1]):

| Component | Size | Description |
|---|---:|---|
| Wall rays | 16 | Normalized distance to walls |
| Hazard rays | 16 | Normalized distance to fire, traps, or movers; walls occlude hazards |
| Victim beacon | 5 | Active flag, bearing cosine, bearing sine, normalized distance, time remaining |
| Exit beacon | 3 | Bearing cosine, bearing sine, normalized distance |
| Robot state | 5 | Speed, turn rate, health, remaining episode time, rescued fraction |
| **Total** | **45** | Continuous observation vector |

### 4.5 Reward function

Evaluation uses the original environment reward. The constants in [`rescue_envs.py`](./environments/rescue_envs.py) are:

| Event | Reward |
|---|---:|
| Per-step cost | −0.003 |
| Wall bump | −0.02 |
| Victim rescue | +1.0 |
| Exit after rescuing all victims | +5.0 |
| Exit after rescuing some victims | +1.0 |
| Victim lost | −0.5 |
| Health damage | −2.0 per unit health lost |
| Death | −1.0 |
| Distance shaping | +0.2 per unit distance gained toward current objective |

[`config.py`](./config.py) sets `REWARD_OVERRIDES = {}`, so no reward modification is active in the recorded experiment. Success is defined as rescuing the victim and reaching the exit.

## 5. Learning algorithms

### 5.1 Double/Dueling DQN

The DQN implementation in [`agents/dqn.py`](./agents/dqn.py) uses a multilayer perceptron with two hidden layers of 256 units. It includes:

- experience replay with capacity 300,000;
- epsilon-greedy exploration;
- Double-DQN target calculation, where the online network selects the next action and the target network evaluates it;
- a target network updated every 2,000 raw environment steps;
- a dueling head separating state value and action advantage;
- three-step returns;
- gradient clipping at magnitude 10.

The DQN is trained only in the static environment. During dynamic evaluation, [`evaluate.py`](./evaluate.py) hashes the online network before and after evaluation and asserts that the weights are unchanged, enforcing the no-retraining transfer condition.

### 5.2 PPO actor–critic

The PPO implementation in [`agents/ppo.py`](./agents/ppo.py) uses separate actor and critic heads over a two-layer MLP with 128 units per layer. The actor outputs logits for the nine discrete actions; the critic estimates (V(s)). PPO uses:

- clipped policy-ratio objective with clip parameter 0.2;
- generalized advantage estimation with \\(\lambda=0.95\\);
- ten optimization epochs per rollout;
- minibatches of 256;
- entropy regularization;
- value loss coefficient 0.5;
- maximum gradient norm 0.5;
- reward scaling using a running variance estimate;
- linearly annealed learning rate.

Eight dynamic environment instances collect rollouts. The configured rollout length is 64 decisions per environment, giving 512 decisions per update and 2,048 raw environment steps after action repetition.

### 5.3 Shared training budget

Both algorithms are configured for 500,000 raw environment steps. The comparison also uses the same action repeat, original evaluation reward, frozen policies, and greedy evaluation actions. PPO can optionally be evaluated stochastically, but the recorded comparison uses its greedy action.

## 6. Experimental protocol

### 6.1 Seeds and data separation

| Purpose | Seeds/layouts |
|---|---|
| Training episodes | Starting at 100,000 |
| Validation/checkpoint selection | Episode seeds 5,000–5,007; 8 episodes |
| Primary evaluation | Episode seeds 1,000–1,099; 100 episodes; layout 21 |
| Held-out evaluation | Layout seeds 10,000–10,029; 30 unseen layouts |

The evaluation function in [`evaluation.py`](./evaluation.py) is shared by all agent/environment pairs. Evaluation runs under `torch.no_grad()`, applies the same action repetition, uses the original reward, and records return, steps, success, rescue status, death, health, and collision components.

### 6.2 Collision measurement

[`MetricsWrapper`](./environments/wrappers.py) is read-only with respect to agent behaviour. It records:

- wall bumps by observing the simulator’s existing wall-resolution flag;
- moving-obstacle contacts from the environment information dictionary;
- fire-contact steps using the same geometric overlap test used by the simulator.

The aggregate collision count is the sum of wall bumps, mover hits, and fire-contact steps. Because fire contact is counted per step while wall and mover events are event counts, the combined metric is useful operationally but not dimensionally homogeneous. The collision-breakdown figure should therefore be used for interpretation.

## 7. Results

### 7.1 Primary maze results

The following values are read from [`summary_primary.csv`](./results/summary_primary.csv). Percentages include the Wilson 95% confidence interval reported by [`compare.py`](./compare.py).

| Evaluation | Episodes | Success | Return, mean ± SD | Steps, mean ± SD | Collisions/episode | Deaths |
|---|---:|---:|---:|---:|---:|---:|
| DQN → static | 100 | 100.0% [96–100%] | 8.47 ± 1.17 | 175 ± 59 | 22.0 ± 49.5 | 0.0% |
| DQN → dynamic | 100 | 57.0% [47–66%] | 2.95 ± 5.38 | 315 ± 207 | 59.0 ± 39.2 | 37.0% |
| PPO → dynamic | 100 | 6.0% [3–12%] | −1.35 ± 1.70 | 952 ± 135 | 52.7 ± 25.4 | 11.0% |
| PPO → static | 100 | 0.0% [0–4%] | −1.35 ± 0.83 | 957 ± 141 | 46.7 ± 26.1 | 11.0% |

The strongest primary result is DQN’s 100% success in the static training domain. Its dynamic transfer success falls to 57%, a 43 percentage-point decrease, while deaths rise from 0% to 37%. PPO’s 6% dynamic success and near-horizon average episode length indicate that most episodes fail to complete the rescue-and-exit objective before termination or truncation. The additional PPO-on-static row is an extra cross-environment diagnostic rather than the primary comparison.

### 7.2 Held-out layout generalisation

Values are from [`summary_heldout.csv`](./results/summary_heldout.csv).

| Evaluation | Layouts/episodes | Success | Return, mean ± SD | Steps, mean ± SD | Collisions/episode | Deaths |
|---|---:|---:|---:|---:|---:|---:|
| DQN → static | 30 | 6.7% [2–21%] | −7.59 ± 5.82 | 865 ± 289 | 283.7 ± 212.4 | 16.7% |
| DQN → dynamic | 30 | 10.0% [3–26%] | −7.17 ± 6.21 | 884 ± 245 | 270.9 ± 211.8 | 13.3% |
| PPO → dynamic | 30 | 3.3% [1–17%] | −4.62 ± 5.07 | 731 ± 392 | 156.8 ± 205.3 | 30.0% |
| PPO → static | 30 | 3.3% [1–17%] | −5.11 ± 5.24 | 736 ± 392 | 177.4 ± 222.7 | 33.3% |

All policies degrade sharply on unseen layouts. This is consistent with the documented training design: each algorithm is trained on one fixed maze, so the primary test measures adaptation to initial headings and dynamic events more than broad spatial generalisation. The held-out experiment provides direct evidence that high primary performance should not be interpreted as layout-independent navigation ability.

### 7.3 Multi-seed aggregation

[`aggregate.py`](./aggregate.py) reads every available `runs/seed*/results/eval_*.csv`, retains rows whose protocol is `primary`, and computes:

1. per-agent/environment means within each training seed;
2. mean ± sample standard deviation across available training seeds.

The current output in [`summary_multiseed.csv`](./results/summary_multiseed.csv) is:

| Evaluation | Training seeds | Success | Return | Steps | Collisions |
|---|---:|---:|---:|---:|---:|
| DQN → dynamic | 1 | 57.0% ± NaN | 2.95 ± NaN | 315 ± NaN | 59.0 ± NaN |
| DQN → static | 1 | 100.0% ± NaN | 8.47 ± NaN | 175 ± NaN | 22.0 ± NaN |
| PPO → dynamic | 3 | 5.3% ± 1.2% | −1.48 ± 0.23 | 957 ± 7 | 57.2 ± 7.7 |
| PPO → static | 3 | 0.7% ± 1.2% | −1.49 ± 0.25 | 938 ± 34 | 53.4 ± 11.6 |

The PPO figures are estimable across three seeds, but they remain based on a small sample. The DQN rows have one seed only; sample standard deviation is undefined, not zero. A stronger study should run DQN with at least three independent training seeds and regenerate the aggregate.

## 8. Interpretation

### 8.1 What the results support

- DQN can learn the fixed static maze under the configured representation and reward.
- Dynamic hazards and movers substantially reduce DQN performance without retraining.
- PPO’s recorded policy is not competitive with the trained static-domain DQN on the primary maze.
- High performance on the primary maze does not imply generalisation to new layouts.
- Collision and death statistics explain why return alone is insufficient: a policy may obtain partial shaping reward while failing the terminal rescue objective.

### 8.2 What the results do not support

The data do not establish that DQN is generally superior to PPO. Training domains differ: DQN is trained on static conditions while PPO is trained on dynamic conditions, and only one DQN seed is available. The comparison is therefore a study of the chosen training-transfer strategies, not a fully controlled algorithm-only benchmark. In addition, the fixed primary layout limits environmental diversity.

## 9. Reproducibility and execution workflow

The intended workflow is:

```text
visualize.py --envs
train_dqn.py
evaluate.py --agent dqn
train_ppo.py
evaluate.py --agent ppo
compare.py
visualize.py --trajectories
aggregate.py
```

The project records model checkpoints in [`models/`](./models), training and validation logs in [`logs/`](./logs), per-episode evaluation data in [`results/eval_dqn.csv`](./results/eval_dqn.csv) and [`results/eval_ppo.csv`](./results/eval_ppo.csv), summary tables in [`results/`](./results), and plots in [`figures/`](./figures). The dependency list is maintained in [`requirements.txt`](./requirements.txt). For independent replication, preserve the exact configuration, environment hash, random seeds, checkpoint choice, and software versions.

## 10. Limitations and threats to validity

1. **Single training maze:** primary performance may reflect memorisation of layout 21.
2. **Unequal training-domain difficulty:** DQN and PPO are not trained under identical environmental dynamics.
3. **Small multi-seed sample:** three PPO seeds and one DQN seed are insufficient for precise variance estimates.
4. **Limited primary diversity:** the primary protocol varies initial heading but keeps layout and dynamic schedule fixed.
5. **Composite collision metric:** fire-contact steps and instantaneous collision events are combined in one count.
6. **Potential analysis fragility:** `aggregate.py` emits `NaN` standard deviations for one-seed groups; a publication-quality version should report “not estimable” or use a defined population convention.
7. **Encoding presentation:** some source and generated text currently displays characters such as arrows and ± signs as mojibake in the terminal view. The intended mathematical meanings are clear, but files should be normalized to UTF-8 before formal submission.
8. **No statistical test of algorithm difference:** confidence intervals are reported, but no hypothesis test or paired comparison is included.

## 11. Recommended improvements

For a stronger academic study, the next iteration should:

- train both methods with at least three to five independent seeds;
- train and evaluate both methods in both static and dynamic conditions;
- train on multiple layouts and reserve disjoint layouts for testing;
- report confidence intervals for all continuous metrics, not only success rate;
- separate collision-event counts from time-in-hazard measures;
- add ablations for action repeat, dueling heads, n-step returns, reward scaling, and dynamic hazards;
- use paired episode seeds when comparing policies;
- record exact Python, PyTorch, Gymnasium, NumPy, and operating-system versions;
- update `aggregate.py` to handle one-seed standard deviations explicitly and validate that every expected agent/environment combination is present;
- normalize repository text encoding to UTF-8 and regenerate all published tables and figures.

## 12. Conclusion

This project implements a complete rescue-navigation reinforcement-learning pipeline, from a sensor-based simulator and reproducible configuration through DQN/PPO training, checkpoint selection, evaluation, visualization, and multi-seed aggregation. The recorded results show that the static-domain DQN learns the supplied maze very effectively, but its transfer to dynamic hazards is imperfect and its performance on unseen layouts is poor. The recorded PPO policy achieves low success in the dynamic primary test and similarly weak held-out generalisation.

The central scientific conclusion is therefore nuanced: the system demonstrates successful task learning in a fixed environment, but not robust general-purpose rescue navigation. The most important follow-up is broader training and evaluation across independent layouts and training seeds. In that setting, [`aggregate.py`](./aggregate.py) provides the foundation for reporting variability, but its one-seed `NaN` handling should be improved before the results are treated as a final statistical claim.

## Appendix A. File-by-file project inventory

- [`aggregate.py`](./aggregate.py): aggregates primary evaluation results over available training seeds.
- [`config.py`](./config.py): central experiment configuration.
- [`compare.py`](./compare.py): generates primary/held-out tables and plots.
- [`evaluate.py`](./evaluate.py): evaluates frozen DQN and PPO checkpoints.
- [`evaluation.py`](./evaluation.py): shared episode execution and summary helpers.
- [`train_dqn.py`](./train_dqn.py): static-environment DQN training.
- [`train_ppo.py`](./train_ppo.py): dynamic-environment PPO training.
- [`agents/dqn.py`](./agents/dqn.py): Double/Dueling DQN, replay buffer, and checkpoint logic.
- [`agents/ppo.py`](./agents/ppo.py): PPO actor–critic, GAE-compatible update, and checkpoint logic.
- [`environments/rescue_envs.py`](./environments/rescue_envs.py): supplied rescue simulator and discrete wrapper.
- [`environments/factory.py`](./environments/factory.py): environment construction and SHA-256 integrity check.
- [`environments/wrappers.py`](./environments/wrappers.py): read-only metrics instrumentation.
- [`utils.py`](./utils.py): seeding, action repetition, logging, hashes, moving averages, and Wilson intervals.
- [`visualize.py`](./visualize.py): environment, trajectory, and GIF visualizations.
- [`run_all.sh`](./run_all.sh): convenience orchestration script.
- [`requirements.txt`](./requirements.txt): Python dependencies.

## Appendix B. Data provenance

This report was generated from the source code and saved artifacts present in the repository snapshot. The main numerical sources are [`summary_primary.csv`](./results/summary_primary.csv), [`summary_heldout.csv`](./results/summary_heldout.csv), [`summary_multiseed.csv`](./results/summary_multiseed.csv), [`eval_dqn.csv`](./results/eval_dqn.csv), [`eval_ppo.csv`](./results/eval_ppo.csv), and the per-seed evaluation files under [`runs/`](./runs). Claims about intended protocols come from [`README.md`](./README.md) and [`config.py`](./config.py); claims about observed results come from the generated CSV artifacts.
