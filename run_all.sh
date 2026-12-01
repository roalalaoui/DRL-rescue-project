#!/bin/bash
# Runs the complete pipeline, stage by stage. Stop with Ctrl+C at any time.
set -e
python visualize.py --envs                 # 0. look at the environments
python train_dqn.py                        # 1. train DQN in the STATIC environment
python evaluate.py --agent dqn             # 2. evaluate DQN in static AND dynamic (no retraining)
python train_ppo.py                        # 3. train PPO in the DYNAMIC environment
python evaluate.py --agent ppo             # 4. evaluate PPO
python compare.py                          # 5. tables + plots
python visualize.py --trajectories         # 6. trajectories
