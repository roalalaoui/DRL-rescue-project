"""
Central configuration for the whole project.
Everything that can be tuned (seeds, hyper-parameters, reward overrides) lives here,
so that every change is visible in ONE place and easy to document.
"""
import os

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")
LOGS_DIR = os.path.join(ROOT, "logs")
for _d in (MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# Environments (copied from the notebook, cell 3 and cell 5 - NOT modified)
# ----------------------------------------------------------------------------
LAYOUT_SEED = 21                         # the maze used in the notebook
COMMON = dict(size=20, n_victims=1, n_fires=5, n_traps=0, n_doors=0,
              n_rays=16, max_steps=1000, n_loops=42)
CFG_STATIC = dict(level=0, n_movers=0, **COMMON)    # fixed walls + static fires
CFG_DYNAMIC = dict(level=1, n_movers=4, **COMMON)   # + spreading fires + 4 moving obstacles

# SHA-256 of environments/rescue_envs.py. If someone edits the provided environment
# code by accident, every script will tell you.
ENV_SHA256 = "1b1ca270d43db521eed4d9f6fbf9b2cb6477f83fb8bc8d48054e44af177975bb"

# ----------------------------------------------------------------------------
# Reward modifications
# ----------------------------------------------------------------------------
# The TP allows adjusting reward parameters if justified. The reward constants are
# class attributes of the environment (R_STEP, R_BUMP, R_VICTIM, R_EXIT_ALL,
# R_EXIT_SOME, R_LOST, R_DAMAGE, R_DEATH, SHAPING).
# DEFAULT: EMPTY = the ORIGINAL reward is used for training of BOTH agents.
# If you add entries here, they are applied ONLY during training (never during
# evaluation, so reported rewards stay comparable) and you must document why in README.
REWARD_OVERRIDES = {
    # "SHAPING": 0.3,
}

# ----------------------------------------------------------------------------
# Seeds  (an episode "seed" only controls the robot's random initial heading,
#         because the layout is fixed by LAYOUT_SEED and sensor noise is off)
# ----------------------------------------------------------------------------
TRAIN_SEED_BASE = 100_000                 # training episodes use 100000, 100001, ...
VAL_SEEDS = list(range(5000, 5008))       # 8 episodes: model selection DURING training
EVAL_SEEDS = list(range(1000, 1100))      # 100 episodes: FINAL evaluation (same for all agents)
# Extra "generalisation" test on unseen mazes. 10000-10099 is the interval that the
# provided environment reserves for evaluation (TEST_SEED_RANGE); never used in training.
HELDOUT_LAYOUTS = list(range(10000, 10030))

# ----------------------------------------------------------------------------
# Action repeat ("frame skip"): the agent chooses an action and it is applied for K
# consecutive environment steps (K*0.1 s). This is an AGENT-side choice (the environment is
# not touched). It is used by BOTH algorithms, in training AND evaluation, so the comparison
# stays fair. Rewards of the K steps are summed. Metrics (steps, collisions) are always
# counted in raw environment steps.
# ----------------------------------------------------------------------------
ACTION_REPEAT = 4

# ----------------------------------------------------------------------------
# DQN hyper-parameters (Double DQN + dueling + n-step)
# ----------------------------------------------------------------------------
DQN_HP = dict(
    total_steps=500_000,        # environment steps used for training (same for PPO)
    hidden=(256, 256),          # MLP size
    dueling=True,               # dueling head (advanced variant)
    n_step=3,                   # n-step returns: faster reward propagation over long trips
    gamma=0.995,                # per ENV step; per decision it becomes gamma**ACTION_REPEAT
    lr=3e-4,
    batch_size=128,
    buffer_size=300_000,
    learning_starts=5_000,      # random-ish warm-up before the first update
    train_freq=1,               # one gradient step every decision (= every ACTION_REPEAT env steps)
    target_update=2_000,        # hard copy online -> target every N env steps
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_frac=0.5,         # epsilon decays linearly over the first 50% of training
    grad_clip=10.0,
    eval_every=25_000,          # validation (greedy, VAL_SEEDS) every N steps
)

# ----------------------------------------------------------------------------
# PPO hyper-parameters (Actor-Critic)
# ----------------------------------------------------------------------------
PPO_HP = dict(
    total_steps=500_000,        # SAME budget as DQN -> fair comparison
    hidden=(128, 128),
    n_envs=8,                   # 8 copies of the dynamic env, stepped in turn
    rollout_len=64,            # DECISIONS per env per update (-> 1024 samples per update)
    gamma=0.995,
    gae_lambda=0.95,
    clip_eps=0.2,
    lr=3e-4,                    # linearly annealed to 0
    epochs=10,
    minibatch_size=256,
    ent_coef=0.03,
    vf_coef=0.5,
    max_grad_norm=0.5,
    eval_every_updates=12,      
)
