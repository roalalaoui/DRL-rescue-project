"""
Builds the two environments exactly as the notebook does (same classes, same configs).
We do NOT modify the environment code - we only import it.
"""
import hashlib
import os

# The provided code imports matplotlib.pyplot; force a headless backend so that
# scripts also work on servers / Colab without a display.
os.environ.setdefault("MPLBACKEND", "Agg")

import config
from environments.rescue_envs import DiscreteRescueArenaEnv   # the PROVIDED class
from environments.wrappers import MetricsWrapper

_ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rescue_envs.py")


def check_env_unchanged(verbose=True):
    """Compare the SHA-256 of the provided environment file with the stored value."""
    with open(_ENV_FILE, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    ok = digest == config.ENV_SHA256
    if verbose:
        print("[env check] provided environment file unchanged:", "OK" if ok else "!!! MODIFIED !!!")
    return ok


def make_env(kind, reward_overrides=None, render_mode=None):
    """
    kind: "static" or "dynamic".
    reward_overrides: dict like {"SHAPING": 0.3} applied to THIS instance only
                      (used for training only; evaluation passes None = original reward).
    Returns a MetricsWrapper around DiscreteRescueArenaEnv (9 discrete actions).
    """
    if kind == "static":
        cfg = config.CFG_STATIC
    elif kind == "dynamic":
        cfg = config.CFG_DYNAMIC
    else:
        raise ValueError("kind must be 'static' or 'dynamic'")
    env = DiscreteRescueArenaEnv(render_mode=render_mode, **cfg)
    if reward_overrides:
        for name, value in reward_overrides.items():
            if not hasattr(env, name):
                raise AttributeError(f"unknown reward parameter {name}")
            setattr(env, name, value)      # instance attribute, class stays untouched
    return MetricsWrapper(env)
