"""
MetricsWrapper - a READ-ONLY observer around the provided environment.

The provided `info` dict does not report wall bumps or fire contact, but the TP asks
for "collision frequency". We measure them WITHOUT changing the environment:
  * wall bumps    : we "spy" on the env's own `_resolve` method (it already returns
                    whether the robot was pushed out of a wall) - behaviour is identical.
  * mover hits    : taken from info["mover_contacts"] (provided by the env).
  * fire contact  : same geometric test the env uses (robot circle overlaps a fire circle).
The wrapper never alters actions, observations or rewards.
"""
import numpy as np

from environments.rescue_envs import ROBOT_R


class MetricsWrapper:
    def __init__(self, env):
        self.env = env                                   # the untouched provided env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.obs_dim = env.obs_dim
        self.n_actions = env.action_space.n
        self._pushed = False
        self._reset_counters()

        original_resolve = env._resolve

        def spy_resolve(p):                              # same result, we just record the flag
            pos, pushed = original_resolve(p)
            self._pushed = bool(pushed)
            return pos, pushed

        env._resolve = spy_resolve                       # instance-level, class not touched

    # -- counters ----------------------------------------------------------
    def _reset_counters(self):
        self.ep_return = 0.0
        self.ep_len = 0
        self.wall_bumps = 0
        self.fire_steps = 0

    def _fire_contact(self):
        e = self.env
        radii = e.fire_radii(e.time)
        if len(radii) == 0:
            return False
        d = np.hypot(*(e.layout["fires_xy"] - e.pos).T)
        return bool(np.any((radii > 0) & (d < radii + ROBOT_R)))

    # -- gym-like API ------------------------------------------------------
    def reset(self, seed=None, layout_seed=None):
        obs, info = self.env.reset(seed=seed, options={"layout_seed": layout_seed})
        self._reset_counters()
        return obs, info

    def step(self, action):
        self._pushed = False
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        self.ep_return += reward
        self.ep_len += 1
        self.wall_bumps += int(self._pushed)
        self.fire_steps += int(self._fire_contact())
        info = dict(info)                                # copy, do not touch the env's dict
        if terminated or truncated:
            info["episode"] = self.episode_stats()
        return obs, reward, terminated, truncated, info

    def episode_stats(self):
        i = self.env._info()
        mover_hits = int(i["mover_contacts"])
        return dict(
            ret=float(self.ep_return),
            steps=int(self.ep_len),
            success=int(i["success"]),                    # victim rescued AND exit reached
            rescued=int(i["rescued"]),
            died=int(i["died"]),
            final_health=float(i["health"]),
            wall_bumps=int(self.wall_bumps),
            mover_hits=mover_hits,
            fire_steps=int(self.fire_steps),
            collisions=int(self.wall_bumps + mover_hits + self.fire_steps),
        )

    @property
    def unwrapped(self):
        return self.env
