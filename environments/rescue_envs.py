# Environment definitions — self-contained
import numpy as np
import matplotlib.pyplot as plt

"""Gymnasium when installed, otherwise a tiny stand-in with the same API.

The environments only rely on: Env.reset/np_random, spaces.Box and spaces.Discrete.
With the real Gymnasium installed (recommended: `pip install gymnasium`) nothing
below the ImportError branch is used.
"""
try:
    import gymnasium as gym
    from gymnasium import spaces

    HAVE_GYMNASIUM = True
except ImportError:  # pragma: no cover - exercised only without gymnasium
    import numpy as _np

    HAVE_GYMNASIUM = False

    class _Box:
        def __init__(self, low, high, shape=None, dtype=_np.float32):
            self.dtype = _np.dtype(dtype)
            if shape is None:
                shape = _np.shape(low)
            self.shape = tuple(shape)
            self.low = _np.full(self.shape, low, dtype=self.dtype)
            self.high = _np.full(self.shape, high, dtype=self.dtype)
            self._rng = _np.random.default_rng()

        def seed(self, seed=None):
            self._rng = _np.random.default_rng(seed)

        def sample(self):
            return self._rng.uniform(self.low, self.high).astype(self.dtype)

        def contains(self, x):
            x = _np.asarray(x)
            return (
                x.shape == self.shape
                and bool(_np.all(x >= self.low))
                and bool(_np.all(x <= self.high))
            )

    class _Discrete:
        def __init__(self, n):
            self.n = int(n)
            self.shape = ()
            self.dtype = _np.dtype(_np.int64)
            self._rng = _np.random.default_rng()

        def seed(self, seed=None):
            self._rng = _np.random.default_rng(seed)

        def sample(self):
            return int(self._rng.integers(self.n))

        def contains(self, x):
            return 0 <= int(x) < self.n

    class spaces:  # noqa: N801
        Box = _Box
        Discrete = _Discrete

    class _Env:
        metadata = {}
        render_mode = None

        def __init__(self):
            self._np_random = None

        @property
        def np_random(self):
            if self._np_random is None:
                self._np_random = _np.random.default_rng()
            return self._np_random

        def reset(self, *, seed=None, options=None):
            if seed is not None or self._np_random is None:
                self._np_random = _np.random.default_rng(seed)

        def close(self):
            pass

    class gym:  # noqa: N801
        Env = _Env

"""Maze generation and grid utilities shared by Part 1 and Part 2.

Grid convention everywhere: cell = (row, col), row 0 at the TOP.
Walls are whole cells. Rooms sit on odd (row, col) indices and are joined by
one-cell-wide corridors, so a 12x12 grid gives a 6x6 lattice of rooms.
"""
import itertools
from collections import deque

import numpy as np

DIRS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right as (d_row, d_col)


def generate_maze(size, rng, n_loops=14):
    """Random maze: randomised depth-first search + `n_loops` extra openings.

    Returns a boolean array, True = wall. The DFS makes every room reachable;
    the extra openings create loops, so there are several routes between places.
    """
    if size < 5:
        raise ValueError("size must be >= 5")
    walls = np.ones((size, size), dtype=bool)
    rooms = [(r, c) for r in range(1, size, 2) for c in range(1, size, 2)]
    first = rooms[int(rng.integers(len(rooms)))]
    walls[first] = False
    stack = [first]
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in DIRS4:
            nr, nc = r + 2 * dr, c + 2 * dc
            if 1 <= nr < size and 1 <= nc < size and walls[nr, nc]:
                options.append((nr, nc, r + dr, c + dc))
        if options:
            nr, nc, wr, wc = options[int(rng.integers(len(options)))]
            walls[wr, wc] = False
            walls[nr, nc] = False
            stack.append((nr, nc))
        else:
            stack.pop()

    candidates = []
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if not walls[r, c]:
                continue
            if r % 2 == 0 and c % 2 == 1:
                if not walls[r - 1, c] and not walls[r + 1, c]:
                    candidates.append((r, c))
            elif r % 2 == 1 and c % 2 == 0:
                if not walls[r, c - 1] and not walls[r, c + 1]:
                    candidates.append((r, c))
    n_loops = min(int(n_loops), len(candidates))
    if n_loops > 0:
        for i in rng.choice(len(candidates), size=n_loops, replace=False):
            walls[candidates[int(i)]] = False
    return walls


def bfs_dist(walls, src, blocked=None):
    """4-connected shortest-path lengths from `src`; -1 where unreachable."""
    n_r, n_c = walls.shape
    dist = np.full(walls.shape, -1, dtype=np.int32)
    src = (int(src[0]), int(src[1]))
    if walls[src] or (blocked is not None and blocked[src]):
        return dist
    dist[src] = 0
    queue = deque([src])
    while queue:
        r, c = queue.popleft()
        d = dist[r, c] + 1
        for dr, dc in DIRS4:
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < n_r
                and 0 <= nc < n_c
                and dist[nr, nc] < 0
                and not walls[nr, nc]
                and (blocked is None or not blocked[nr, nc])
            ):
                dist[nr, nc] = d
                queue.append((nr, nc))
    return dist


def route_cells(walls, nodes):
    """Cells lying on at least one shortest path between two of `nodes`."""
    fields = [bfs_dist(walls, nd) for nd in nodes]
    mask = np.zeros(walls.shape, dtype=bool)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            dij = fields[i][nodes[j]]
            if dij < 0:
                continue
            mask |= (fields[i] >= 0) & (fields[j] >= 0) & (fields[i] + fields[j] == dij)
    return mask


def pick_hazard_cells(rng, walls, start, targets, k, forbidden, keep_connected=True, route_bias=0.7, terminal=None):
    """Choose up to `k` open cells for hazards (fires, traps, doors).

    forbidden       bool grid of cells that may not be chosen
    keep_connected  every target must stay reachable from `start` once the chosen
                    cells are blocked
    terminal        the exit cell: entering it ends the episode, so every other target
                    must also stay reachable WITHOUT walking through it
    route_bias      share of hazards put on shortest routes between start/targets,
                    so that they actually matter (force a detour) instead of
                    sitting in dead ends nobody visits
    """
    if k <= 0:
        return []
    nodes = [tuple(start)] + [tuple(t) for t in targets]
    on_route = route_cells(walls, nodes)
    terminal = None if terminal is None else tuple(terminal)
    terminal_mask = None
    if terminal is not None:
        terminal_mask = np.zeros(walls.shape, dtype=bool)
        terminal_mask[terminal] = True
    free = ~walls & ~forbidden
    cand_route = [tuple(int(v) for v in p) for p in np.argwhere(free & on_route)]
    cand_other = [tuple(int(v) for v in p) for p in np.argwhere(free & ~on_route)]
    rng.shuffle(cand_route)
    rng.shuffle(cand_other)

    chosen = []
    blocked = np.zeros(walls.shape, dtype=bool)

    def try_add(cell):
        if keep_connected:
            blocked[cell] = True
            d = bfs_dist(walls, nodes[0], blocked)
            ok = all(d[t] >= 0 for t in nodes[1:])
            if ok and terminal is not None:
                d2 = bfs_dist(walls, nodes[0], blocked | terminal_mask)
                ok = all(d2[t] >= 0 for t in nodes[1:] if t != terminal)
            if not ok:
                blocked[cell] = False
                return False
            chosen.append(cell)
            return True
        blocked[cell] = True
        chosen.append(cell)
        return True

    want_route = int(np.ceil(route_bias * k))
    for cell in cand_route:
        if len(chosen) >= want_route:
            break
        try_add(cell)
    for cell in cand_other:
        if len(chosen) >= k:
            break
        try_add(cell)
    for cell in cand_route:  # top up if not enough "other" cells were usable
        if len(chosen) >= k:
            break
        if not blocked[cell]:
            try_add(cell)
    return chosen


def _leaves_connected(walls, start, cell):
    blocked = np.zeros(walls.shape, dtype=bool)
    blocked[cell] = True
    reach = bfs_dist(walls, start, blocked) >= 0
    return bool(np.all(reach[~walls & ~blocked]))


def sample_base_layout(size, rng, n_victims, n_loops):
    """Maze + start + exit (far from start) + victims. Same RNG stream => same layout."""
    walls = generate_maze(size, rng, n_loops)
    free = [tuple(int(v) for v in p) for p in np.argwhere(~walls)]
    start = free[int(rng.integers(len(free)))]
    d = bfs_dist(walls, start)
    others = [p for p in free if p != start]
    values = np.array([d[p] for p in others])
    far = [p for p, v in zip(others, values) if v >= np.quantile(values, 0.75)]
    # The exit ends the episode, so it must not sit on the only way to anything else:
    # blocking it has to leave every other open cell reachable.
    safe = [p for p in far if _leaves_connected(walls, start, p)]
    if not safe:
        safe = [p for p in others if _leaves_connected(walls, start, p)] or far
    exit_ = safe[int(rng.integers(len(safe)))]
    pool = [p for p in others if p != exit_ and d[p] >= 3]
    if len(pool) < n_victims:
        pool = [p for p in others if p != exit_]
    idx = rng.choice(len(pool), size=n_victims, replace=False)
    victims = [pool[int(i)] for i in idx]
    return walls, start, exit_, victims


def optimal_tour(walls, start, victims, exit_=None, blocked=None):
    """Shortest tour start -> all victims (best order) [-> exit].

    The exit ends the episode, so it is only ever entered on the last leg.
    Returns (total_steps, victim_order, leg_lengths) or None if unreachable.
    """
    nodes = [tuple(start)] + [tuple(v) for v in victims]
    base = np.zeros(walls.shape, dtype=bool) if blocked is None else blocked.copy()
    exit_field = None
    if exit_ is not None:
        nodes.append(tuple(exit_))
        exit_field = bfs_dist(walls, exit_, base)          # distance to the exit (symmetric)
        base[tuple(exit_)] = True                          # never walk through it on the way
    fields = [bfs_dist(walls, nd, base) for nd in nodes]
    nv = len(victims)
    best = None
    for perm in itertools.permutations(range(1, nv + 1)):
        seq = [0, *perm] + ([nv + 1] if exit_ is not None else [])
        legs, ok = [], True
        for a, b in zip(seq[:-1], seq[1:]):
            leg = int(exit_field[nodes[a]]) if (exit_ is not None and b == nv + 1) else int(fields[a][nodes[b]])
            if leg < 0:
                ok = False
                break
            legs.append(leg)
        if ok and (best is None or sum(legs) < best[0]):
            best = (sum(legs), [p - 1 for p in perm], legs)
    return best

TEST_SEED_RANGE = (10_000, 10_100)

def draw_layout_seed(np_random):
    """Draw a layout seed outside the reserved evaluation interval."""
    while True:
        seed = int(np_random.integers(0, 2**31 - 1))
        if not (TEST_SEED_RANGE[0] <= seed < TEST_SEED_RANGE[1]):
            return seed

"""Part 2 - Rescue Arena: a continuous, dynamic and partially observable world.

Same scenario as Part 1 (same maze generator, same units: the arena is
size x size, one grid cell = one unit), but the robot now moves in continuous
space with inertia, senses the world through range sensors, and the world
changes while the robot is moving.

World coordinates: x = column direction, y = row direction (y points DOWN, as on
screen and as in Part 1). A positive heading rotates clockwise on screen.
"""
import math

import numpy as np


# ---- physics ----------------------------------------------------------------
DT = 0.1            # seconds per step
ROBOT_R = 0.25      # robot radius
A_MAX = 4.0         # forward acceleration at full thrust
DRAG = 2.0          # speed decays like -DRAG*v  (top speed = A_MAX / DRAG)
V_MAX = 2.0         # units / s forward
V_MIN = -0.8        # units / s backward
W_MAX = 3.0         # rad / s at full steering
TAU_W = 0.15        # s, response time of the turn rate
RESCUE_R = 0.45     # a victim is rescued when the robot centre gets this close
EXIT_R = 0.5        # the exit is reached when the robot centre gets this close
RAY_STEP = 0.05     # resolution of the wall sensor

# ---- hazards ----------------------------------------------------------------
FIRE_R_STATIC = 0.45   # radius of a fire when fires do not spread (level 0)
FIRE_R_INIT = 0.40     # radius when a spreading fire ignites
FIRE_R_MAX = 0.90
FIRE_GROWTH = 0.02     # units / s
FIRE_DPS = 0.6         # health lost per second while touching a fire
TRAP_R = 0.30
TRAP_DAMAGE = 0.35
MOVER_R = 0.26       # moving obstacle radius (world units)
MOVER_DAMAGE = 0.24 # health lost on contact, with cooldown     # health lost the first time an active trap is touched

# ---- sensor noise (level 3) ---------------------------------------------------
NOISE_RAY = 0.03       # std, on distances normalised by the sensor range
NOISE_BEARING = 0.05   # rad
NOISE_DIST = 0.02      # std, on distances normalised by the arena diagonal
DROPOUT = 0.02         # probability that one ray reading is lost (reads "nothing")

V_EFF = 1.4            # units/s used to size victim timers (a feasible rescue order always exists)

LEVEL_FEATURES = {
    0: dict(spread=False, traps=False, doors=False, timers=False, noise=False, movers=False),
    1: dict(spread=True, traps=False, doors=False, timers=False, noise=False, movers=True),
    2: dict(spread=True, traps=True, doors=True, timers=True, noise=False, movers=True),
    3: dict(spread=True, traps=True, doors=True, timers=True, noise=True, movers=True),
}


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class RescueArenaEnv(gym.Env):
    """Gymnasium-style environment, continuous actions.

    Action       Box(2,) in [-1, 1]: (thrust, steering).  Steering > 0 turns clockwise on screen.
    Observation  Box(2*n_rays + 5*n_victims + 8,) in [-1, 1], see OBS_LAYOUT.
    Level        0 continuous but static | 1 + spreading fire | 2 + traps, closing doors,
                 victim timers | 3 + noisy sensors
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    # ---- rewards -------------------------------------------------------
    R_STEP = -0.003
    R_BUMP = -0.02        # on every step where the robot is pushed out of a wall
    R_VICTIM = 1.0
    R_EXIT_ALL = 5.0      # leave with every victim rescued
    R_EXIT_SOME = 1.0     # leave with at least one (but not all) rescued
    R_LOST = -0.5         # a victim whose timer ran out
    R_DAMAGE = -2.0       # per unit of health lost (health starts at 1)
    R_DEATH = -1.0        # extra, when health reaches 0 (episode ends)
    SHAPING = 0.2         # reward per unit of distance gained towards the current objective

    def __init__(
        self,
        level=2,
        size=12,
        n_victims=3,
        n_fires=(4, 6),
        n_traps=(2, 4),
        n_doors=2,
        n_movers=3,
        n_rays=16,
        ray_range=4.0,
        max_steps=600,
        n_loops=14,
        fixed_layout_seed=None,
        render_mode=None,
    ):
        super().__init__()
        if level not in LEVEL_FEATURES:
            raise ValueError(f"level must be one of {sorted(LEVEL_FEATURES)}")
        if int(size) < 5 or int(n_victims) < 1 or int(n_rays) < 1 or float(ray_range) <= 0 or int(max_steps) < 1:
            raise ValueError("Require size >= 5, n_victims >= 1, n_rays >= 1, ray_range > 0, max_steps >= 1")
        if int(n_movers) < 0 or int(n_doors) < 0 or int(n_loops) < 0:
            raise ValueError("Counts n_movers, n_doors, and n_loops must be nonnegative")
        self.level = int(level)
        self.feat = LEVEL_FEATURES[self.level]
        self.size = int(size)
        self.n_victims = int(n_victims)
        self.n_fires = n_fires
        self.n_traps = n_traps
        self.n_doors = int(n_doors)
        self.n_movers = int(n_movers)
        self.n_rays = int(n_rays)
        self.ray_range = float(ray_range)
        self.max_steps = int(max_steps)
        self.max_time = self.max_steps * DT
        self.n_loops = int(n_loops)
        self.fixed_layout_seed = fixed_layout_seed
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or rgb_array")
        self.render_mode = render_mode

        self.obs_dim = 2 * self.n_rays + 5 * self.n_victims + 3 + 5
        self.observation_space = spaces.Box(-1.0, 1.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._ray_offsets = np.linspace(0.0, 2 * math.pi, self.n_rays, endpoint=False)
        self._ray_ts = np.arange(0.0, self.ray_range + RAY_STEP * 0.5, RAY_STEP)
        self._diag = self.size * math.sqrt(2.0)
        self.layout = None

    # ------------------------------------------------------------------
    # layout and schedules
    # ------------------------------------------------------------------
    @staticmethod
    def _count(spec, rng):
        if isinstance(spec, (tuple, list)):
            return int(rng.integers(int(spec[0]), int(spec[1]) + 1))
        return int(spec)

    @staticmethod
    def _xy(cell, rng, jitter):
        r, c = cell
        return np.array(
            [c + 0.5 + rng.uniform(-jitter, jitter), r + 0.5 + rng.uniform(-jitter, jitter)]
        )

    def _build_layout(self, rng):
        n = self.size
        feat = self.feat
        for _ in range(300):
            walls, start, exit_, victims = sample_base_layout(n, rng, self.n_victims, self.n_loops)
            targets = [exit_, *victims]
            protected = np.zeros((n, n), dtype=bool)
            near = np.zeros((n, n), dtype=bool)
            for r, c in (start, *targets):
                protected[r, c] = True
                near[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2] = True

            door_cells = []
            if feat["doors"] and self.n_doors > 0:
                passage = np.array([[(r % 2) != (c % 2) for c in range(n)] for r in range(n)])
                door_cells = pick_hazard_cells(
                    rng, walls, start, targets, self.n_doors, protected | ~passage,
                    keep_connected=True, terminal=exit_,
                )
                if len(door_cells) < self.n_doors:
                    continue
            door_mask = np.zeros((n, n), dtype=bool)
            for cell in door_cells:
                door_mask[cell] = True

            n_f = self._count(self.n_fires, rng)
            fire_cells = pick_hazard_cells(rng, walls, start, targets, n_f, near | door_mask, keep_connected=True, terminal=exit_)
            used = door_mask.copy()
            for cell in fire_cells:
                used[cell] = True
            trap_cells = []
            if feat["traps"]:
                n_t = self._count(self.n_traps, rng)
                trap_cells = pick_hazard_cells(rng, walls, start, targets, n_t, near | used, keep_connected=False)

            # Moving obstacles follow deterministic, seed-dependent, wall-free
            # line segments. Their trajectory can be replayed at any time t.
            mover_a, mover_b, mover_speed, mover_phase = [], [], [], []
            if feat["movers"] and self.n_movers:
                candidates = []
                for r in range(1, n - 1):
                    for c in range(1, n - 1):
                        if walls[r, c] or protected[r, c] or door_mask[r, c]:
                            continue
                        for dr, dc in ((0, 1), (1, 0)):
                            for span in (2, 3):
                                rr, cc = r + dr * span, c + dc * span
                                if rr >= n - 1 or cc >= n - 1:
                                    continue
                                cells = [(r + dr * k, c + dc * k) for k in range(span + 1)]
                                if all(not walls[z] and not protected[z] and not door_mask[z] for z in cells):
                                    candidates.append(((r, c), (rr, cc)))
                rng.shuffle(candidates)
                for start_c, end_c in candidates:
                    if len(mover_a) >= self.n_movers:
                        break
                    a = np.array([start_c[1] + .5, start_c[0] + .5])
                    b = np.array([end_c[1] + .5, end_c[0] + .5])
                    if any(min(np.linalg.norm(a - z), np.linalg.norm(b - z)) < 2.0 for z in mover_a):
                        continue
                    mover_a.append(a)
                    mover_b.append(b)
                    mover_speed.append(float(rng.uniform(.45, .9)))
                    mover_phase.append(float(rng.uniform(0., 2.)))
            # ---- schedules (seconds) ----
            fire_xy = np.array([self._xy(c, rng, 0.2) for c in fire_cells]).reshape(-1, 2)
            fire_t = np.zeros(len(fire_cells))
            if feat["spread"] and len(fire_cells) > 0:
                n0 = (len(fire_cells) + 1) // 2
                fire_t[n0:] = rng.uniform(3.0, 30.0, len(fire_cells) - n0)
                fire_t = rng.permutation(fire_t)
            trap_xy = np.array([self._xy(c, rng, 0.2) for c in trap_cells]).reshape(-1, 2)
            trap_t = rng.uniform(8.0, 35.0, len(trap_cells))
            door_t = rng.uniform(10.0, 35.0, len(door_cells))

            victim_xy = np.array([self._xy(c, rng, 0.15) for c in victims])
            exit_xy = np.array([exit_[1] + 0.5, exit_[0] + 0.5])

            deadlines = np.full(self.n_victims, np.inf)
            if feat["timers"]:
                final_walls = walls.copy()
                for cell in door_cells:
                    final_walls[cell] = True
                exit_block = np.zeros((n, n), dtype=bool)
                exit_block[exit_] = True
                tour = optimal_tour(final_walls, start, victims, None, blocked=exit_block)
                if tour is None:
                    continue
                _, order, legs = tour
                arrival = np.cumsum(legs) / V_EFF
                for rank, vi in enumerate(order):
                    slack = rng.uniform(1.3, 1.8)
                    deadlines[vi] = min(self.max_time, arrival[rank] * slack + 8.0)

            return dict(
                walls=walls,
                start=start,
                exit=exit_,
                victims=victims,
                victim_xy=victim_xy,
                exit_xy=exit_xy,
                fires_xy=fire_xy,
                fire_t=fire_t,
                traps_xy=trap_xy,
                trap_t=trap_t,
                door_cells=door_cells,
                door_t=door_t,
                deadlines=deadlines,
                mover_a=np.asarray(mover_a, dtype=float).reshape(-1, 2),
                mover_b=np.asarray(mover_b, dtype=float).reshape(-1, 2),
                mover_speed=np.asarray(mover_speed, dtype=float),
                mover_phase=np.asarray(mover_phase, dtype=float),
            )
        raise RuntimeError("could not build a layout; try different parameters")

    # ---- schedule queries (pure functions of time; also used by the plots) ----
    def fire_radii(self, time):
        L = self.layout
        if not self.feat["spread"]:
            return np.full(len(L["fire_t"]), FIRE_R_STATIC)
        grown = np.minimum(FIRE_R_MAX, FIRE_R_INIT + FIRE_GROWTH * (time - L["fire_t"]))
        return np.where(time >= L["fire_t"], grown, 0.0)

    def mover_positions(self, time):
        """Time-continuous, deterministic triangular-wave trajectories."""
        L = self.layout
        a, b = L["mover_a"], L["mover_b"]
        if not len(a):
            return a.copy()
        distance = np.linalg.norm(b - a, axis=1)
        phase = (time * L["mover_speed"] / distance + L["mover_phase"]) % 2.0
        alpha = np.where(phase <= 1.0, phase, 2.0 - phase)
        return a + alpha[:, None] * (b - a)

    # ------------------------------------------------------------------
    # gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        """options={"layout_seed": k} reproduces the exact maze AND the exact schedule of
        dynamic events (fires, traps, doors, timers). Sensor noise follows `seed`."""
        super().reset(seed=seed)
        options = options or {}
        layout_seed = options.get("layout_seed", self.fixed_layout_seed)
        if layout_seed is None:
            layout_seed = draw_layout_seed(self.np_random)
        self.layout = self._build_layout(np.random.default_rng(layout_seed))
        L = self.layout

        self.walls = L["walls"].copy()
        self.door_closed = [False] * len(L["door_cells"])
        self.trap_triggered = [False] * len(L["trap_t"])
        self._last_mover_hit = -1000
        self.mover_contacts = 0
        self.rescued = [False] * self.n_victims
        self.lost = [False] * self.n_victims
        r, c = L["start"]
        self.pos = np.array([c + 0.5, r + 0.5])
        self.theta = float(self.np_random.uniform(-math.pi, math.pi))
        self.v = 0.0
        self.omega = 0.0
        self.health = 1.0
        self.t = 0
        self.success = False
        self.died = False
        return self._obs(), self._info(layout_seed=int(layout_seed))

    @property
    def time(self):
        return self.t * DT

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != 2 or not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1.0):
            raise ValueError("action must be two finite components in [-1, 1]: (thrust, steering)")
        thrust, steer = float(a[0]), float(a[1])
        self.t += 1
        time = self.time

        # objective used for the shaping term (chosen before moving)
        target_xy = self._objective_xy()
        d_prev = float(np.hypot(*(target_xy - self.pos)))

        # ---- dynamics ----
        self.v = float(np.clip(self.v + (A_MAX * thrust - DRAG * self.v) * DT, V_MIN, V_MAX))
        self.omega += (W_MAX * steer - self.omega) * min(1.0, DT / TAU_W)
        self.theta = _wrap(self.theta + self.omega * DT)
        proposed = self.pos + self.v * DT * np.array([math.cos(self.theta), math.sin(self.theta)])
        self.pos, pushed = self._resolve(proposed)
        reward = self.R_STEP
        if pushed:
            self.v *= 0.5
            reward += self.R_BUMP

        # ---- world events ----
        self._update_doors(time)

        # ---- rescue, then expiry of timers ----
        for i in range(self.n_victims):
            if self.rescued[i] or self.lost[i]:
                continue
            if np.hypot(*(self.layout["victim_xy"][i] - self.pos)) < RESCUE_R:
                self.rescued[i] = True
                reward += self.R_VICTIM
        if self.feat["timers"]:
            for i in range(self.n_victims):
                if not self.rescued[i] and not self.lost[i] and time >= self.layout["deadlines"][i]:
                    self.lost[i] = True
                    reward += self.R_LOST

        # ---- hazards ----
        damage = 0.0
        radii = self.fire_radii(time)
        if len(radii) > 0:
            d = np.hypot(*(self.layout["fires_xy"] - self.pos).T)
            if np.any((radii > 0) & (d < radii + ROBOT_R)):
                damage += FIRE_DPS * DT
        # Contact with a moving obstacle is damaging, with a short cooldown.
        movers = self.mover_positions(time)
        if len(movers) and np.any(np.linalg.norm(movers - self.pos, axis=1) < ROBOT_R + MOVER_R):
            if self.t - self._last_mover_hit >= 8:
                damage += MOVER_DAMAGE
                self._last_mover_hit = self.t
                self.mover_contacts += 1
                reward += self.R_BUMP
                self.v *= 0.25
        for j, (xy, t_on) in enumerate(zip(self.layout["traps_xy"], self.layout["trap_t"])):
            if time >= t_on and not self.trap_triggered[j] and np.hypot(*(xy - self.pos)) < TRAP_R + ROBOT_R:
                self.trap_triggered[j] = True
                damage += TRAP_DAMAGE
        if damage > 0:
            self.health = max(0.0, self.health - damage)
            reward += self.R_DAMAGE * damage

        terminated = False
        if self.health <= 0.0:
            terminated, self.died = True, True
            reward += self.R_DEATH
        elif all(self.rescued[i] or self.lost[i] for i in range(self.n_victims)) and np.hypot(*(self.layout["exit_xy"] - self.pos)) < EXIT_R:
            terminated = True
            n_saved = sum(self.rescued)
            if n_saved == self.n_victims:
                reward += self.R_EXIT_ALL
                self.success = True
            elif n_saved > 0:
                reward += self.R_EXIT_SOME

        reward += self.SHAPING * (d_prev - float(np.hypot(*(target_xy - self.pos))))
        truncated = (not terminated) and self.t >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _info(self, **extra):
        info = {
            "rescued": int(sum(self.rescued)),
            "lost": int(sum(self.lost)),
            "health": float(self.health),
            "time": float(self.time),
            "success": bool(self.success),
            "died": bool(self.died),
            "mover_contacts": int(getattr(self, "mover_contacts", 0)),
        }
        info.update(extra)
        return info

    def _active_victims(self):
        return [i for i in range(self.n_victims) if not self.rescued[i] and not self.lost[i]]

    def _objective_xy(self):
        active = self._active_victims()
        if active:
            d = [np.hypot(*(self.layout["victim_xy"][i] - self.pos)) for i in active]
            return self.layout["victim_xy"][active[int(np.argmin(d))]]
        return self.layout["exit_xy"]

    def _wall(self, r, c):
        return r < 0 or c < 0 or r >= self.size or c >= self.size or bool(self.walls[r, c])

    def _resolve(self, p):
        """Push the robot circle out of wall cells. Returns (position, was_pushed)."""
        p = p.copy()
        pushed = False
        for _ in range(3):
            moved = False
            r0, c0 = int(math.floor(p[1])), int(math.floor(p[0]))
            for r in range(r0 - 1, r0 + 2):
                for c in range(c0 - 1, c0 + 2):
                    if not self._wall(r, c):
                        continue
                    qx = min(max(p[0], c), c + 1)
                    qy = min(max(p[1], r), r + 1)
                    dx, dy = p[0] - qx, p[1] - qy
                    d2 = dx * dx + dy * dy
                    if d2 >= ROBOT_R**2:
                        continue
                    if d2 > 1e-12:
                        d = math.sqrt(d2)
                        p[0] += dx / d * (ROBOT_R - d)
                        p[1] += dy / d * (ROBOT_R - d)
                    else:  # centre inside the wall: leave through the nearest side
                        sides = [
                            (p[0] - c, (c - ROBOT_R, p[1])),
                            (c + 1 - p[0], (c + 1 + ROBOT_R, p[1])),
                            (p[1] - r, (p[0], r - ROBOT_R)),
                            (r + 1 - p[1], (p[0], r + 1 + ROBOT_R)),
                        ]
                        p[0], p[1] = min(sides, key=lambda s: s[0])[1]
                    pushed = moved = True
            if not moved:
                break
        return p, pushed

    def _update_doors(self, time):
        L = self.layout
        for k, cell in enumerate(L["door_cells"]):
            if self.door_closed[k] or time < L["door_t"][k]:
                continue
            if self._can_close(cell):
                self.walls[cell] = True
                self.door_closed[k] = True

    def _can_close(self, cell):
        """Check grid-cell connectivity and immediate robot clearance; not continuous-space certification."""
        r, c = cell
        qx = min(max(self.pos[0], c), c + 1)
        qy = min(max(self.pos[1], r), r + 1)
        if math.hypot(self.pos[0] - qx, self.pos[1] - qy) < ROBOT_R + 0.05:
            return False
        tmp = self.walls.copy()
        tmp[cell] = True
        rc = (int(math.floor(self.pos[1])), int(math.floor(self.pos[0])))
        if tmp[rc]:
            return False
        exit_cell = self.layout["exit"]
        exit_block = np.zeros_like(tmp)
        exit_block[exit_cell] = True
        d_exit = bfs_dist(tmp, rc)
        d_victims = bfs_dist(tmp, rc, exit_block)  # the exit ends the episode: do not route through it
        if d_exit[exit_cell] < 0:
            return False
        return all(d_victims[self.layout["victims"][i]] >= 0 for i in self._active_victims())

    # ---- sensing ------------------------------------------------------
    def _hazard_circles(self, time):
        L = self.layout
        centres, radii = [], []
        fr = self.fire_radii(time)
        for xy, rad in zip(L["fires_xy"], fr):
            if rad > 0:
                centres.append(xy)
                radii.append(rad)
        for j, (xy, t_on) in enumerate(zip(L["traps_xy"], L["trap_t"])):
            if time >= t_on and not self.trap_triggered[j]:
                centres.append(xy)
                radii.append(TRAP_R)
        for xy in self.mover_positions(time):
            centres.append(xy)
            radii.append(MOVER_R)
        if not centres:
            return np.zeros((0, 2)), np.zeros(0)
        return np.array(centres), np.array(radii)

    def cast_rays(self, pos=None, theta=None):
        """Raw ray distances in world units: (wall_dist, hazard_dist), each (n_rays,).
        A ray reports `ray_range` when it sees nothing. Hazards hidden behind walls are not seen."""
        pos = self.pos if pos is None else pos
        theta = self.theta if theta is None else theta
        angles = theta + self._ray_offsets
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)

        pts = pos[None, None, :] + self._ray_ts[None, :, None] * dirs[:, None, :]
        cols = np.floor(pts[..., 0]).astype(int)
        rows = np.floor(pts[..., 1]).astype(int)
        inside = (rows >= 0) & (rows < self.size) & (cols >= 0) & (cols < self.size)
        hit = ~inside | self.walls[np.clip(rows, 0, self.size - 1), np.clip(cols, 0, self.size - 1)]
        first = hit.argmax(axis=1)
        wall_d = np.where(hit.any(axis=1), self._ray_ts[first], self.ray_range)

        centres, radii = self._hazard_circles(self.time)
        haz_d = np.full(self.n_rays, self.ray_range)
        if len(radii) > 0:
            oc = centres[None, :, :] - pos[None, None, :]          # (1, K, 2)
            b = (dirs[:, None, :] * oc).sum(-1)                    # (R, K)
            c2 = (oc**2).sum(-1) - radii[None, :] ** 2             # (1, K)
            disc = b * b - c2
            valid = (disc >= 0) & ((c2 < 0) | (b > 0))
            t_hit = np.where(c2 < 0, 0.0, b - np.sqrt(np.maximum(disc, 0.0)))
            t_hit = np.where(valid, t_hit, np.inf).min(axis=1)
            haz_d = np.where(t_hit < wall_d, np.minimum(t_hit, self.ray_range), self.ray_range)
        return wall_d, haz_d

    def _bearing(self, target_xy):
        d = target_xy - self.pos
        return _wrap(math.atan2(d[1], d[0]) - self.theta), float(np.hypot(*d))

    def _obs(self):
        time = self.time
        noise = self.feat["noise"]
        rng = self.np_random
        wall_d, haz_d = self.cast_rays()
        wall_n = wall_d / self.ray_range
        haz_n = haz_d / self.ray_range
        if noise:
            wall_n = wall_n + rng.normal(0.0, NOISE_RAY, self.n_rays)
            haz_n = haz_n + rng.normal(0.0, NOISE_RAY, self.n_rays)
            wall_n = np.where(rng.random(self.n_rays) < DROPOUT, 1.0, wall_n)
            haz_n = np.where(rng.random(self.n_rays) < DROPOUT, 1.0, haz_n)
        wall_n = np.clip(wall_n, 0.0, 1.0)
        haz_n = np.clip(haz_n, 0.0, 1.0)

        def beacon(target_xy):
            ang, dist = self._bearing(target_xy)
            dist_n = dist / self._diag
            if noise:
                ang += rng.normal(0.0, NOISE_BEARING)
                dist_n += rng.normal(0.0, NOISE_DIST)
            return math.cos(ang), math.sin(ang), float(np.clip(dist_n, 0.0, 1.0))

        active = self._active_victims()
        active.sort(key=lambda i: np.hypot(*(self.layout["victim_xy"][i] - self.pos)))
        victim_block = []
        for slot in range(self.n_victims):
            if slot < len(active):
                i = active[slot]
                cs, sn, dn = beacon(self.layout["victim_xy"][i])
                if self.feat["timers"]:
                    tf = float(np.clip((self.layout["deadlines"][i] - time) / self.max_time, 0.0, 1.0))
                else:
                    tf = 1.0
                victim_block += [1.0, cs, sn, dn, tf]
            else:
                victim_block += [0.0, 0.0, 0.0, 0.0, 0.0]
        exit_block = list(beacon(self.layout["exit_xy"]))
        self_block = [
            self.v / V_MAX,
            self.omega / W_MAX,
            self.health,
            1.0 - self.t / self.max_steps,
            sum(self.rescued) / self.n_victims,
        ]
        obs = np.concatenate([wall_n, haz_n, victim_block, exit_block, self_block]).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    OBS_LAYOUT = (
        "[0 : n_rays]            wall distance per ray (1 = nothing within range)\n"
        "[n_rays : 2*n_rays]     fire/trap/mover distance per ray (1 = nothing; hidden behind walls)\n"
        "next 5*n_victims        per victim slot, nearest first: active, cos, sin, distance, time left\n"
        "next 3                  exit: cos, sin, distance\n"
        "last 5                  speed, turn rate, health, episode time left, fraction rescued"
    )

    def render(self):
        if self.render_mode == "rgb_array":

            return render_arena(self)
        return None

"""Discrete action interface to the same continuous physical arena.

States, sensors, robot dynamics and rendering are inherited without change.
Only the action interface is discretized (nine motor commands).
"""
import numpy as np

# (thrust, steer). 3 thrust values x 3 steering values.
MOTOR_ACTIONS = np.asarray([(t, w) for t in (-1.0, 0.0, 1.0)
                            for w in (-1.0, 0.0, 1.0)], dtype=np.float32)

class DiscreteRescueArenaEnv(RescueArenaEnv):
    """Gymnasium Discrete(9) actions, continuous Box observations."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_space = spaces.Discrete(len(MOTOR_ACTIONS))

    def step(self, action):
        aa = np.asarray(action)
        if aa.ndim != 0 or aa.dtype.kind not in "iu" or not self.action_space.contains(int(aa)):
            raise ValueError(f"invalid discrete action: {action!r}; expected integer 0..{len(MOTOR_ACTIONS)-1}")
        return super().step(MOTOR_ACTIONS[int(aa)])

"""Drawing helpers. Uses matplotlib's object API only (no pyplot), so it is safe on headless machines."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

C_FLOOR = "#f4efe6"
C_WALL = "#2d3142"
C_FIRE = "#e4572e"
C_FIRE_EDGE = "#8a2b0d"
C_VICTIM = "#1b998b"
C_EXIT = "#3a86ff"
C_ROBOT = "#ffbe0b"
C_TRAP = "#7b2cbf"
C_DOOR = "#d9a066"
C_RAY = "#8d99ae"
C_MOVER = "#9a4ddb"


def _walls_layer(ax, walls):
    n = walls.shape[0]
    ax.imshow(
        walls.astype(float),
        cmap=ListedColormap([C_FLOOR, C_WALL]),
        vmin=0,
        vmax=1,
        extent=(0, n, n, 0),
        interpolation="nearest",
        zorder=0,
    )
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _star(ax, x, y, size=18):
    ax.plot(x, y, marker="*", color=C_EXIT, mec="white", mew=1.2, ms=size, ls="none", zorder=5)


def _victim(ax, x, y, size=11):
    ax.plot(x, y, marker="o", color=C_VICTIM, mec="white", mew=1.2, ms=size, ls="none", zorder=5)
    ax.plot(x, y, marker="+", color="white", mew=2, ms=size * 0.6, ls="none", zorder=6)


def draw_grid_env(ax, env, title=None, grid=True):
    """Part 1 view of the current state."""
    n = env.size
    _walls_layer(ax, env.walls)
    if grid:
        for k in range(n + 1):
            ax.axhline(k, color="#b8b0a0", lw=0.4, alpha=0.6, zorder=1)
            ax.axvline(k, color="#b8b0a0", lw=0.4, alpha=0.6, zorder=1)
    er, ec = env.exit
    ax.add_patch(Rectangle((ec, er), 1, 1, color=C_EXIT, alpha=0.25, zorder=2))
    _star(ax, ec + 0.5, er + 0.5)
    for r, c in env.fires:
        ax.add_patch(Rectangle((c + 0.08, r + 0.08), 0.84, 0.84, color=C_FIRE, zorder=2))
        ax.plot(c + 0.5, r + 0.5, marker="x", color=C_FIRE_EDGE, mew=2.2, ms=8, ls="none", zorder=3)
    for i, (r, c) in enumerate(env.victims):
        if not env.rescued[i]:
            _victim(ax, c + 0.5, r + 0.5)
    ar, ac = env.agent
    ax.plot(ac + 0.5, ar + 0.5, marker="o", color=C_ROBOT, mec="black", mew=1.5, ms=12, ls="none", zorder=7)
    if title:
        ax.set_title(title, fontsize=10)


def grid_legend_handles():
    return [
        Patch(facecolor=C_WALL, label="wall"),
        Line2D([], [], marker="o", color=C_ROBOT, mec="black", mew=1.5, ms=10, ls="none", label="robot"),
        Line2D([], [], marker="o", color=C_VICTIM, mec="white", ms=10, ls="none", label="victim"),
        Patch(facecolor=C_FIRE, label="fire (deadly)"),
        Line2D([], [], marker="*", color=C_EXIT, mec="white", ms=14, ls="none", label="exit"),
    ]


def draw_arena(ax, env, t=None, show_rays=False, title=None):
    """Part 2 view. t=None draws the live state; t=<seconds> draws the scheduled
    state of the world at that time (robot shown at its start), without running anything."""

    L = env.layout
    live = t is None
    time = env.time if live else float(t)
    walls = env.walls.copy() if live else L["walls"].copy()
    if not live:
        for k, cell in enumerate(L["door_cells"]):
            if time >= L["door_t"][k]:
                walls[cell] = True
    _walls_layer(ax, walls)

    for k, (r, c) in enumerate(L["door_cells"]):
        closed = env.door_closed[k] if live else time >= L["door_t"][k]
        if closed:
            ax.add_patch(Rectangle((c, r), 1, 1, fill=False, hatch="////", edgecolor=C_DOOR, lw=0, zorder=3))
        else:
            ax.add_patch(Rectangle((c + 0.06, r + 0.06), 0.88, 0.88, fill=False, ls="--", ec=C_DOOR, lw=2, zorder=3))

    er, ec = L["exit"]
    ax.add_patch(Rectangle((ec, er), 1, 1, color=C_EXIT, alpha=0.25, zorder=2))
    _star(ax, *L["exit_xy"])

    for (x, y), rad in zip(L["fires_xy"], env.fire_radii(time)):
        if rad > 0:
            ax.add_patch(Circle((x, y), rad, color=C_FIRE, alpha=0.55, zorder=2))
            ax.add_patch(Circle((x, y), rad, fill=False, ec=C_FIRE_EDGE, lw=1.2, zorder=3))

    for j, ((x, y), t_on) in enumerate(zip(L["traps_xy"], L["trap_t"])):
        triggered = live and env.trap_triggered[j]
        if time >= t_on and not triggered:
            ax.add_patch(Circle((x, y), TRAP_R, color=C_TRAP, alpha=0.35, zorder=2))
            ax.plot(x, y, marker="D", color=C_TRAP, mec="white", mew=1, ms=8, ls="none", zorder=4)

    for x, y in env.mover_positions(time):
        ax.add_patch(Circle((x, y), 0.26, fc=C_MOVER, ec="white", lw=1.1, zorder=5))
        ax.plot(x, y, marker="x", color="white", ms=4, zorder=6)

    for i, (x, y) in enumerate(L["victim_xy"]):
        deadline = L["deadlines"][i]
        if live:
            if env.rescued[i]:
                continue
            gone = env.lost[i]
        else:
            gone = time >= deadline
        if gone:
            ax.plot(x, y, marker="x", color="#6c757d", mew=2.5, ms=10, ls="none", zorder=5)
        else:
            _victim(ax, x, y)
            if np.isfinite(deadline):
                ax.text(x, y - 0.38, f"{max(deadline - time, 0):.0f}s", ha="center", va="bottom",
                        fontsize=7, color="black", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    if live:
        pos, theta = env.pos, env.theta
    else:
        r0, c0 = L["start"]
        pos, theta = np.array([c0 + 0.5, r0 + 0.5]), 0.0
    if show_rays and live:
        wall_d, haz_d = env.cast_rays()
        angles = theta + env._ray_offsets
        for a, dw, dh in zip(angles, wall_d, haz_d):
            d = np.array([np.cos(a), np.sin(a)])
            ax.plot(*zip(pos, pos + d * dw), color=C_RAY, lw=0.9, zorder=4)
            if dh < env.ray_range:
                ax.plot(*zip(pos, pos + d * dh), color=C_FIRE_EDGE, lw=1.6, zorder=4)
    ax.add_patch(Circle(pos, ROBOT_R, color=C_ROBOT, ec="black", lw=1.5, zorder=7))
    ax.plot(*zip(pos, pos + 0.45 * np.array([np.cos(theta), np.sin(theta)])), color="black", lw=2, zorder=8)
    if title:
        ax.set_title(title, fontsize=10)


def arena_legend_handles():
    return [
        Patch(facecolor=C_WALL, label="wall"),
        Line2D([], [], marker="o", color=C_ROBOT, mec="black", mew=1.5, ms=10, ls="none", label="robot"),
        Line2D([], [], marker="o", color=C_VICTIM, mec="white", ms=10, ls="none", label="victim (+ timer)"),
        Patch(facecolor=C_FIRE, alpha=0.55, ec=C_FIRE_EDGE, label="fire (grows)"),
        Patch(facecolor=C_MOVER, label="moving obstacle"),
        Line2D([], [], marker="D", color=C_TRAP, mec="white", ms=8, ls="none", label="trap (appears)"),
        Patch(facecolor="none", ec=C_DOOR, ls="--", lw=2, label="door (will close)"),
        Patch(facecolor=C_WALL, hatch="////", ec=C_DOOR, lw=0, label="door (closed)"),
        Line2D([], [], marker="*", color=C_EXIT, mec="white", ms=14, ls="none", label="exit"),
    ]


def _fig_to_rgb(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def render_grid(env, px=480):
    fig = Figure(figsize=(5, 5), dpi=px / 5)
    ax = fig.add_subplot(111)
    draw_grid_env(ax, env)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    return _fig_to_rgb(fig)


def render_arena(env, px=480, show_rays=True):
    fig = Figure(figsize=(5, 5), dpi=px / 5)
    ax = fig.add_subplot(111)
    draw_arena(ax, env, show_rays=show_rays)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    return _fig_to_rgb(fig)
