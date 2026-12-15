"""
Config-driven grid MDP for static CVaR; drop-in alternative to CliffWalkEnv.

States are grid cells in row-major order (s = r * width + c). If ``fail_prob`` is set,
two states follow the cells: FAIL (pays ``fail_reward`` once) then SINK (absorbing, reward 0).
"""

import csv
import glob
import json
import os
import re
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cliffwalk import categorical_sample

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # UP, RIGHT, DOWN, LEFT (as in cliffwalk.py)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_COLUMNS = {"label_rewards": "reward", "label_side_slip": "side_slip", "label_back_slip": "back_slip",
                 "label_hazard": "hazard"}
PER_CELL_FIELDS = ("rewards", "side_slip", "back_slip")  # replaced by label values when `labels` is set


def deepglobe_config(tile: str) -> str:
    """
    Grid-config path for a DeepGlobe tile: ``331533`` (smallest grid built for it) or ``331533_10x10``.
    """
    folder = os.path.join(REPO, "environments", "grid_configs")
    pattern = f"deepglobe_{tile}.json" if "x" in tile else f"deepglobe_{tile}_*x*.json"
    matches = glob.glob(os.path.join(folder, pattern))
    if not matches:
        raise FileNotFoundError(f"no grid config for tile {tile} in {folder}; build it with "
                                f"python -m deepglobe.build_config --tile {tile.split('_')[0]}")
    def rank(p):  # smallest grid first; the plain config before variants such as ..._10x10_br-tl.json
        h, w = re.findall(r"_(\d+)x(\d+)", os.path.basename(p))[0]
        return int(h) * int(w), len(os.path.basename(p))
    return min(matches, key=rank)


@dataclass
class GridConfig:
    """
    Grid MDP spec. Per-cell fields take a scalar or a (height, width) array.
    Moves (relative to the commanded direction): each perpendicular side `side_slip`, backwards
    `back_slip`, intended 1 - 2 * side_slip - back_slip.
    Labeled maps: set `labels` (H, W, K fractions over `label_names`); per-cell values are then the
    fraction-weighted `label_*` values, replacing `rewards` / `side_slip` / `back_slip`, and a cell is
    a hazard when its fraction of hazard-flagged labels is >= `hazard_thresh` (unless `hazard` is given).
    `label_params` names a CSV (columns name, reward, side_slip, back_slip, hazard; relative paths are
    from the repo root) that is read every time the env is built, so editing it changes every config
    that points to it. A `label_*` block written in the config overrides that CSV column for this
    config only.
    """
    height: int
    width: int
    start: tuple[int, int]
    goal: tuple[int, int]
    tile: str | None = None            # DeepGlobe source tile id (metadata; the env ignores it)
    window: list | None = None         # [row, col, size] pixel crop of that tile (metadata)
    label_params: str | None = None    # per-label CSV, e.g. deepglobe/class_params.csv
    label_rewards: dict | None = None  # label -> reward (<= 0), used with `labels`
    label_side_slip: dict | None = None  # label -> side_slip, used with `labels`
    label_back_slip: dict | None = None  # label -> back_slip, used with `labels`
    label_hazard: dict | None = None   # label -> 0/1 hazard flag, used with `labels`
    hazard_thresh: float = 0.5         # hazard cell if fraction of hazard labels >= this, with `labels`
    rewards: object = -1.0     # reward for leaving each cell, <= 0; goal forced to 0
    side_slip: object = 0.0    # prob. of slipping to EACH perpendicular neighbour
    back_slip: object = 0.0    # prob. of moving backwards
    hazard: object = None      # bool mask: counted as cliff entries in metrics/plots (overrides labels)
    blocked: object = None     # bool mask: obstacles; moving into one keeps the agent in place
    fail_prob: object = None   # prob. of failing when leaving each cell (adds FAIL, SINK)
    fail_reward: float = 0.0   # one-off reward on failure, <= 0
    label_names: list | None = None    # order of the last axis of `labels`
    labels: object = None              # (H, W, K) label fractions per cell

    @classmethod
    def from_json(cls, path: str) -> "GridConfig":
        with open(path) as f:
            return cls(**json.load(f))

    def to_json(self, path: str) -> None:
        labeled = self.labels is not None
        skip = PER_CELL_FIELDS if labeled else ("hazard_thresh",)  # fields the env would not use
        d = {k: v.tolist() if isinstance(v, np.ndarray) else v
             for k, v in asdict(self).items() if v is not None and k not in skip}
        text = json.dumps(d, indent=1)
        text = re.sub(r"\[\s+([-\d.,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
        with open(path, "w") as f:  # innermost numeric lists kept on one line
            f.write(text + "\n")


class GridEnv(gym.Env):
    """
    Grid MDP from a GridConfig (object, dict or JSON path). Exposes what algos/ and common/ use:
    nS, nA, P (nS, nA, nS), R (nS, nA), start_state, goal_state, to_state, from_state, get_cliff_states.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, config, render_mode=None, is_slippery=True, reset_prob=0.0, random_generator=None):
        super().__init__()
        if isinstance(config, str):
            config = GridConfig.from_json(config)
        elif isinstance(config, dict):
            config = GridConfig(**config)
        self.config = config
        self.height, self.width = int(config.height), int(config.width)
        self.shape = (self.height, self.width)
        self.n_cells = self.height * self.width

        def grid(x, dtype):  # scalar/array/None -> (height, width) array
            return np.broadcast_to(np.asarray(0 if x is None else x, dtype=dtype), self.shape).copy()

        # Per-cell maps, each (height, width): reward, side slip, back slip.
        # Plain configs: taken from `rewards` / `side_slip` / `back_slip` (scalar or array).
        self.rewards = grid(config.rewards, float)
        self.side_slip = grid(config.side_slip, float)  # side_slip[r, c]: P(slip to EACH perpendicular neighbour)
        self.back_slip = grid(config.back_slip, float)  # back_slip[r, c]: P(move backwards)
        # Labeled configs (DeepGlobe): cell value = sum_k labels[r, c, k] * value of label k,
        # with label values from the `label_params` CSV (deepglobe/class_params.csv).
        if config.labels is not None:
            frac = np.asarray(config.labels, dtype=float)
            if frac.shape != (*self.shape, len(config.label_names or [])):
                raise ValueError(f"labels shape {frac.shape} != (height, width, len(label_names))")
            table = self._label_table()
            positive = {k: v for k, v in (table["label_rewards"] or {}).items() if float(v) > 0}
            if positive:
                raise ValueError(f"label rewards must be <= 0 (paper Assumption 5.1), got {positive}; "
                                 f"check label_rewards in the config and {self.config.label_params}")
            self.rewards = frac @ self._per_label(table["label_rewards"], "label_rewards")
            if table["label_side_slip"] is not None:
                self.side_slip = frac @ self._per_label(table["label_side_slip"], "label_side_slip")
            if table["label_back_slip"] is not None:
                self.back_slip = frac @ self._per_label(table["label_back_slip"], "label_back_slip")
        if not is_slippery:
            self.side_slip, self.back_slip = np.zeros(self.shape), np.zeros(self.shape)
        self.hazard = grid(config.hazard, bool)
        if config.labels is not None and config.hazard is None and table["label_hazard"] is not None:
            flags = self._per_label(table["label_hazard"], "label_hazard")
            self.hazard = frac @ flags >= config.hazard_thresh
            for name, rc in (("start", config.start), ("goal", config.goal)):
                if self.hazard[tuple(rc)]:
                    raise ValueError(f"{name} {tuple(rc)} is a hazard cell under the current label hazard flags; "
                                     "rebuild the config to pick a new one")
        self.blocked = grid(config.blocked, bool)
        self.fail_prob = grid(config.fail_prob, float)
        self.start_state = self.to_state(config.start)
        self.goal_state = self.to_state(config.goal)
        self.rewards[tuple(config.goal)] = 0.0  # absorbing goal

        has_fail = config.fail_prob is not None
        self.fail_state = self.n_cells if has_fail else None
        self.sink_state = self.n_cells + 1 if has_fail else None
        self.nS = self.n_cells + 2 * int(has_fail)
        self.nA = 4
        self._validate()

        self.action_space = spaces.Discrete(self.nA)
        self.observation_space = spaces.Discrete(self.nS)
        self.R = self._compute_rewards()
        self.P = self._compute_transitions()

        self.p_random = reset_prob  # prob. of resetting to a random safe cell (Q-learning)
        self.render_mode = render_mode
        self.s = None
        self.np_random = random_generator if random_generator is not None else np.random.default_rng(42)

    def _validate(self):
        cfg = self.config
        for name, (r, c) in (("start", cfg.start), ("goal", cfg.goal)):
            if not (0 <= r < self.height and 0 <= c < self.width) or self.blocked[r, c]:
                raise ValueError(f"{name} {(r, c)} is off-grid or blocked")
        if np.any(self.rewards > 0) or cfg.fail_reward > 0:
            raise ValueError("rewards must be <= 0 (paper Assumption 5.1; rollouts assume z >= 0)")
        for name, x in (("side_slip", self.side_slip), ("back_slip", self.back_slip), ("fail_prob", self.fail_prob)):
            if np.any((x < 0) | (x > 1)):
                raise ValueError(f"{name} must lie in [0, 1]")
        if np.any(2 * self.side_slip + self.back_slip > 1 + 1e-12):
            raise ValueError("need 2 * side_slip + back_slip <= 1")

    def _label_table(self):
        """Per-label values: `label_params` CSV columns, overridden by any `label_*` block in the config."""
        table = {key: getattr(self.config, key) for key in LABEL_COLUMNS}
        if self.config.label_params:
            path = self.config.label_params
            path = path if os.path.isabs(path) else os.path.join(REPO, path)
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f, skipinitialspace=True))  # allows space-aligned columns
            for key, col in LABEL_COLUMNS.items():
                if table[key] is None and rows and col in rows[0]:
                    table[key] = {r["name"]: float(r[col]) for r in rows}
        return table

    def _per_label(self, values, name):
        """{label: value} -> array ordered like label_names."""
        missing = set(self.config.label_names) - set(values or {})
        if missing:
            raise ValueError(f"{name} lacks labels {sorted(missing)}")
        return np.array([float(values[n]) for n in self.config.label_names])

    def to_state(self, pos):
        return int(pos[0] * self.width + pos[1])

    def from_state(self, state):
        return divmod(state, self.width)

    def get_cliff_states(self):
        cells = [self.to_state(rc) for rc in np.argwhere(self.hazard)]
        return cells + ([self.fail_state] if self.fail_state is not None else [])

    def _move(self, r, c, m):
        nr, nc = r + MOVES[m][0], c + MOVES[m][1]
        if 0 <= nr < self.height and 0 <= nc < self.width and not self.blocked[nr, nc]:
            return self.to_state((nr, nc))
        return self.to_state((r, c))  # wall or obstacle: stay

    def _compute_rewards(self):
        R = np.zeros((self.nS, self.nA))
        R[: self.n_cells] = self.rewards.reshape(-1, 1)
        if self.fail_state is not None:
            R[self.fail_state] = self.config.fail_reward
        return R

    def _compute_transitions(self):
        """
        P[s, a, s'] = probability of reaching s' after action a in cell s.

        Each cell (r, c) uses its own slip probabilities, set in __init__:
            p_side = self.side_slip[r, c]   p_back = self.back_slip[r, c]
        Action a (0 UP, 1 RIGHT, 2 DOWN, 3 LEFT) then moves the agent
            in direction a                    with prob 1 - 2 * p_side - p_back
            90 degrees clockwise of a         with prob p_side
            opposite to a                     with prob p_back
            90 degrees counter-clockwise of a with prob p_side
        A move off the grid or into a blocked cell leaves the agent in place.
        With fail_prob set, all of the above is scaled by (1 - p_fail) and p_fail goes to FAIL.
        """
        P = np.zeros((self.nS, self.nA, self.nS))
        for s in range(self.n_cells):
            r, c = self.from_state(s)
            if s == self.goal_state or self.blocked[r, c]:
                P[s, :, s] = 1.0  # goal absorbing; blocked cells unreachable
                continue
            p_side = self.side_slip[r, c]
            p_back = self.back_slip[r, c]
            p_fail = self.fail_prob[r, c]
            neighbour = [self._move(r, c, d) for d in range(4)]  # cell reached going UP, RIGHT, DOWN, LEFT
            for a in range(self.nA):
                outcomes = (
                    (a, 1 - 2 * p_side - p_back),  # intended direction
                    ((a + 1) % 4, p_side),          # clockwise slip
                    ((a + 2) % 4, p_back),          # backwards slip
                    ((a + 3) % 4, p_side),          # counter-clockwise slip
                )
                for direction, prob in outcomes:
                    P[s, a, neighbour[direction]] += (1 - p_fail) * prob
                if p_fail > 0:
                    P[s, a, self.fail_state] += p_fail
        if self.fail_state is not None:
            P[self.fail_state, :, self.sink_state] = 1.0
            P[self.sink_state, :, self.sink_state] = 1.0
        return P

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.s = self.start_state
        if self.np_random.random() < self.p_random:
            cells = np.argwhere(~(self.hazard | self.blocked))
            self.s = self.to_state(cells[self.np_random.integers(len(cells))])
        return self.s, {}

    def step(self, action):
        # Same order and RNG use as CliffWalkEnv.step
        reward = self.R[self.s, action]
        next_state = categorical_sample(self.P[self.s, action], self.np_random)
        if self.s in (self.goal_state, self.sink_state):
            return self.s, reward, True, False, {}
        self.s = next_state
        return next_state, reward, False, False, {}

    def render(self):
        def sym(s):
            if s == self.s:
                return "x"
            if s in (self.start_state, self.goal_state):
                return "S" if s == self.start_state else "G"
            return "#" if self.blocked.flat[s] else "C" if self.hazard.flat[s] else "."
        return "\n".join(" ".join(sym(r * self.width + c) for c in range(self.width)) for r in range(self.height))
