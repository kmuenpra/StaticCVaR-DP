"""
Adapted from Gymnasium Cliff Walking env.
https://gymnasium.farama.org/environments/toy_text/cliff_walking/
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

POSITION_MAPPING = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


def categorical_sample(prob_n, np_random: np.random.Generator):
    """
    Sample an index from a categorical distribution.

    :param prob_n: Probability vector over classes.
    :param np_random: Numpy random generator used for sampling.
    :return: Sampled class index.
    """
    prob_n = np.asarray(prob_n)
    csprob_n = np.cumsum(prob_n)
    return int(np.argmax(csprob_n > np_random.random()))


class CliffWalkEnv(gym.Env):
    """
    Define the custom CliffWalk environment used in the CVaR experiments.

    :param render_mode: Optional render mode identifier.
    :param is_slippery: Whether stochastic slipping is enabled.
    :param perturbation: Slip perturbation magnitude.
    :param reset_prob: Probability of resetting to a random safe state.
    :param random_generator: Optional external numpy RNG instance.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, render_mode=None, is_slippery=True, perturbation=0.25,
                 reset_prob=0.0, random_generator=None):
        """
        Initialize environment state spaces, rewards, and transitions.

        :param render_mode: Optional render mode identifier.
        :param is_slippery: Whether stochastic slipping is enabled.
        :param perturbation: Slip perturbation magnitude.
        :param reset_prob: Probability of resetting to a random safe state.
        :param random_generator: Optional external numpy RNG instance.
        :return: None.
        """
        super().__init__()

        self.height, self.width = 4, 5
        self.shape = (self.height, self.width)
        self.nS = self.height * self.width
        self.nA = 4

        # Parameters
        self.is_slippery = is_slippery
        self.perturbation = perturbation
        self.p_random = reset_prob

        # Start & goal
        self.start_state = self.to_state((self.height - 1, 0))
        self.goal_state = self.to_state((self.height - 1, self.width - 1))

        # Cliff setup
        self._cliff = np.zeros(self.shape, dtype=bool)
        self._cliff[self.height - 2, 1:-1] = True
        self.step_reward = -1
        self.cliff_reward = -10
        self.goal_reward = 0

        # Action/observation spaces
        self.action_space = spaces.Discrete(self.nA)
        self.observation_space = spaces.Discrete(self.nS)

        # Precompute reward matrix and transition kernel
        self.R = self._compute_rewards()
        self.P = self._compute_transitions()

        # Internal state
        self.s = None
        self.render_mode = render_mode

        if random_generator is not None:
            self.np_random = random_generator
        else:
            self.used_seed = 42
            self.np_random = np.random.default_rng(self.used_seed)

    def get_cliff_states(self):
        """
        Return all cliff states in flattened state-index form.

        :return: List of integer state indices corresponding to cliff cells.
        """
        cliff_states = []
        cliff_idx = np.where(self._cliff)
        for i, j in zip(*cliff_idx):
            cliff_states.append(self.to_state((i, j)))
        return cliff_states

    def to_state(self, pos):
        """
        Convert a grid position tuple to a flattened state index.

        :param pos: Tuple of row and column coordinates.
        :return: Flattened integer state index.
        """
        return int(pos[0] * self.width + pos[1])

    def from_state(self, state):
        """
        Convert a flattened state index to grid coordinates.

        :param state: Flattened integer state index.
        :return: Tuple containing row and column.
        """
        return divmod(state, self.width)

    def _compute_rewards(self):
        """
        Build the reward matrix for all state-action pairs.

        :return: Reward matrix of shape (nS, nA).
        """
        R = self.step_reward * np.ones((self.nS, self.nA), dtype=float)
        R[self.goal_state, :] = self.goal_reward
        cliff_x, cliff_y = np.where(self._cliff)
        for i in range(len(cliff_x)):
            idx = self.to_state((cliff_x[i], cliff_y[i]))
            R[idx, :] = self.cliff_reward
        return R

    def _compute_transitions(self):
        """
        Precompute transition probabilities for every state-action pair.

        :return: Transition tensor P with shape (nS, nA, nS).
        """
        P = np.zeros((self.nS, self.nA, self.nS), dtype=float)
        for s in range(self.nS):
            for a in range(self.nA):
                P[s, a, :] = self._compute_transition_for_state(s, a)
        return P

    def _compute_transition_for_state(self, s, a, restartP=0.0):
        """
        Compute transition probabilities for one state-action pair.

        :param s: Current flattened state index.
        :param a: Action index.
        :param restartP: Probability mass assigned to the start state.
        :return: Probability vector over next states.
        """
        perturbP = self.perturbation
        probs = np.zeros(self.nS, dtype=float)

        # Goal absorbing
        if s == self.goal_state:
            probs[s] = 1.0
            return probs

        r, c = self.from_state(s)

        # Compute next states for Up, Right, Down, Left
        moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        next_states = []
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                ns = self.to_state((nr, nc))
            else:
                ns = s  # project back if out of bounds
            next_states.append(ns)

        ps = [1.0, 0.0, 0.0]
        # MATLAB slip probabilities: [0.75, 0.11, 0.028]
        if self.is_slippery:
            ps = [1 - perturbP, 4 * perturbP / 9, perturbP / 9]

        # UP = 0  # RIGHT = 1  # DOWN = 2  # LEFT = 3

        if a == 0:  # Up
            probs_list = [ps[0], ps[1], ps[2], ps[1]]
        elif a == 1:  # Right
            probs_list = [ps[1], ps[0], ps[1], ps[2]]
        elif a == 2:  # Down
            probs_list = [ps[2], ps[1], ps[0], ps[1]]
        elif a == 3:  # Left
            probs_list = [ps[1], ps[2], ps[1], ps[0]]
        else:
            raise ValueError("Invalid action (# UP = 0  # RIGHT = 1  # DOWN = 2  # LEFT = 3)")

        # Add transition probs
        for ns, p in zip(next_states, probs_list):
            probs[ns] += (1 - restartP) * p

        # Restart probability to start state
        probs[self.start_state] += restartP

        return probs

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment to a start or random safe state.

        :param seed: Optional seed passed through Gymnasium reset.
        :param options: Optional reset options.
        :return: Tuple of initial state and info dictionary.
        """
        super().reset(seed=seed)
        self.s = self.start_state
        if self.np_random.random() < self.p_random:   # Random initial state (for q-learning)
            # All valid (non-cliff) states
            safe_mask = ~self._cliff
            safe_positions = np.argwhere(safe_mask)

            # Pick one uniformly at random
            row, col = safe_positions[self.np_random.integers(len(safe_positions))]
            self.s = self.to_state((row, col))
        else:
            self.s = self.start_state
        return self.s, {}

    def step(self, action):
        """
        Advance one environment step using the current internal state.

        :param action: Action index to apply.
        :return: Tuple (next_state, reward, terminated, truncated, info).
        """
        reward = self.R[self.s, action]
        next_state = categorical_sample(self.P[self.s, action], self.np_random)
        truncated = False  # Let TimeLimit wrapper handle truncation flag
        terminated = self.s == self.goal_state

        if terminated:
            next_state = self.s  # Absorbing state with zero reward
            return next_state, reward, terminated, truncated, {}

        self.s = next_state
        return next_state, reward, terminated, truncated, {}

    def render(self):
        """
        Render the grid as an ANSI-style string.

        :return: Multi-line string representing the current grid.
        """
        outfile = []
        for r in range(self.height):
            row = ""
            for c in range(self.width):
                s = self.to_state((r, c))
                if s == self.s:
                    row += "x "
                elif s == self.start_state:
                    row += "S "
                elif s == self.goal_state:
                    row += "G "
                elif self._cliff[r, c]:
                    row += "C "
                else:
                    row += ". "
            outfile.append(row.strip())
        return "\n".join(outfile)

