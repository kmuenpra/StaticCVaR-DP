"""
Tabular online Q-learning for static CVaR in the augmented MDP.
"""

import numpy as np
from common.utils import vectorized_map_z_to_index


class QLearning:
    """
    Implements q-learning algorithm in AugmentedMDP for static cvar
    using an epsilon-greedy policy, for infinite horizon setting.

    If learning_rate is None, the update uses:
        beta(s, a) = init_beta / (1 + lr_decay * N(s, a))
    """
    def __init__(self, env, z_dim, gamma, random_generator, init_beta=1.0,
                 epsilon_start=1.0, epsilon_end=0.1, epsilon_decay=1e8,
                 learning_rate=None, min_learning_rate=1e-4, lr_decay=0.2, z_mapping='floor',
                 z_min=-110, z_max=110):
        """
        Initialize the tabular Q-learning agent for the augmented CVaR MDP.

        :param env: Gymnasium environment instance.
        :param z_dim: Number of discretization points in the budget grid.
        :param gamma: Discount factor.
        :param random_generator: Numpy random generator for sampling.
        :param init_beta: Initial adaptive learning-rate value.
        :param epsilon_start: Initial epsilon value for epsilon-greedy exploration.
        :param epsilon_end: Final epsilon value after decay.
        :param epsilon_decay: Linear decay horizon for epsilon scheduling.
        :param learning_rate: Fixed learning rate override; when None, use adaptive schedule.
        :param min_learning_rate: Minimum learning-rate floor.
        :param lr_decay: Decay factor for adaptive learning rate.
        :param z_mapping: Projection mode onto the z-grid ("floor" or "ceil").
        :param z_min: Minimum budget value in the grid.
        :param z_max: Maximum budget value in the grid.
        :return: None.
        """
        self.env = env
        self.base_env = env.unwrapped  # unwrap the TimeLimit wrapper

        self.gamma = gamma

        self.z_dim = z_dim
        self.z_mapping = z_mapping
        self.z_grid = np.linspace(z_min, z_max, z_dim)

        # Learning rate for TD update
        self.init_beta = init_beta  # initial learning-rate
        self.exp_lr_decay = 1.0    # 0.99
        self.learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.lr_decay = lr_decay

        # Exploration control in e-greedy policy
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.Q = np.zeros((self.z_dim, self.base_env.nS, self.base_env.nA), dtype=float)
        self.q_prev = np.zeros_like(self.Q, dtype=float)
        # Use (s,a) visitation count to control exploration
        self.N = np.zeros((self.base_env.nS, self.base_env.nA), dtype=int)

        self.global_step = 0
        self.curr_state, _ = env.reset()
        self.rng_instance = random_generator
        # Randomly initialize budget
        self.curr_aug_state = self.rng_instance.choice(self.z_grid)

    def get_curr_state(self):
        """
        Return the current environment state index tracked by the agent.

        :return: Current discrete state index.
        """
        return self.curr_state

    def set_curr_state(self, curr_state):
        """
        Set the agent's tracked environment state.

        :param curr_state: Discrete state index in the environment.
        :return: None.
        """
        assert curr_state in np.arange(self.base_env.nS, dtype=int), "Env state not valid"
        self.curr_state = curr_state

    def get_curr_aug_state(self):
        """
        Return the current augmented budget state value.

        :return: Current z value on the budget grid.
        """
        return self.curr_aug_state

    def set_curr_aug_state(self, curr_aug_state):
        """
        Set the current augmented budget state value.

        :param curr_aug_state: Budget value that must belong to the z-grid.
        :return: None.
        """
        assert curr_aug_state in self.z_grid, "Augmented state not valid"
        self.curr_aug_state = curr_aug_state

    def get_z_index(self, z):
        """
        Map a budget value to its insertion index in the z-grid.

        :param z: Budget value to locate.
        :return: Integer insertion index in the z-grid.
        """
        idx = np.searchsorted(self.z_grid, z)
        return idx

    def get_learning_rate(self, st, at):
        """
        Compute the learning rate for the current state-action update.

        :param st: Current discrete state index.
        :param at: Current action index.
        :return: Learning-rate scalar for the TD update.
        """
        if self.learning_rate is None:
            n = self.N[st, at]
            beta = self.init_beta / (1.0 + (self.lr_decay * n))
            return max(beta, self.min_learning_rate)
        else:
            return max(self.learning_rate, self.min_learning_rate)

    def get_action(self, zt, st):
        """
        Select an action with epsilon-greedy exploration in augmented state space.

        :param zt: Current augmented budget value.
        :param st: Current environment state index.
        :return: Selected action index.
        """
        sample = self.rng_instance.random()

        # Linear decay epsilon
        epsilon_linear = (self.epsilon_start - self.epsilon_end) * (self.global_step / self.epsilon_decay)
        eps_threshold = max(self.epsilon_end, self.epsilon_start - epsilon_linear)

        if self.global_step < 10_000 or sample < eps_threshold:
            # Random action for first 10k steps, then greedy action with prob. (1-epsilon)
            return self.rng_instance.choice(self.base_env.nA)
        else:
            # Greedy action
            zt_idx = self.get_z_index(zt)
            return int(np.argmax(self.Q[zt_idx, st, :], axis=-1))

    def get_td_error(self, zt, st, at, rt, sn, done):
        """
        Compute TD errors across all discretized budget states for one transition.

        :param zt: Current augmented budget value.
        :param st: Current environment state index.
        :param at: Action index applied at the current state.
        :param rt: Observed reward.
        :param sn: Next environment state index.
        :param done: Episode termination flag (currently unused in target update).
        :return: TD-error vector with one entry per z-grid value.
        """
        assert self.base_env.R[st, at] == rt, "There is an issue with reward indexing"

        # Update augmented state
        reward = np.ones_like(self.z_grid) * self.base_env.R[st, at]

        z_next_raws = (self.z_grid + reward) / self.gamma  # Shape: (z_dim, 1)

        # Map continuous z values to z-grid
        z_nexts, z_next_indices = vectorized_map_z_to_index(
            self.z_grid,
            z_next_raws.reshape(-1, 1),
            mode=self.z_mapping,
        )  # Shapes: (z_dim, 1)

        # TD update for all z values in the discretized budget grid.
        bootstrap_values = self.gamma * (np.max(self.Q[z_next_indices.squeeze(), sn, :], axis=-1))
        target = np.minimum(0.0, (self.z_grid + reward)) - np.minimum(0.0, self.z_grid) + bootstrap_values
        td_errors = target - self.Q[:, st, at]

        # Update current state and augmented state
        self.curr_state = sn
        zt_idx = np.where(self.z_grid == zt)[0][0]
        self.curr_aug_state = z_nexts[zt_idx]
        return td_errors

    def step(self):
        """
        Execute one online Q-learning update step.

        :return: True if the environment reached a terminal state, otherwise False.
        """
        self.global_step += 1

        st = self.curr_state
        zt = self.curr_aug_state

        # Choose action
        at = self.get_action(zt, st)

        # Take step in the environment
        next_state, reward, terminated, truncated, info = self.env.step(at)
        # Only record true termination (timeouts are artificial terminations)
        done = terminated

        # Adaptive learning rate
        beta_zsa = self.get_learning_rate(st, at)

        # Bellman Update
        td_errors = self.get_td_error(zt, st, at, reward, next_state, done)
        self.Q[:, st, at] += beta_zsa * td_errors

        # Update state-action occupancy count
        self.N[st, at] += 1

        return done

