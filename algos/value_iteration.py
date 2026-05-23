import numpy as np
from common.utils import map_z_to_index, optimize_outer_objective


def outer_opt(q_value, init_state, alpha, z_grid, horizon=None, *,
              reward_max: float | None = None):
    """
    Optimize the outer CVaR objective over the initial budget grid.

    :param q_value: Augmented-state Q-function array.
    :param init_state: Initial environment state index.
    :param alpha: Risk level in [0, 1).
    :param z_grid: Discretized budget grid.
    :param horizon: Optional finite horizon index convention for Q-value layout.
    :param reward_max: Optional maximum reward for selecting the search domain sign.
    :return: Tuple (optimal_z, optimal_z_index, objective_value_at_optimum).
    """
    return optimize_outer_objective(
        q_value,
        init_state,
        alpha,
        z_grid,
        horizon=horizon,
        reward_max=reward_max,
        tie_break="first",
    )


def infinite_horizon_static_cvar_value_iteration(
    env, z_grid, alpha, gamma, threshold=1e-4, *, z_mapping: str = "floor"
):
    """
    Run value iteration for static CVaR in an augmented infinite-horizon MDP.

    :param env: Gymnasium environment instance.
    :param z_grid: Discretized budget grid.
    :param alpha: Risk level in [0, 1).
    :param gamma: Discount factor in (0, 1).
    :param threshold: Convergence tolerance for Q-value updates.
    :param z_mapping: Projection mode onto the z-grid ("floor" or "ceil").
    :return: Tuple (q_value, cvar_estimate, optimal_z_index).
    """
    if gamma <= 0.0 or gamma >= 1.0:
        raise Exception("Input a valid discount between (0, 1)!")
    env = env.unwrapped
    P = env.P
    R = env.R
    init_state = env.start_state
    z_dim = z_grid.shape[0]
    s_dim, a_dim = env.nS, env.nA

    # Initialize Q-value function
    q_value = np.zeros((z_dim, s_dim, a_dim))

    diff = 1e3
    while diff > threshold:
        q_prev = np.copy(q_value)
        for z_idx in range(z_dim):
            for st in range(s_dim):
                for at in range(a_dim):
                    # Current budget level
                    zt = z_grid[z_idx]

                    # Note: R is not stochastic in cliff; only one possible z_next
                    z_next_raw = (zt + R[st, at])/gamma  # Update augmented state

                    # Map continuous z value to grid
                    z_next, z_next_index = map_z_to_index(z_grid, z_next_raw, mode=z_mapping)

                    # Value function update based on all possible next states
                    value_next = 0.0
                    trans_prob = P[st, at, :]
                    for sn in np.nonzero(trans_prob)[0]:
                        value_next += P[st, at, sn] * np.max(q_value[z_next_index, sn, :], axis=-1)

                    # Update Q-value function
                    q_value[z_idx, st, at] = gamma * value_next + min(0.0, R[st, at] + zt) - min(0.0, zt)

        # Check if converged
        diff = np.max(np.abs(q_value - q_prev))
        print("Diff: ", diff)

    # Outer optimization over z to find optimal budget
    z_opt, z_opt_index, cvar_est = outer_opt(
        q_value,
        init_state,
        alpha,
        z_grid,
        reward_max=float(np.max(R)),
    )

    # Compute CVaR for given risk-level
    var_est = -z_opt
    print("Estimated CVaR and VaR: ", alpha, cvar_est, var_est)

    return q_value, cvar_est, z_opt_index
