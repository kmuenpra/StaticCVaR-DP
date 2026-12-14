import bisect
import numpy as np
from typing import Sequence, Tuple


def vectorized_map_z_to_index(z_grid, z_curr_raw_array, mode="ceil"):
    """
    Map raw z values to a discretized z-grid with vectorized operations.

    :param z_grid: 1D array of z grid values
    :param z_curr_raw_array: 2D array of shape (n_z, n_samples) of raw z values
    :param mode: 'floor' or 'ceil'
    :return: Tuple (z_next_values, z_next_indices), each with shape (n_z, n_samples).
    """
    z_dim = len(z_grid)

    # Handle boundary cases using vectorized operations
    z_clipped = np.clip(z_curr_raw_array, z_grid[0], z_grid[-1])

    original_shape = z_clipped.shape
    z_flat = z_clipped.flatten()

    # Get insertion indices for all values
    insertion_indices = np.searchsorted(z_grid, z_flat, side="right").reshape(original_shape)

    if mode == "floor":
        # For floor: take the index to the left (subtract 1, but clip to 0)
        z_next_indices = np.maximum(0, insertion_indices - 1)

        # Handle edge case where z_curr_raw == z_grid[0]
        at_left_boundary = (z_clipped == z_grid[0])
        z_next_indices = np.where(at_left_boundary, 0, z_next_indices)

    elif mode == "ceil":
        # For ceil: take the insertion index, but clip to max index
        z_next_indices = np.minimum(z_dim - 1, insertion_indices)

        # Handle edge case where z_curr_raw == z_grid[-1]
        at_right_boundary = (z_clipped == z_grid[-1])
        z_next_indices = np.where(at_right_boundary, z_dim - 1, z_next_indices)

    else:
        raise ValueError("Mode must be either 'floor' or 'ceil' ")

    # Get the actual z values
    z_next_values = z_grid[z_next_indices]

    return z_next_values, z_next_indices


def map_z_to_index(z_grid, z_curr_raw, mode="ceil"):
    """
    Map one raw z value to a point in the sorted grid.

    :param z_grid: Sorted 1D grid of z values.
    :param z_curr_raw: Raw z value to project.
    :param mode: Projection mode; "ceil" or "floor".
    :return: Tuple (projected_z_value, projected_z_index).
    """
    z_dim = len(z_grid)

    if z_curr_raw <= z_grid[0]:
        return z_grid[0], 0

    if z_curr_raw >= z_grid[-1]:
        return z_grid[-1], z_dim - 1

    if mode == "floor":
        idx = bisect.bisect_right(z_grid, z_curr_raw) - 1
        return z_grid[idx], idx

    elif mode == "ceil":
        idx = bisect.bisect_left(z_grid, z_curr_raw)
        return z_grid[idx], idx

    else:
        raise ValueError("Mode must be either 'floor' or 'ceil' ")


def candidate_z_indices_for_outer_opt(
    z_grid: np.ndarray, reward_max: float | None = None
) -> np.ndarray:
    """
    Return candidate z indices for CVaR outer maximization.

    :param z_grid: Discretized budget grid.
    :param reward_max: Optional maximum reward used to select sign convention.
    :return: Candidate z indices for the outer objective search.
    """
    if reward_max is not None and float(reward_max) > 0.0:
        candidate_idx = np.where(z_grid <= 0.0)[0]
    else:
        candidate_idx = np.where(z_grid >= 0.0)[0]

    if candidate_idx.size == 0:
        candidate_idx = np.arange(len(z_grid), dtype=int)
    return candidate_idx


def outer_objective_values(
    q_value: np.ndarray,
    init_state: int,
    alpha: float,
    z_grid: np.ndarray,
    horizon: int | None = None,
    *,
    reward_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the static CVaR outer objective for all candidate z values.

    :param q_value: Augmented-state Q-function array.
    :param init_state: Initial environment state index.
    :param alpha: Risk level in [0, 1).
    :param z_grid: Discretized budget grid.
    :param horizon: Optional finite horizon index convention for Q-value layout.
    :param reward_max: Optional maximum reward used to select sign convention.
    :return: Tuple (candidate_idx, fvals) over the searched z-domain.
    """
    if not (0.0 <= float(alpha) < 1.0):
        raise ValueError("alpha must satisfy 0 <= alpha < 1 for outer optimization")

    candidate_idx = candidate_z_indices_for_outer_opt(z_grid, reward_max=reward_max)
    z_candidates = z_grid[candidate_idx]

    if horizon is None:
        q_best = np.max(q_value[candidate_idx, init_state, :], axis=-1)
    else:
        q_best = np.max(q_value[0, candidate_idx, init_state, :], axis=-1)

    scale = 1.0 / (1.0 - alpha)
    fvals = -z_candidates + scale * (np.minimum(0.0, z_candidates) + q_best)
    return candidate_idx, fvals


def optimize_outer_objective(
    q_value: np.ndarray,
    init_state: int,
    alpha: float,
    z_grid: np.ndarray,
    horizon: int | None = None,
    *,
    reward_max: float | None = None,
    tie_break: str = "first",
) -> tuple[float, int, float]:
    """
    Optimize the static CVaR outer objective over candidate z values.

    :param q_value: Augmented-state Q-function array.
    :param init_state: Initial environment state index.
    :param alpha: Risk level in [0, 1).
    :param z_grid: Discretized budget grid.
    :param horizon: Optional finite horizon index convention for Q-value layout.
    :param reward_max: Optional maximum reward used to select sign convention.
    :param tie_break: Tie policy among maxima ("first" or "last").
    :return: Tuple (optimal_z, optimal_z_index, objective_value_at_optimum).
    """
    candidate_idx, fvals = outer_objective_values(
        q_value,
        init_state,
        alpha,
        z_grid,
        horizon=horizon,
        reward_max=reward_max,
    )
    fval_max = float(np.max(fvals))
    max_positions = np.flatnonzero(fvals == fval_max)

    if tie_break == "last":
        best_pos = int(max_positions[-1])
    elif tie_break == "first":
        best_pos = int(max_positions[0])
    else:
        raise ValueError("tie_break must be either 'first' or 'last'")

    z_opt_idx = int(candidate_idx[best_pos])
    z_opt = float(z_grid[z_opt_idx])
    return z_opt, z_opt_idx, fval_max


def sweep_outer_opt_over_alphas(
    q_value: np.ndarray,
    init_state: int,
    alphas: Sequence[float],
    z_grid: np.ndarray,
    horizon: int | None = None,
    *,
    reward_max: float | None = None,
    tie_break: str = "last",
) -> dict[str, list]:
    """
    Sweep outer optimization over multiple risk levels.

    :param q_value: Augmented-state Q-function array.
    :param init_state: Initial environment state index.
    :param alphas: Sequence of risk levels.
    :param z_grid: Discretized budget grid.
    :param horizon: Optional finite horizon index convention for Q-value layout.
    :param reward_max: Optional maximum reward used to select sign convention.
    :param tie_break: Tie policy among maxima ("first" or "last").
    :return: Dict with keys "z_alpha", "z_alpha_idx", "z_fvals", and "max_fvals".
    """
    z_alpha: list[float] = []
    z_alpha_idx: list[int] = []
    z_fvals: list[np.ndarray] = []
    max_fvals: list[float] = []

    for alpha in alphas:
        _, fvals = outer_objective_values(
            q_value,
            init_state,
            float(alpha),
            z_grid,
            horizon=horizon,
            reward_max=reward_max,
        )
        z_opt, z_opt_idx, fvals_max = optimize_outer_objective(
            q_value,
            init_state,
            float(alpha),
            z_grid,
            horizon=horizon,
            reward_max=reward_max,
            tie_break=tie_break,
        )
        z_alpha.append(z_opt)
        z_alpha_idx.append(z_opt_idx)
        z_fvals.append(fvals)
        max_fvals.append(fvals_max)

    return {
        "z_alpha": z_alpha,
        "z_alpha_idx": z_alpha_idx,
        "z_fvals": z_fvals,
        "max_fvals": max_fvals,
    }


def cvar_value_map(
    q_value: np.ndarray,
    alpha: float,
    z_grid: np.ndarray,
    *,
    reward_max: float | None = None,
) -> np.ndarray:
    """
    CVaR of the return when starting from each state: the outer objective maximized over z, per state.

    :param q_value: Augmented-state Q-function, shape (z_dim, nS, nA).
    :param alpha: Risk level in [0, 1) (code convention).
    :param z_grid: Discretized budget grid.
    :param reward_max: Optional maximum reward used to select the z search domain.
    :return: Array of shape (nS,).
    """
    return cvar_state_maps(q_value, alpha, z_grid, reward_max=reward_max)["value"]


def cvar_state_maps(
    q_value: np.ndarray,
    alpha: float,
    z_grid: np.ndarray,
    *,
    reward_max: float | None = None,
) -> dict:
    """
    Per-state outer optimization, treating each state s as the start state.

    For every s: z*(s) = argmax_z {-z + (min(0, z) + max_a Q[z, s, a]) / (1 - alpha)} (first maximizer,
    as in outer_opt), the CVaR value at z*(s), and the greedy action and its Q-value at budget z*(s).

    :param q_value: Augmented-state Q-function, shape (z_dim, nS, nA).
    :param alpha: Risk level in [0, 1) (code convention).
    :param z_grid: Discretized budget grid.
    :param reward_max: Optional maximum reward used to select the z search domain.
    :return: Dict of arrays of shape (nS,): z_idx, z, value (CVaR), q (max_a Q at z*), action (argmax_a).
    """
    n_states = q_value.shape[1]
    z_idx = np.empty(n_states, dtype=int)
    value = np.empty(n_states)
    for s in range(n_states):
        cand, fvals = outer_objective_values(q_value, s, alpha, z_grid, reward_max=reward_max)
        k = int(np.argmax(fvals))
        z_idx[s], value[s] = cand[k], fvals[k]
    q_at_z = q_value[z_idx, np.arange(n_states), :]  # (nS, nA)
    return {"z_idx": z_idx, "z": z_grid[z_idx], "value": value,
            "q": q_at_z.max(axis=-1), "action": q_at_z.argmax(axis=-1)}


def trip_metrics(eps: dict, tail: float, *, n_boot: int = 300, seed: int = 0) -> dict:
    """
    Policy-performance metrics over simulated trips (output of simulate_policy).

    Per trip i: discounted return R_i, reached goal g_i, entered a hazard (water) h_i, and steps to the
    goal tau_i (the episode length, since episodes stop at the goal). Over N trips, with returns sorted
    ascending, the empirical CVaR is the mean of the ceil(tail * N) lowest returns; its 95% interval is the
    2.5th-97.5th percentile of that estimate over n_boot bootstrap resamples of the trips.

    :param eps: Episode statistics from simulate_policy.
    :param tail: Tail mass, the paper's alpha (1 = mean return); code alpha = 1 - tail.
    :param n_boot: Bootstrap resamples for the CVaR interval.
    :param seed: Seed for the bootstrap resampling (separate from the rollout RNG).
    :return: Dict of scalar metrics.
    """
    returns = np.asarray(eps["eps_return"], dtype=float)
    reached = np.asarray(eps["eps_goal_reached"], dtype=bool)
    water = np.asarray(eps["eps_cliff_falls"]) > 0
    steps = np.asarray(eps["eps_length"], dtype=float)
    n = returns.size
    m = int(np.ceil(tail * n))

    def cvar(x):  # mean of the m lowest returns, along the last axis
        return np.sort(x, axis=-1)[..., :m].mean(axis=-1)

    boot = cvar(returns[np.random.default_rng(seed).integers(n, size=(n_boot, n))])
    return {
        "n_trips": n,
        "cvar": float(cvar(returns)),
        "cvar_lo": float(np.percentile(boot, 2.5)),
        "cvar_hi": float(np.percentile(boot, 97.5)),
        "mean_return": float(returns.mean()),
        "success_rate": float(reached.mean()),
        "water_rate": float(water.mean()),
        "mean_steps_to_goal": float(steps[reached].mean()) if reached.any() else float("nan"),
    }


def simulate_policy(
    env,
    policy: np.ndarray,
    z_opt_idx: int,
    z_grid: np.ndarray,
    gamma: float,
    horizon: int | None,
    z_mapping: str = "ceil",
    max_steps: int = 150,
    n_sim: int = 10_000,
    rng=None,
    record_paths: int = 0,
) -> dict:
    """
    Simulate trajectories using a given deterministic (risk-averse) policy.

    :param env: Environment with transition matrix, rewards, and start/goal states.
    :param policy: Deterministic policy indexed by z and state (or time, z, state).
    :param z_opt_idx: Index of the initial budget value in z_grid.
    :param z_grid: Discretized budget grid.
    :param gamma: Discount factor.
    :param horizon: Finite horizon length; None uses max_steps.
    :param z_mapping: Projection mode when mapping raw z back to z_grid.
    :param max_steps: Step limit per episode when horizon is None; an episode ends earlier at the goal.
    :param n_sim: Number of simulated episodes.
    :param rng: Optional numpy random generator.
    :param record_paths: Number of episodes (the first ones) whose visited-state sequence is kept.
    :return: Dict of episodic statistics arrays for returns, lengths (steps until the goal or the
        step limit), and cliff metrics, plus "state_visits" (mean visits per episode to each state)
        and "paths" (list of state-index arrays, start to goal or to the step limit).
        Episodes stop at the goal: it is absorbing with reward 0, so later steps add nothing.
    """
    if rng is None:
        rng = np.random.default_rng()

    trajectory_length = int(horizon) if horizon is not None else int(max_steps)

    P = env.P  # shape (s_dim, a_dim, s_dim)
    R = env.R  # shape (s_dim, a_dim)
    s_dim = P.shape[0]
    # CliffWalk-specific metric (optional).
    # If the env doesn't define cliff states, we just don't count them.
    cliff_states = set(env.get_cliff_states()) if hasattr(env, "get_cliff_states") else set()

    episode_returns = np.zeros(int(n_sim), dtype=float)
    eps_length = np.zeros(int(n_sim), dtype=int)
    cliff_falls = np.zeros(int(n_sim), dtype=int)
    discounted_cliff_falls = np.zeros(int(n_sim), dtype=float)
    goal_reached = np.zeros(int(n_sim), dtype=bool)
    state_visits = np.zeros(s_dim, dtype=float)
    paths: list[np.ndarray] = []

    positive_z_indx = np.where(z_grid > 0.0)[0]
    pos_z_grid = z_grid[positive_z_indx]
    min_pos_idx = positive_z_indx[0]

    for k in range(int(n_sim)):
        s = int(env.start_state)
        z_id = int(z_opt_idx)
        z_raw = float(z_grid[z_opt_idx])
        total_return = 0.0
        path = [s] if k < int(record_paths) else None
        state_visits[s] += 1

        for t in range(trajectory_length):
            if s == int(env.goal_state):  # absorbing, reward 0: the episode is over
                goal_reached[k] = True
                break
            if horizon is None:
                a = int(policy[z_id, s])
            else:
                # Support both shapes:
                # - (horizon, s_dim)
                # - (horizon, z_dim, s_dim)  (when policy derived from Q[t,z,s,a])
                if getattr(policy, "ndim", 0) == 2:
                    a = int(policy[t, s])
                else:
                    a = int(policy[t, z_id, s])
            r_aug = float(R[s, a])
            total_return += (gamma ** t) * r_aug
            eps_length[k] += 1

            # Sample next state from categorical distribution
            s = int(rng.choice(s_dim, p=P[s, a]))

            # Update augmented state and map to z-grid
            z_raw = (z_raw + r_aug) / gamma
            _, pos_z_id = map_z_to_index(pos_z_grid, z_raw, mode=z_mapping)
            z_id = pos_z_id + min_pos_idx

            # Navigation record (no extra RNG draws, so returns are unchanged).
            state_visits[s] += 1
            if path is not None:
                path.append(s)

            if s == int(env.goal_state):
                goal_reached[k] = True
            elif s in cliff_states:
                cliff_falls[k] += 1
                discounted_cliff_falls[k] += gamma ** t

        episode_returns[k] = total_return
        if path is not None:
            paths.append(np.asarray(path, dtype=int))

    return {
        "eps_return": episode_returns,
        "eps_length": eps_length,
        "eps_cliff_falls": cliff_falls,
        "eps_discounted_cliff_falls": discounted_cliff_falls,
        "eps_goal_reached": goal_reached,
        "state_visits": state_visits / max(1, int(n_sim)),
        "paths": paths,
    }


def empirical_eval_stats(alphas: list[float], rollouts: list[dict]) -> dict:
    """
    Compute basic return statistics + empirical CVaR for each alpha from collected rollouts.

    :param alphas: Risk levels corresponding to entries in rollouts.
    :param rollouts: List of rollout-stat dictionaries keyed by episode metrics.
    :return: Dict with min/max/mean/std and empirical CVaR statistics across alphas.
    """
    assert float(alphas[0]) == 0.0, "The first risk-level is assumed to be risk-neutral"
    return_min, return_max, return_mean, return_std = [], [], [], []
    return_emp_cvar, return_emp_risk_neutral = [], []

    n_episodes = rollouts[0]["eps_return"].shape[0]
    ep_risk_neutral_returns = rollouts[0]["eps_return"]
    ps = (1 / n_episodes) * np.ones(n_episodes)

    for i, a in enumerate(alphas):
        ep_cvar_returns = rollouts[i]["eps_return"]
        return_min.append(float(np.min(ep_cvar_returns)))
        return_max.append(float(np.max(ep_cvar_returns)))
        return_mean.append(float(np.mean(ep_cvar_returns)))
        return_std.append(float(np.std(ep_cvar_returns)))

        emp_cvar_rs = -empirical_cvar(-ep_cvar_returns, ps, float(a))
        emp_cvar_rn = -empirical_cvar(-ep_risk_neutral_returns, ps, float(a))

        return_emp_cvar.append(float(emp_cvar_rs))
        return_emp_risk_neutral.append(float(emp_cvar_rn))

    return {
        "return_min": return_min,
        "return_max": return_max,
        "return_mean": return_mean,
        "return_std": return_std,
        "return_emp_cvar": return_emp_cvar,
        "return_emp_rn": return_emp_risk_neutral,
    }


def parse_empirical_results(
    *,
    alphas,
    all_alpha_episodes,
    n_bins: int,
    fig_dir: str | None = None,
    fig_prefix: str = "",
) -> dict:
    """
    Compute summary statistics and render standard empirical plots.

    :param alphas: Risk levels corresponding to evaluated policies.
    :param all_alpha_episodes: Episode-stat dictionaries for each risk level.
    :param n_bins: Histogram/binning resolution parameter for downstream plotting.
    :param fig_dir: Optional directory where the figures are also saved as PNG.
    :param fig_prefix: File-name prefix for saved figures (e.g. "vi_").
    :return: Dictionary of rollout summary statistics.
    """

    from common.plotting import plot_empirical_results

    rollout_statistics = empirical_eval_stats(alphas, all_alpha_episodes)

    plot_empirical_results(
        alphas=alphas,
        all_alpha_episodes=all_alpha_episodes,
        rollout_statistics=rollout_statistics,
        fig_dir=fig_dir,
        fig_prefix=fig_prefix,
    )

    return rollout_statistics


def empirical_cvar(hs, ps, alpha):
    """
    Compute empirical CVaR from discrete loss scenarios.

    :param hs: Loss samples.
    :param ps: Probabilities associated with each loss sample.
    :param alpha: Protection level.
    :return: Empirical CVaR at level alpha.
    """
    if alpha == 1.0:  # Worst case
        y = np.max(hs[np.where(ps > 0.0)])
        return y

    delta = 1.0 - alpha

    sort_idx = np.argsort(-hs)
    hs = hs[sort_idx]
    ps = ps[sort_idx]

    cum_ps = np.cumsum(ps)
    cum_ps[-1] = 1.0

    var_idx = np.where(cum_ps < delta)[0]
    if var_idx.size == 0:
        var_idx = 0
    else:
        var_idx = np.max(var_idx) + 1   # todo: do we need +1 ?

    ps[var_idx + 1:] = 0.0

    if var_idx == 0:
        ps[var_idx] = delta
    else:
        ps[var_idx] = delta - cum_ps[var_idx - 1]

    y = np.dot(ps, hs)/delta
    return y
