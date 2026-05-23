"""
CVaR Value Iteration Script
"""

import argparse
import numpy as np
import gymnasium as gym
from typing import Any
import environments
from common.plotting import plot_z_vs_alpha
from common.utils import simulate_policy, parse_empirical_results
from algos.value_iteration import infinite_horizon_static_cvar_value_iteration
from configs.config import default_vi_config


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser for the value-iteration experiment.

    :return: Configured argument parser for runtime hyperparameter overrides.
    """
    parser = argparse.ArgumentParser(description="Run static CVaR value iteration on CliffWalk.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-mapping", type=str, choices=["ceil", "floor"], default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    return parser


def main() -> None:
    """
    Run static CVaR value iteration and empirical evaluation on CliffWalk.

    :return: None
    """
    cfg = default_vi_config()
    args = build_parser().parse_args()
    if args.seed is not None:
        cfg.common.seed = args.seed
    if args.gamma is not None:
        cfg.common.gamma = args.gamma
    if args.z_dim is not None:
        cfg.common.z_dim = args.z_dim
    if args.z_min is not None:
        cfg.common.z_min = args.z_min
    if args.z_max is not None:
        cfg.common.z_max = args.z_max
    if args.z_mapping is not None:
        cfg.common.z_mapping = args.z_mapping
    if args.alpha is not None:
        cfg.algo.alpha = args.alpha
    if args.num_simulations is not None:
        cfg.common.num_simulations = args.num_simulations
    if args.max_steps is not None:
        cfg.common.max_steps = args.max_steps

    np.random.seed(cfg.common.seed)
    rng = np.random.default_rng(cfg.common.seed)
    kwargs: dict[str, Any] = {
        "random_generator": rng,
        "is_slippery": cfg.env.is_slippery,
    }

    # Create gym env
    env = gym.make(cfg.env.env_name, **kwargs)

    z_grid = np.linspace(cfg.common.z_min, cfg.common.z_max, cfg.common.z_dim)
    alphas = cfg.common.alphas

    # Compute value function
    cvar_q_value, cvar_est, z_opt_index = infinite_horizon_static_cvar_value_iteration(
        env, z_grid, cfg.algo.alpha, cfg.common.gamma, z_mapping=cfg.common.z_mapping)

    # Plot optimal budget values corresponding to each risk level
    init_state = env.unwrapped.start_state
    z_alpha, z_alpha_idx, z_fvals, max_fvals = plot_z_vs_alpha(
        z_grid,
        cvar_q_value,
        init_state,
        alphas=alphas,
        horizon=cfg.common.horizon,
        reward_max=float(np.max(env.unwrapped.R)),
    )

    # Compute greedy augmented policy from q_values, collect rollouts for each alpha.
    augmented_policy = np.argmax(cvar_q_value, axis=-1)

    all_alpha_eps = []
    for i, _a in enumerate(alphas):
        z_opt_indx = int(z_alpha_idx[i])
        eps_stats = simulate_policy(
                env.unwrapped,
                augmented_policy,
                z_opt_indx,
                z_grid,
                cfg.common.gamma,
                cfg.common.horizon,
                z_mapping=cfg.common.z_mapping,
                max_steps=cfg.common.max_steps,
                n_sim=cfg.common.num_simulations,
                rng=rng,
            )
        all_alpha_eps.append(eps_stats)

    # Plot return distribution and numerical cvar performance
    parse_empirical_results(
        alphas=alphas,
        all_alpha_episodes=all_alpha_eps,
        n_bins=cfg.common.z_dim
    )


if __name__ == "__main__":
    main()
