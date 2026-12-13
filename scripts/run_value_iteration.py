"""
CVaR Value Iteration Script
"""

import argparse
import os
import numpy as np
import gymnasium as gym
from typing import Any
import environments
from environments.grid import deepglobe_config
from common.plotting import plot_z_vs_alpha, plot_grid_navigation, resolve_fig_dir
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
    parser.add_argument("--tol", type=float, default=None,
                        help="Stop when a sweep changes no Q-value by more than this (default 1e-4).")
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--fig-dir", type=str, default=None,
                        help="Also save every figure as PNG in figures/<FIG_DIR> (e.g. smoke_vi or figures/smoke_vi).")
    parser.add_argument("--trajectory-alphas", type=float, nargs="+", default=None,
                        help="Risk levels (subset of the alpha sweep) shown on the grid-trajectory figure.")
    parser.add_argument("--tile", type=str, default=None,
                        help="DeepGlobe tile id (e.g. 533952 or 533952_24x24); uses its grid config and, "
                             "without --fig-dir, saves figures to figures/deepglobe_<id>_<H>x<W>/vi.")
    parser.add_argument("--grid-config", type=str, default=None,
                        help="GridEnv JSON config (e.g. environments/grid_configs/cliffwalk.json).")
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
    if args.tol is not None:
        cfg.algo.tol = args.tol
    if args.num_simulations is not None:
        cfg.common.num_simulations = args.num_simulations
    if args.max_steps is not None:
        cfg.common.max_steps = args.max_steps
    if args.fig_dir is not None:
        cfg.common.fig_dir = resolve_fig_dir(args.fig_dir)
    if args.trajectory_alphas is not None:
        cfg.common.trajectory_alphas = args.trajectory_alphas
    if args.grid_config is not None:
        cfg.env.grid_config = args.grid_config
    if args.tile is not None:
        if args.grid_config is not None:
            raise SystemExit("pass --tile or --grid-config, not both")
        cfg.env.grid_config = deepglobe_config(args.tile)
        print(f"Tile {args.tile}: {os.path.relpath(cfg.env.grid_config)}")
        if args.fig_dir is None:
            name = os.path.splitext(os.path.basename(cfg.env.grid_config))[0]
            cfg.common.fig_dir = resolve_fig_dir(os.path.join(name, "vi"))

    np.random.seed(cfg.common.seed)
    rng = np.random.default_rng(cfg.common.seed)
    kwargs: dict[str, Any] = {
        "random_generator": rng,
        "is_slippery": cfg.env.is_slippery,
    }
    if cfg.env.grid_config is not None:
        cfg.env.env_name, kwargs["config"] = "GridCVaR-v0", cfg.env.grid_config

    # Create gym env
    env = gym.make(cfg.env.env_name, **kwargs)
    r_gamma = float(np.max(np.abs(env.unwrapped.R))) / (1.0 - cfg.common.gamma)
    if r_gamma > min(-cfg.common.z_min, cfg.common.z_max):
        print(f"Warning: z-grid [{cfg.common.z_min}, {cfg.common.z_max}] does not cover "
              f"+-r_max/(1-gamma) = +-{r_gamma:g}; widen --z-min/--z-max.")

    z_grid = np.linspace(cfg.common.z_min, cfg.common.z_max, cfg.common.z_dim)
    alphas = cfg.common.alphas

    # Compute value function
    cvar_q_value, cvar_est, z_opt_index = infinite_horizon_static_cvar_value_iteration(
        env, z_grid, cfg.algo.alpha, cfg.common.gamma, threshold=cfg.algo.tol,
        z_mapping=cfg.common.z_mapping)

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
                record_paths=cfg.common.num_recorded_paths,
            )
        all_alpha_eps.append(eps_stats)

    # Plot return distribution and numerical cvar performance
    parse_empirical_results(
        alphas=alphas,
        all_alpha_episodes=all_alpha_eps,
        n_bins=cfg.common.z_dim,
        fig_dir=cfg.common.fig_dir,
        fig_prefix="vi_",
    )

    # Plot the grid world: layout, sampled trajectories per alpha, policy vs budget
    plot_grid_navigation(
        env.unwrapped,
        alphas,
        all_alpha_eps,
        augmented_policy,
        z_alpha_idx,
        z_grid,
        show_alphas=cfg.common.trajectory_alphas,
        z_mapping=cfg.common.z_mapping,
        fig_dir=cfg.common.fig_dir,
        fig_prefix="vi_",
    )
    if cfg.common.fig_dir is not None:
        print(f"Figures saved to {os.path.relpath(cfg.common.fig_dir)}")
    else:
        print("Figures not saved (pass --fig-dir NAME or --tile ID to save them under figures/)")


if __name__ == "__main__":
    main()
