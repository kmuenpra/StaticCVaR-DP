"""
CVaR Value Iteration Script

Solves static CVaR by value iteration once, then for each risk level in --alpha picks the optimal
initial budget, rolls out the greedy augmented policy, and saves the figures to results/<grid>/:
  tile_overview.png         satellite | land-cover mask | MDP grid   (DeepGlobe configs only)
  alpha<alpha>/vi_maps.png  reward | optimal budget z* | Q at z* + greedy action | moves most trips share
  alpha<alpha>/trips.npz    every simulated trip: return, reached goal, entered water, steps, state path
  trajectories.html         alpha slider over the MDP grid with the shared moves (DeepGlobe configs only;
                            frames in trajectories/, see deepglobe.trajectory_viewer)
  metrics.csv               one row per alpha: empirical CVaR (+ 95% bootstrap interval), mean return,
                            success rate, water-entry rate, mean steps to goal (see common.utils.trip_metrics)
"""

import csv

import argparse
import os
import numpy as np
import gymnasium as gym
from typing import Any
import environments
from environments.grid import deepglobe_config
from deepglobe.build_config import config_source, plot_tile_mdp
from common.plotting import plot_vi_maps
from common.utils import simulate_policy, cvar_state_maps, trip_metrics
from algos.value_iteration import infinite_horizon_static_cvar_value_iteration, outer_opt
from configs.config import default_vi_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser for the value-iteration experiment.

    :return: Configured argument parser for runtime hyperparameter overrides.
    """
    parser = argparse.ArgumentParser(description="Run static CVaR value iteration at one risk level.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-mapping", type=str, choices=["ceil", "floor"], default=None)
    parser.add_argument("--alpha", type=float, nargs="+", default=None,
                        help="Risk level(s), code convention: 0 is risk-neutral, 0.9 is paper alpha = 0.1 "
                             "(default 0.95). Several values give one result folder each, e.g. --alpha 0 0.5 0.9.")
    parser.add_argument("--tol", type=float, default=None,
                        help="Stop when a sweep changes no Q-value by more than this (default 1e-4).")
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--min-share", type=float, default=0.1,
                        help="Draw a move on the trajectory map if at least this fraction of trips use it (default 0.1).")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Output folder (default results/<grid>); one alpha<alpha>/ subfolder per alpha.")
    parser.add_argument("--tile", type=str, default=None,
                        help="DeepGlobe tile id (e.g. 331533 or 331533_10x10); "
                             "uses its grid config.")
    parser.add_argument("--grid-config", type=str, default=None,
                        help="GridEnv JSON config (e.g. environments/grid_configs/cliffwalk.json).")
    return parser


def main() -> None:
    """
    Run static CVaR value iteration at one alpha, simulate the policy, and save the summary figures.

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
    if args.tol is not None:
        cfg.algo.tol = args.tol
    if args.num_simulations is not None:
        cfg.common.num_simulations = args.num_simulations
    if args.max_steps is not None:
        cfg.common.max_steps = args.max_steps
    if args.grid_config is not None:
        cfg.env.grid_config = args.grid_config
    if args.tile is not None:
        if args.grid_config is not None:
            raise SystemExit("pass --tile or --grid-config, not both")
        cfg.env.grid_config = deepglobe_config(args.tile)
        print(f"Tile {args.tile}: {os.path.relpath(cfg.env.grid_config)}")
    alphas = args.alpha if args.alpha is not None else [cfg.algo.alpha]
    cfg.algo.alpha = alphas[0]

    grid_name = "cliffwalk"
    if cfg.env.grid_config is not None:
        grid_name = os.path.splitext(os.path.basename(cfg.env.grid_config))[0]
    results_dir = args.results_dir or os.path.join(REPO, "results", grid_name)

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

    # Value iteration (independent of alpha)
    cvar_q_value, _, _ = infinite_horizon_static_cvar_value_iteration(
        env, z_grid, cfg.algo.alpha, cfg.common.gamma, threshold=cfg.algo.tol,
        z_mapping=cfg.common.z_mapping)
    reward_max = float(np.max(env.unwrapped.R))
    augmented_policy = np.argmax(cvar_q_value, axis=-1)

    os.makedirs(results_dir, exist_ok=True)
    source = config_source(getattr(env.unwrapped, "config", None))  # (tile, window) for DeepGlobe configs
    if source:
        plot_tile_mdp(source[0], env.unwrapped, os.path.join(results_dir, "tile_overview.png"), window=source[1])

    rows = []
    for alpha in alphas:
        # Outer optimization over z, then roll out the greedy augmented policy from the optimal budget
        z_opt, z_opt_idx, cvar_est = outer_opt(cvar_q_value, env.unwrapped.start_state, alpha, z_grid,
                                               reward_max=reward_max)
        maps = cvar_state_maps(cvar_q_value, alpha, z_grid, reward_max=reward_max)
        eps = simulate_policy(
            env.unwrapped,
            augmented_policy,
            int(z_opt_idx),
            z_grid,
            cfg.common.gamma,
            cfg.common.horizon,
            z_mapping=cfg.common.z_mapping,
            max_steps=cfg.common.max_steps,
            n_sim=cfg.common.num_simulations,
            rng=rng,
            record_paths=cfg.common.num_simulations,  # keep every trip's path for trips.npz
        )
        m = trip_metrics(eps, 1 - alpha, seed=cfg.common.seed)
        rows.append({"alpha": alpha, "alpha_paper": round(1 - alpha, 6), "z0": z_opt, "cvar_vi": cvar_est, **m,
                     "max_steps": cfg.common.max_steps})

        alpha_dir = os.path.join(results_dir, f"alpha{alpha:g}")
        plot_vi_maps(env.unwrapped, maps, eps["paths"], 1 - alpha,
                     os.path.join(alpha_dir, "vi_maps.png"), min_share=args.min_share)
        reached = eps["eps_goal_reached"]
        np.savez_compressed(
            os.path.join(alpha_dir, "trips.npz"),
            discounted_return=eps["eps_return"],
            reached_goal=reached,
            entered_water=eps["eps_cliff_falls"] > 0,
            steps_to_goal=np.where(reached, eps["eps_length"], -1),  # -1: goal not reached within max_steps
            paths=np.concatenate(eps["paths"]),  # trip i's states: paths[path_start[i]:path_start[i + 1]]
            path_start=np.concatenate([[0], np.cumsum([len(p) for p in eps["paths"]])]),
        )

    with open(os.path.join(results_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if source:
        from deepglobe.trajectory_viewer import build_viewer
        build_viewer(results_dir, env.unwrapped, min_share=args.min_share)

    n, T = rows[0]["n_trips"], cfg.common.max_steps
    print(f"\n{n} trips per alpha, up to {T} steps each, gamma {cfg.common.gamma:g}")
    print(f"{'alpha':>6} {'z0':>6} {'CVaR (VI)':>10} {'CVaR (trips) [95% CI]':>26} {'mean R':>8} "
          f"{'success':>8} {'water':>7} {'steps':>6}")
    for r in rows:
        print(f"{r['alpha_paper']:>6g} {r['z0']:>6.2f} {r['cvar_vi']:>10.3f} "
              f"{r['cvar']:>9.3f} [{r['cvar_lo']:.3f}, {r['cvar_hi']:.3f}] {r['mean_return']:>8.3f} "
              f"{100 * r['success_rate']:>7.1f}% {100 * r['water_rate']:>6.1f}% {r['mean_steps_to_goal']:>6.1f}")
    print(f"(alpha is the paper's tail mass; 1 = risk-neutral)\nResults saved to {os.path.relpath(results_dir)}")


if __name__ == "__main__":
    main()
