"""
CVaR Q-learning Script
"""

import argparse
import os
import time
import numpy as np
import gymnasium as gym
from typing import Any
from itertools import count
import environments
from environments.grid import deepglobe_config
from common.plotting import plot_z_vs_alpha, plot_grid_navigation, resolve_fig_dir
from common.utils import simulate_policy, parse_empirical_results
from algos.q_learning import QLearning
from configs.config import default_q_config


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser for the Q-learning experiment.

    :return: Configured argument parser for runtime hyperparameter overrides.
    """
    parser = argparse.ArgumentParser(description="Run static CVaR Q-learning on CliffWalk.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--z-dim", type=int, default=None)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--z-mapping", type=str, choices=["ceil", "floor"], default=None)
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--init-beta", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--min-learning-rate", type=float, default=None)
    parser.add_argument("--lr-decay", type=float, default=None)
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-end", type=float, default=None)
    parser.add_argument("--epsilon-decay", type=float, default=None)
    parser.add_argument("--fig-dir", type=str, default=None,
                        help="Also save every figure as PNG in figures/<FIG_DIR> (e.g. smoke_vi or figures/smoke_vi).")
    parser.add_argument("--trajectory-alphas", type=float, nargs="+", default=None,
                        help="Risk levels (subset of the alpha sweep) shown on the grid-trajectory figure.")
    parser.add_argument("--tile", type=str, default=None,
                        help="DeepGlobe tile id (e.g. 533952 or 533952_24x24); uses its grid config and, "
                             "without --fig-dir, saves figures to figures/deepglobe_<id>_<H>x<W>/ql.")
    parser.add_argument("--grid-config", type=str, default=None,
                        help="GridEnv JSON config (e.g. environments/grid_configs/cliffwalk.json).")
    return parser


def main() -> None:
    """
    Run static CVaR Q-learning and empirical evaluation on CliffWalk.

    :return: None.
    """
    cfg = default_q_config()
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
    if args.num_simulations is not None:
        cfg.common.num_simulations = args.num_simulations
    if args.max_steps is not None:
        cfg.common.max_steps = args.max_steps
    if args.num_episodes is not None:
        cfg.algo.num_episodes = args.num_episodes
    if args.init_beta is not None:
        cfg.algo.init_beta = args.init_beta
    if args.learning_rate is not None:
        cfg.algo.learning_rate = args.learning_rate
    if args.min_learning_rate is not None:
        cfg.algo.min_learning_rate = args.min_learning_rate
    if args.lr_decay is not None:
        cfg.algo.lr_decay = args.lr_decay
    if args.epsilon_start is not None:
        cfg.algo.epsilon_start = args.epsilon_start
    if args.epsilon_end is not None:
        cfg.algo.epsilon_end = args.epsilon_end
    if args.epsilon_decay is not None:
        cfg.algo.epsilon_decay = args.epsilon_decay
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
            cfg.common.fig_dir = resolve_fig_dir(os.path.join(name, "ql"))

    np.random.seed(cfg.common.seed)
    rng = np.random.default_rng(cfg.common.seed)
    kwargs: dict[str, Any] = {
        "random_generator": rng,
        "is_slippery": cfg.env.is_slippery,
        "reset_prob": cfg.env.reset_prob,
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
    init_state = env.unwrapped.start_state

    # Instance of q-learning agent
    q_agent = QLearning(
        env=env,
        gamma=cfg.common.gamma,
        z_dim=cfg.common.z_dim,
        random_generator=rng,
        init_beta=cfg.algo.init_beta,
        epsilon_start=cfg.algo.epsilon_start,
        epsilon_end=cfg.algo.epsilon_end,
        epsilon_decay=cfg.algo.epsilon_decay,
        learning_rate=cfg.algo.learning_rate,
        min_learning_rate=cfg.algo.min_learning_rate,
        lr_decay=cfg.algo.lr_decay,
        z_mapping=cfg.common.z_mapping,
        z_min=cfg.common.z_min,
        z_max=cfg.common.z_max,
    )

    # Training
    train_start = time.time()
    progress_every = max(1, cfg.algo.num_episodes // 50)

    for i in range(cfg.algo.num_episodes):
        st, info = env.reset()
        q_agent.set_curr_state(st)
        zt = rng.choice(q_agent.z_grid)
        q_agent.set_curr_aug_state(zt)

        for t in count():
            done = q_agent.step()
            if done:
                break

        if (i + 1) % progress_every == 0 or i == 0 or (i + 1) == cfg.algo.num_episodes:
            progress = (i + 1) / cfg.algo.num_episodes
            bar_width = 24
            filled = int(bar_width * progress)
            bar = "#" * filled + "-" * (bar_width - filled)

            epsilon_linear = (cfg.algo.epsilon_start - cfg.algo.epsilon_end) * (
                q_agent.global_step / cfg.algo.epsilon_decay
            )
            epsilon_now = max(cfg.algo.epsilon_end, cfg.algo.epsilon_start - epsilon_linear)
            elapsed = time.time() - train_start

            print(
                f"\r[{bar}] {i + 1}/{cfg.algo.num_episodes} ({100.0 * progress:5.1f}%)"
                f" | eps={epsilon_now:.3f} | elapsed={elapsed:6.1f}s",
                end="",
                flush=True,
            )

    print()

    cvar_q_value = q_agent.Q
    print("Q learning completed")

    # Outer optimization   # TODO: rename this function to outer opt.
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
        fig_prefix="ql_",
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
        fig_prefix="ql_",
    )
    if cfg.common.fig_dir is not None:
        print(f"Figures saved to {os.path.relpath(cfg.common.fig_dir)}")
    else:
        print("Figures not saved (pass --fig-dir NAME or --tile ID to save them under figures/)")


if __name__ == "__main__":
    main()
