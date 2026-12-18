"""
Risk-neutral baseline: standard value iteration on the expected discounted return (no budget z, no alpha).

Saves to results/<grid>/mdp/: mdp_maps.png (value + greedy policy | shared moves), trips.npz, metrics.csv.
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common.plotting import draw_shared_moves
from common.utils import simulate_policy, trip_metrics
from configs.config import default_vi_config
from deepglobe.plot_policy_pairs import draw_policy, mark_start_goal
from environments.grid import GridEnv, deepglobe_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def value_iteration(P, R, gamma, tol):
    V = np.zeros(P.shape[0])
    while True:
        Q = R + gamma * P @ V
        if np.max(np.abs(Q.max(1) - V)) < tol:
            return Q.max(1), Q.argmax(1)
        V = Q.max(1)


def plot(env, V, pi, paths, min_share, out):
    h, w = env.height, env.width
    fig, (ax_v, ax_t) = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    fig.colorbar(draw_policy(ax_v, env, {"q": V, "action": pi}), ax=ax_v, shrink=0.8, label="V(s)")
    legend = []
    if env.config.labels is not None:  # DeepGlobe: dominant land cover
        from deepglobe import terrain as T
        from deepglobe.build_config import draw_mdp_grid
        names, colors = T.load_class_table(os.path.join(T.dataset_path(None), "class_dict.csv"))
        present = draw_mdp_grid(ax_t, env, names, colors, hazard=False)
        legend = [Patch(fc=colors[k] / 255.0, ec="k", label=names[k].replace("_", " ")) for k in present]
    else:
        ax_t.imshow(env.R[: h * w, 0].reshape(h, w), cmap="Reds_r", extent=(0, w, h, 0))
    legend += draw_shared_moves(ax_t, env, paths, min_share=min_share, offset=0.5, color="k", outline="w")
    ax_t.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    for ax, title in ((ax_v, "Value and greedy policy"), (ax_t, f"Moves used by ≥{min_share:.0%} of trips")):
        mark_start_goal(ax, env)
        ax.set(xticks=[], yticks=[], title=title)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    c = default_vi_config().common
    p = argparse.ArgumentParser(description="Risk-neutral value iteration baseline.")
    p.add_argument("--tile", help="DeepGlobe tile id, e.g. 331533 or 331533_10x10.")
    p.add_argument("--grid-config", help="GridEnv JSON (default: environments/grid_configs/cliffwalk.json).")
    p.add_argument("--gamma", type=float, default=c.gamma)
    p.add_argument("--tol", type=float, default=default_vi_config().algo.tol)
    p.add_argument("--seed", type=int, default=c.seed)
    p.add_argument("--num-simulations", type=int, default=c.num_simulations)
    p.add_argument("--max-steps", type=int, default=c.max_steps)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--results-dir", help="Default: results/<grid>/mdp.")
    args = p.parse_args()
    if args.tile and args.grid_config:
        raise SystemExit("pass --tile or --grid-config, not both")
    path = (deepglobe_config(args.tile) if args.tile else args.grid_config
            or os.path.join(REPO, "environments", "grid_configs", "cliffwalk.json"))
    out_dir = args.results_dir or os.path.join(REPO, "results", os.path.splitext(os.path.basename(path))[0], "mdp")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    env = GridEnv(path, random_generator=rng)
    V, pi = value_iteration(env.P, env.R, args.gamma, args.tol)

    # simulate_policy expects a z-indexed policy: give it the same action in every z row
    eps = simulate_policy(env, np.tile(pi, (2, 1)), 1, np.array([-1.0, 1.0]), args.gamma, None,
                          max_steps=args.max_steps, n_sim=args.num_simulations, rng=rng,
                          record_paths=args.num_simulations)
    m = trip_metrics(eps, 1.0, seed=args.seed)
    reached = eps["eps_goal_reached"]
    np.savez_compressed(
        os.path.join(out_dir, "trips.npz"),
        discounted_return=eps["eps_return"],
        reached_goal=reached,
        entered_water=eps["eps_cliff_falls"] > 0,
        steps_to_goal=np.where(reached, eps["eps_length"], -1),
        paths=np.concatenate(eps["paths"]),
        path_start=np.concatenate([[0], np.cumsum([len(q) for q in eps["paths"]])]),
    )
    row = {"v_start": V[env.start_state], **m, "max_steps": args.max_steps}
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    plot(env, V, pi, eps["paths"], args.min_share, os.path.join(out_dir, "mdp_maps.png"))

    print(f"V(start) {V[env.start_state]:.3f} | mean return {m['mean_return']:.3f} | "
          f"success {100 * m['success_rate']:.1f}% | water {100 * m['water_rate']:.1f}% | "
          f"steps {m['mean_steps_to_goal']:.1f}\nResults saved to {os.path.relpath(out_dir)}")


if __name__ == "__main__":
    main()
