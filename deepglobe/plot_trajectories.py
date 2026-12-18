"""
Sample trajectories for one or more maps: Standard MDP, alpha = 0.5 and alpha = 0.1 side by side
(reads results/deepglobe_<id>_10x10/alpha*/trips.npz).

    python -m deepglobe.plot_trajectories 989499 environments/grid_configs/variants/deepglobe_255876_10x10_goal8-4.json

Each map is a tile id or a grid-config path. Writes figures/deepglobe_windows/trajectories_<name>.png.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common.plotting import draw_shared_moves
from deepglobe import terrain as T
from deepglobe.build_config import REPO, draw_mdp_grid
from deepglobe.trajectory_viewer import load_trips
from environments.grid import GridEnv, deepglobe_config

PANELS = (("0", "Standard MDP"), ("0.5", r"$\alpha$ = 0.5"), ("0.9", r"$\alpha$ = 0.1"))  # (code alpha, title)


def plot(path, names, colors, min_share, out):
    env = GridEnv(path)
    results = os.path.join(REPO, "results", os.path.splitext(os.path.basename(path))[0])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (code_alpha, title) in zip(axes, PANELS):
        paths = load_trips(os.path.join(results, f"alpha{code_alpha}", "trips.npz"))
        present = draw_mdp_grid(ax, env, names, colors, hazard=False)
        widths = draw_shared_moves(ax, env, paths, min_share=min_share, offset=0.5, color="k", outline="w")
        for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
            r, c = env.from_state(state)
            ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=28, pad=12)
    terrain = [Patch(fc=colors[i] / 255.0, ec="k", label=names[i].replace("_", " ")) for i in present]
    leg = axes[-1].legend(handles=terrain, loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=19,
                          handlelength=1.4, handleheight=1.0, labelspacing=0.35, frameon=False)
    axes[-1].add_artist(leg)
    axes[-1].legend(handles=widths, title=f"share of trips\n(moves ≥ {min_share:.0%})", loc="lower left",
                    bbox_to_anchor=(1.03, 0.0), fontsize=19, title_fontsize=19, handlelength=2.5, labelspacing=0.35,
                    alignment="left", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", bbox_extra_artists=[leg])
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Sample trajectories: Standard MDP, alpha 0.5 and 0.1.")
    p.add_argument("maps", nargs="+", help="Tile ids or grid-config paths.")
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--out-dir", default=os.path.join(REPO, "figures", "deepglobe_windows"))
    args = p.parse_args()
    names, colors = T.load_class_table(os.path.join(T.dataset_path(None), "class_dict.csv"))
    os.makedirs(args.out_dir, exist_ok=True)
    for m in args.maps:
        path = m if m.endswith(".json") else deepglobe_config(m)
        name = os.path.splitext(os.path.basename(path))[0].replace("deepglobe_", "").replace("_10x10", "")
        out = os.path.join(args.out_dir, f"trajectories_{name}.png")
        plot(path, names, colors, args.min_share, out)
        print(os.path.relpath(out))


if __name__ == "__main__":
    main()
