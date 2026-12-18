"""
Animated GIF of how the shared trajectories change with the risk level, maps side by side
(reads results/<config name>/alpha*/trips.npz). Frames go from alpha = 1 (risk-neutral) to alpha = 0.1.

    python -m deepglobe.trajectory_gif 989499 environments/grid_configs/variants/deepglobe_149624_10x10_goal9-0.json

Each map is a tile id or a grid-config path. Default output: figures/deepglobe_windows/trajectories_<names>.gif.
"""

import argparse
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

from common.plotting import draw_shared_moves
from deepglobe import terrain as T
from deepglobe.build_config import REPO, draw_mdp_grid
from deepglobe.trajectory_viewer import load_trips
from environments.grid import GridEnv, deepglobe_config

PAPER_ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def render(envs, results, names, colors, alpha, min_share):
    """One frame: every map at this alpha, alpha in a big title, terrain legend below. Returns a PIL image."""
    n = len(envs)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 6.4), squeeze=False)
    present = set()
    for ax, env, res in zip(axes[0], envs, results):
        paths = load_trips(os.path.join(res, f"alpha{round(1 - alpha, 2):g}", "trips.npz"))
        present |= set(draw_mdp_grid(ax, env, names, colors, hazard=False))
        draw_shared_moves(ax, env, paths, min_share=min_share, offset=0.5, color="k", outline="w")
        for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
            r, c = env.from_state(state)
            ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold", fontsize=15, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(rf"$\alpha$ = {alpha:g}", fontsize=44, y=0.97)
    handles = [Patch(fc=colors[i] / 255.0, ec="k", label=names[i].replace("_", " ")) for i in sorted(present)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=17, frameon=False,
               handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.1, wspace=0.06)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)  # no bbox_inches="tight": every frame keeps the same size
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    p = argparse.ArgumentParser(description="GIF of shared trajectories vs alpha, maps side by side.")
    p.add_argument("maps", nargs="+", help="Tile ids or grid-config paths.")
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--frame-ms", type=int, default=600, help="Time per frame (first and last frames held longer).")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    names, colors = T.load_class_table(os.path.join(T.dataset_path(None), "class_dict.csv"))
    paths = [m if m.endswith(".json") else deepglobe_config(m) for m in args.maps]
    stems = [os.path.splitext(os.path.basename(c))[0] for c in paths]
    envs = [GridEnv(c) for c in paths]
    results = [os.path.join(REPO, "results", s) for s in stems]
    short = "_".join(s.replace("deepglobe_", "").replace("_10x10", "") for s in stems)
    out = args.out or os.path.join(REPO, "figures", "deepglobe_windows", f"trajectories_{short}.gif")

    frames = [render(envs, results, names, colors, a, args.min_share) for a in PAPER_ALPHAS]
    frames = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    durations = [args.frame_ms] * len(frames)
    durations[0] = durations[-1] = 3 * args.frame_ms
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(os.path.relpath(out))


if __name__ == "__main__":
    main()
