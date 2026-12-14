"""
One overview sheet of the DeepGlobe test studies (the configs in environments/grid_configs/ that record a window).

    python -m deepglobe.plot_studies [--out figures/deepglobe_windows/studies.png] [--data-dir PATH]

Per study: 100 m satellite context (window in yellow), the window itself, and its land-cover mask with
the MDP grid, hazard cells hatched and start/goal marked.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from common.plotting import save_current_figure
from deepglobe import terrain as T
from deepglobe.build_config import REPO, config_source
from environments.grid import GridConfig, GridEnv

CONTEXT = 200  # pixels of satellite context around each window (100 m)


def study_configs() -> list[str]:
    """DeepGlobe configs that record a crop window, sorted by tile id."""
    paths = glob.glob(os.path.join(REPO, "environments", "grid_configs", "deepglobe_*.json"))
    sources = {p: config_source(GridConfig.from_json(p)) for p in paths}
    return sorted((p for p, src in sources.items() if src and src[1]), key=lambda p: int(sources[p][0]))


def main():
    p = argparse.ArgumentParser(description="Overview sheet of the DeepGlobe test studies.")
    p.add_argument("--out", default=os.path.join(REPO, "figures", "deepglobe_windows", "studies.png"))
    p.add_argument("--data-dir", default=None, help="Dataset root (default: kagglehub cache).")
    p.add_argument("--per-row", type=int, default=2, help="Studies per row.")
    args = p.parse_args()

    root = T.dataset_path(args.data_dir)
    names, colors = T.load_class_table(os.path.join(root, "class_dict.csv"))
    configs = study_configs()
    n_rows = int(np.ceil(len(configs) / args.per_row))
    fig, axes = plt.subplots(n_rows, 3 * args.per_row, figsize=(6.2 * args.per_row, 2.35 * n_rows), squeeze=False)
    for a in axes.ravel():
        a.axis("off")

    present = set()
    for i, path in enumerate(configs):
        env = GridEnv(path)
        tile, (r, c, s) = config_source(env.config)
        labels, _ = T.decode_mask(os.path.join(root, "train", f"{tile}_mask.png"), colors,
                                  unknown=names.index("unknown"))
        sat = np.asarray(Image.open(os.path.join(root, "train", f"{tile}_sat.jpg")).convert("RGB"))
        win = labels[r:r + s, c:c + s]
        present |= set(np.unique(win).tolist())

        ax = axes[i // args.per_row, 3 * (i % args.per_row):3 * (i % args.per_row) + 3]
        cr = int(np.clip(r + s // 2 - CONTEXT // 2, 0, sat.shape[0] - CONTEXT))
        cc = int(np.clip(c + s // 2 - CONTEXT // 2, 0, sat.shape[1] - CONTEXT))
        ax[0].imshow(sat[cr:cr + CONTEXT, cc:cc + CONTEXT])
        ax[0].add_patch(Rectangle((c - cc - 0.5, r - cr - 0.5), s, s, fill=False, ec="yellow", lw=1.5))
        gh, gw = env.height, env.width
        ext = (0, gw, gh, 0)  # cell units
        ax[1].imshow(sat[r:r + s, c:c + s], extent=ext)
        ax[2].imshow(colors[win].astype(np.uint8), extent=ext)
        for k in range(gh + 1):
            ax[2].axhline(k, color="0.3", lw=0.4)
        for k in range(gw + 1):
            ax[2].axvline(k, color="0.3", lw=0.4)
        for hr, hc in np.argwhere(env.hazard):
            ax[2].add_patch(Rectangle((hc, hr), 1, 1, fill=False, hatch="xxx", ec="red", lw=0))
        for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
            sr, sc = env.from_state(state)
            ax[2].text(sc + 0.5, sr + 0.5, lab, ha="center", va="center", weight="bold", fontsize=7,
                       bbox=dict(boxstyle="round,pad=0.1", fc="w", ec="k", lw=0.6))
        ax[0].set_ylabel(tile, fontsize=9)
        ax[0].axis("on")
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
        if i < args.per_row:
            for a, t in zip(ax, ("100 m context", "50 m window", f"Mask, {gh}x{gw} grid")):
                a.set_title(t, fontsize=10)

    legend = [Patch(fc=colors[k] / 255.0, ec="k", label=names[k].replace("_", " ")) for k in sorted(present)]
    legend.append(Patch(fc="w", ec="red", hatch="xxx", label="hazard"))
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=10)
    plt.tight_layout(rect=(0, 0.025, 1, 1))
    save_current_figure(args.out, dpi=150)
    print(f"{len(configs)} studies -> {os.path.relpath(args.out)}")


if __name__ == "__main__":
    main()
