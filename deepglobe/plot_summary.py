"""
Metrics vs risk level over all DeepGlobe test maps (reads results/deepglobe_<id>_10x10/alpha*/trips.npz).

    python -m deepglobe.plot_summary [--out figures/deepglobe_windows/metrics_vs_alpha.png]

Return, distance to goal (Manhattan, in cells, from the last cell of a trip: the goal or where it stood after
--max-steps) and steps to goal: all trips of all maps pooled. Fail rate (water entry): one value per map.
Red dot = mean. A variant run results/deepglobe_<id>_10x10_<suffix> (e.g. _goal8-4) replaces its base map.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from deepglobe.build_config import REPO
from environments.grid import GridEnv

PAPER_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
XPOS = list(range(9)) + [9.7]  # small gap before the standard MDP


def load(results_root):
    maps = {os.path.basename(m): m for m in glob.glob(os.path.join(results_root, "deepglobe_*_10x10"))}
    for v in glob.glob(os.path.join(results_root, "deepglobe_*_10x10_*")):
        maps[os.path.basename(v).rsplit("_", 1)[0]] = v
    maps = [maps[k] for k in sorted(maps)]
    print("maps:", ", ".join(os.path.basename(m) for m in maps))
    goals = []
    for m in maps:
        name = os.path.basename(m) + ".json"
        cfg = next(c for c in (os.path.join(REPO, "environments", "grid_configs", name),
                               os.path.join(REPO, "environments", "grid_configs", "variants", name)) if os.path.isfile(c))
        env = GridEnv(cfg)
        goals.append((env.width, env.from_state(env.goal_state)))
    data = {k: [] for k in ("ret", "dist", "fail", "steps")}
    for a in PAPER_ALPHAS:
        folder = f"alpha{round(1 - a, 2):g}"
        trips = [np.load(os.path.join(m, folder, "trips.npz")) for m in maps]
        data["ret"].append(np.concatenate([t["discounted_return"] for t in trips]))
        dist = []
        for t, (w, (gr, gc)) in zip(trips, goals):
            last = t["paths"][t["path_start"][1:] - 1]  # path_start ends with len(paths)
            dist.append(np.abs(last // w - gr) + np.abs(last % w - gc))
        data["dist"].append(np.concatenate(dist))
        data["fail"].append(np.array([100 * t["entered_water"].mean() for t in trips]))
        data["steps"].append(np.concatenate([t["steps_to_goal"][t["reached_goal"]] for t in trips]))
    return data, len(maps)


def violins(ax, values, bw=None):
    for x, v in zip(XPOS, values):
        if np.ptp(v) > 0:
            parts = ax.violinplot([v], positions=[x], widths=0.8, showextrema=True, bw_method=bw)
            for body in parts["bodies"]:
                body.set_facecolor("#8fd3c7")
                body.set_edgecolor("0.25")
                body.set_alpha(0.7)
            for k in ("cbars", "cmins", "cmaxes"):
                parts[k].set_color("#1f77b4")
        else:  # all values equal: no density to draw
            ax.hlines(v[0], x - 0.3, x + 0.3, color="#1f77b4", lw=2)
        ax.plot(x, np.mean(v), "o", color="red", mec="k", ms=10, zorder=3)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description="Metrics vs risk level over all DeepGlobe test maps.")
    p.add_argument("--results", default=os.path.join(REPO, "results"))
    p.add_argument("--out", default=os.path.join(REPO, "figures", "deepglobe_windows", "metrics_vs_alpha.png"))
    args = p.parse_args()

    data, n_maps = load(args.results)
    plt.rcParams.update({"font.size": 16})
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    panels = (("ret", "Return"), ("dist", "Distance to goal"),
              ("fail", "Fail rate (%)"), ("steps", "Steps to goal"))
    labels = [f"{a:.1f}" for a in PAPER_ALPHAS[:-1]] + ["Standard\nMDP"]
    mean = Line2D([], [], ls="", marker="o", color="red", mec="k", ms=10, label="Mean")
    for ax, (key, ylabel) in zip(axes.ravel(), panels):
        violins(ax, data[key], bw=0.3 if key == "steps" else None)
        ax.set_ylabel(ylabel)
        if key == "dist":
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if key == "fail":
            ax.set_ylim(-3, 105)
        ax.legend(handles=[mean], loc="best")
    for ax in axes[1]:
        ax.set_xticks(XPOS, labels)
        ax.set_xlabel(r"Risk level $\alpha$")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"{n_maps} maps -> {os.path.relpath(args.out)}")


if __name__ == "__main__":
    main()
