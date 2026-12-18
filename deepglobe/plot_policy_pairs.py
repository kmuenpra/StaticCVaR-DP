"""
Trajectories and greedy policy side by side for several maps: one row per map, and for each of
Standard MDP, alpha = 0.5 and alpha = 0.1 a pair of panels (shared moves of the saved trips | greedy action
at z*(s) over max_a Q(s, z*(s), a)). One shared legend.

    python -m deepglobe.plot_policy_pairs 989499 environments/grid_configs/variants/deepglobe_255876_10x10_goal8-4.json

Each map is a tile id or a grid-config path. Trips come from results/<config name>/alpha*/trips.npz. The Q-table is
recomputed with value iteration (the VI settings must match the run that wrote the trips; defaults follow README.md)
and cached in results/<config name>/q_table.npz. Default output: figures/deepglobe_windows/policy_<names>.png.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from algos.value_iteration import infinite_horizon_static_cvar_value_iteration
from common.plotting import draw_shared_moves
from common.utils import cvar_state_maps
from deepglobe import terrain as T
from deepglobe.build_config import REPO, draw_mdp_grid
from deepglobe.trajectory_viewer import load_trips
from environments.grid import GridEnv, deepglobe_config

PANELS = ((0.0, "Standard MDP"), (0.5, r"$\alpha$ = 0.5"), (0.9, r"$\alpha$ = 0.1"))  # (code alpha, title)
ARROW = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}  # action -> (dx, dy) in plot coords (row 0 at top)
# dark brown (most negative Q: costly tail) -> cream (Q near 0); kept clear of the terrain colours
Q_CMAP = LinearSegmentedColormap.from_list("q", ["#662506", "#cc4c02", "#fe9929", "#fee391", "#fffbe6"])
HAZARD = "#1f5fff"  # outline of water (hazard) cells on the policy panels


def q_table(env, path, gamma, z_min, z_max, z_dim, tol):
    """Value-iteration Q (z_dim, nS, nA) and z_grid, cached next to the map's results."""
    cache = os.path.join(REPO, "results", os.path.splitext(os.path.basename(path))[0], "q_table.npz")
    key = np.array([gamma, z_min, z_max, z_dim, tol])
    if os.path.isfile(cache):
        with np.load(cache) as d:  # reuse only if the VI settings and the map's P, R are unchanged
            if ("P" in d and np.allclose(d["key"], key) and np.array_equal(d["P"], env.P)
                    and np.array_equal(d["R"], env.R)):
                return d["q"], d["z_grid"]
    z_grid = np.linspace(z_min, z_max, z_dim)
    q, _, _ = infinite_horizon_static_cvar_value_iteration(env, z_grid, 0.0, gamma, threshold=tol)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, q=q, z_grid=z_grid, key=key, P=env.P, R=env.R)
    return q, z_grid


def check_actions(env):
    """ARROW assumes actions 0..3 = up, right, down, left; check it against the transition model."""
    s = env.to_state((env.height // 2, env.width // 2))
    r, c = env.from_state(s)
    for a, (dx, dy) in ARROW.items():
        nxt = env.from_state(int(np.argmax(env.P[s, a])))
        assert nxt == (r + dy, c + dx), f"action {a} moves {(r, c)} -> {nxt}, not {(r + dy, c + dx)}"


def draw_policy(ax, env, maps):
    """Greedy action at z*(s) as arrows over max_a Q(s, z*(s), a); returns the image for a colorbar."""
    h, w = env.height, env.width
    n = h * w
    q = np.asarray(maps["q"], dtype=float)[:n].reshape(h, w)
    im = ax.imshow(q, cmap=Q_CMAP, vmax=0.0, extent=(0, w, h, 0))
    for r in range(h + 1):
        ax.axhline(r, color="0.55", lw=0.4)
    for c in range(w + 1):
        ax.axvline(c, color="0.55", lw=0.4)
    for s in range(n):
        if s == env.goal_state:
            continue
        r, c = env.from_state(s)
        dx, dy = (0.3 * v for v in ARROW[int(maps["action"][s])])
        col = "w" if im.norm(q[r, c]) < 0.35 else "k"  # white on the dark (costly) cells
        ax.annotate("", xy=(c + 0.5 + dx, r + 0.5 + dy), xytext=(c + 0.5 - dx, r + 0.5 - dy),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=14, shrinkA=0, shrinkB=0))
    for r, c in np.argwhere(env.hazard):
        ax.add_patch(plt.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, ec=HAZARD, lw=2.0, zorder=3))
    return im


def mark_start_goal(ax, env):
    for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
        r, c = env.from_state(state)
        ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold", fontsize=14, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))


def main():
    p = argparse.ArgumentParser(description="Trajectories and greedy policy per alpha, one row per map.")
    p.add_argument("maps", nargs="+", help="Tile ids or grid-config paths.")
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--z-min", type=float, default=-10.0)
    p.add_argument("--z-max", type=float, default=210.0)
    p.add_argument("--z-dim", type=int, default=1101)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--min-share", type=float, default=0.1)
    p.add_argument("--compute-only", action="store_true", help="Only fill the Q-table cache.")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfgs = [m if m.endswith(".json") else deepglobe_config(m) for m in args.maps]
    stems = [os.path.splitext(os.path.basename(c))[0] for c in cfgs]
    envs = [GridEnv(c) for c in cfgs]
    qs = [q_table(e, c, args.gamma, args.z_min, args.z_max, args.z_dim, args.tol) for e, c in zip(envs, cfgs)]
    if args.compute_only:
        return
    names, colors = T.load_class_table(os.path.join(T.dataset_path(None), "class_dict.csv"))

    rows = len(envs)
    ratios = [1, 1, 0.16] * (len(PANELS) - 1) + [1, 1]  # tight pairs, a gap between alphas
    fig = plt.figure(figsize=(3.7 * 2 * len(PANELS) + 1.2, 4.6 * rows + 1.4))
    gs = fig.add_gridspec(rows, len(ratios), width_ratios=ratios, wspace=0.05, hspace=0.36,
                          left=0.01, right=0.99, top=0.86, bottom=0.12)
    present, width_handles = set(), None
    for i, (env, stem, (q, z_grid)) in enumerate(zip(envs, stems, qs)):
        check_actions(env)
        reward_max = float(env.R.max())
        for j, (code_alpha, title) in enumerate(PANELS):
            ax_t, ax_p = fig.add_subplot(gs[i, 3 * j]), fig.add_subplot(gs[i, 3 * j + 1])
            paths = load_trips(os.path.join(REPO, "results", stem, f"alpha{code_alpha:g}", "trips.npz"))
            present |= set(draw_mdp_grid(ax_t, env, names, colors, hazard=False))
            width_handles = draw_shared_moves(ax_t, env, paths, min_share=args.min_share, offset=0.5,
                                              color="k", outline="w")
            maps = cvar_state_maps(q, code_alpha, z_grid, reward_max=reward_max)
            im = draw_policy(ax_p, env, maps)
            for ax in (ax_t, ax_p):
                mark_start_goal(ax, env)
                ax.set_xticks([])
                ax.set_yticks([])
            cax = ax_p.inset_axes([0.06, -0.1, 0.88, 0.05])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.locator = MaxNLocator(4)
            cb.update_ticks()
            cb.ax.tick_params(labelsize=12)
            if i == 0:
                ax_t.set_title("trajectories", fontsize=16)
                ax_p.set_title("policy & Q-value", fontsize=16)
                x = (ax_t.get_position().x0 + ax_p.get_position().x1) / 2
                fig.text(x, 0.955, title, ha="center", va="center", fontsize=30)

    terrain = [Patch(fc=colors[k] / 255.0, ec="k", label=names[k].replace("_", " ")) for k in sorted(present)]
    extra = [Patch(fc="none", ec=HAZARD, lw=2.0, label="water cell"),
             Line2D([], [], color="none", label="  share of trips:")]
    fig.legend(handles=terrain + extra + width_handles, loc="lower center", ncol=len(terrain) + len(extra) + 3,
               fontsize=17, frameon=False, handlelength=1.6, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    short = "_".join(s.replace("deepglobe_", "").replace("_10x10", "") for s in stems)
    out = args.out or os.path.join(REPO, "figures", "deepglobe_windows", f"policy_{short}.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(os.path.relpath(out))


if __name__ == "__main__":
    main()
