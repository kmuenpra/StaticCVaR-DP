import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common.utils import sweep_outer_opt_over_alphas, map_z_to_index


def plot_z_vs_alpha(
    z_grid,
    q_val,
    init_state,
    alphas=None,
    horizon=None,
    *,
    reward_max: float | None = None,
    show_plot: bool = False,
):
    """
    Compute and optionally plot optimal initial budget versus risk level.

    :param z_grid: Discretized budget grid.
    :param q_val: Augmented-state Q-function array.
    :param init_state: Initial environment state index.
    :param alphas: Risk levels to evaluate.
    :param horizon: Optional finite horizon index convention for Q-value layout.
    :param reward_max: Optional maximum reward used to select sign convention.
    :param show_plot: Whether to display an alpha-vs-z figure.
    :return: Tuple (z_alpha, z_alpha_idx, z_fvals, max_fvals).
    """
    if alphas is None:
        alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    alpha_array = np.asarray(alphas, dtype=float).reshape(-1)

    # Delegate all optimization internals to utility-layer code.
    summary = sweep_outer_opt_over_alphas(
        q_val,
        init_state,
        alpha_array,
        z_grid,
        horizon=horizon,
        reward_max=reward_max,
        tie_break="last",
    )

    z_alpha = summary["z_alpha"]
    z_alpha_idx = summary["z_alpha_idx"]
    z_fvals = summary["z_fvals"]
    max_fvals = summary["max_fvals"]

    if show_plot:
        x_vals = 1.0 - alpha_array
        order = np.argsort(x_vals)
        plt.figure(figsize=(6, 4))
        plt.plot(x_vals[order], np.asarray(z_alpha, dtype=float)[order], marker="o")
        plt.xlabel(r"Risk level $\alpha$")
        plt.ylabel("Optimal initial budget z")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return z_alpha, z_alpha_idx, z_fvals, max_fvals


FIGURES_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def resolve_fig_dir(fig_dir: str | None) -> str | None:
    """
    Map a figure directory onto the repo's ``figures/`` folder.

    ``run1``, ``figures/run1`` and ``<repo>/figures/run1`` all give ``<repo>/figures/run1``.
    Any other absolute path, or one that escapes ``figures/``, raises ``ValueError``.

    :param fig_dir: Run name or path, or None.
    :return: Absolute directory under ``figures/``, or None.
    """
    if fig_dir is None:
        return None
    if os.path.isabs(fig_dir):
        out = os.path.normpath(fig_dir)
    else:
        parts = os.path.normpath(fig_dir).split(os.sep)
        if parts and parts[0] == "figures":
            parts = parts[1:]
        out = os.path.normpath(os.path.join(FIGURES_ROOT, *parts))
    if os.path.commonpath([out, FIGURES_ROOT]) != FIGURES_ROOT:
        raise ValueError(f"--fig-dir must be inside {FIGURES_ROOT}, got {fig_dir!r}")
    return out


def save_current_figure(path: str, *, dpi: int = 300, close: bool = True) -> None:
    """
    Save the currently active matplotlib figure to disk.

    :param path: Output file path for the saved figure.
    :param dpi: Figure resolution in dots per inch.
    :param close: Whether to close the figure after saving.
    :return: None.
    """
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close()


def _show_and_maybe_save(save_path: str | None) -> None:
    """
    Save the current figure if a path is given, then show it and close it.

    :param save_path: Optional output path for the figure.
    :return: None.
    """
    if save_path is not None:
        save_current_figure(save_path, close=False)
    plt.show()
    plt.close()


def plot_cvar_performance_and_return(
        alphas: list,
        rollouts: list,
        return_stats: dict = None,
        ylim: tuple[float, float] | None = None,
        save_path: str | None = None,
) -> None:
    """
    Plot return distributions and empirical CVaR markers across risk levels.

    :param alphas: Risk levels corresponding to rollout collections.
    :param rollouts: List of episodic statistics dictionaries, one per alpha.
    :param return_stats: Optional summary dictionary containing empirical CVaR series.
    :param ylim: Optional y-axis limits as (ymin, ymax).
    :param save_path: Optional output path; the figure is also saved there.
    :return: None.
    """
    data = []
    labels = []

    # Note: alpha = 1.0 corresponds to risk-neutral behavior under cvar
    a_new = 1.0 - np.asarray(alphas, dtype=float).reshape(-1)
    order = np.argsort(a_new)
    for i in order:
        data.append(rollouts[i]["eps_return"])
        labels.append(f"{a_new[i]:.2f}")

    fig, ax = plt.subplots(figsize=(12, 6))

    # Create violin plot
    parts = ax.violinplot(data, positions=range(len(alphas)),
                          showmeans=True, showmedians=True, widths=0.7)

    # Customize violin colors
    for pc in parts['bodies']:
        pc.set_facecolor('#8dd3c7')
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
        pc.set_linewidth(1)

    # Add CVaR markers if return_stats provided
    if return_stats:
        r_cvar = np.asarray(return_stats["return_emp_cvar"], dtype=float).reshape(-1)[order]
        r_neutral = np.asarray(return_stats["return_emp_rn"], dtype=float).reshape(-1)[order]

        # Plot CVaR values
        ax.scatter(range(len(alphas)), r_cvar, color='red', s=100, zorder=3, marker='D',
                   label='CVaR (risk-averse)', edgecolors='black')

        # Plot risk-neutral CVaR values
        ax.scatter(range(len(alphas)), r_neutral, color='black', s=100, zorder=3, marker='o',
                   label='CVaR (risk-neutral)', edgecolors='white')

        ax.legend(loc="best", fontsize=20)

    # Auto y-limits from data if not provided (old default was CliffWalk-specific).  # TODO: Review
    if ylim is None:
        all_returns = np.concatenate([np.asarray(x, dtype=float).reshape(-1) for x in data], axis=0)
        ymin = float(np.min(all_returns)) if all_returns.size else 0.0
        ymax = float(np.max(all_returns)) if all_returns.size else 1.0
        if np.isclose(ymin, ymax):
            pad = 1.0 if np.isclose(ymin, 0.0) else abs(ymin) * 0.1
        else:
            pad = 0.05 * (ymax - ymin)
        ylim = (ymin - pad, ymax + pad)

    if ylim is not None:
        ax.set_ylim(*ylim)

    # Formatting
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels(labels, ha='right')
    ax.set_xlabel(r"Risk level $\alpha$", fontsize=26)
    ax.set_ylabel('Return', fontsize=26)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="both", which="major", labelsize=22)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    _show_and_maybe_save(save_path)


def plot_cliff_falls_vs_alpha(
        alphas: list,
        all_alpha_episodes: list,
        save_path: str | None = None,
) -> None:
    """
    Plot discounted cliff entries as a function of risk level.

    :param alphas: Risk levels corresponding to episode collections.
    :param all_alpha_episodes: List of episodic statistics dictionaries, one per alpha.
    :param save_path: Optional output path; the figure is also saved there.
    :return: None.
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.set_title("")

    metric_values = np.asarray(
        [np.sum(eps["eps_discounted_cliff_falls"]) for eps in all_alpha_episodes],
        dtype=float,
    )
    a_new = 1.0 - np.asarray(alphas, dtype=float).reshape(-1)
    order = np.argsort(a_new)
    x_values = a_new[order]
    y_values = metric_values[order]

    ax.scatter(x_values, y_values, s=100, alpha=0.7, color="#1f77b4", edgecolors="black", linewidths=0.5,
               label="Episodes (sum)")
    ax.plot(x_values, y_values, alpha=0.5, linestyle="--", color="#1f77b4")
    ax.set_xlabel(r"Risk level $\alpha$", fontsize=26)

    ax.set_ylabel("Discounted number of cliff entries", fontsize=26)
    ax.tick_params(axis="both", which="major", labelsize=22)
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _show_and_maybe_save(save_path)


def plot_empirical_results(
    *,
    alphas,
    all_alpha_episodes,
    rollout_statistics: dict,
    fig_dir: str | None = None,
    fig_prefix: str = "",
) -> None:
    """
    Render the standard empirical evaluation plots.

    :param alphas: Risk levels corresponding to evaluated policies.
    :param all_alpha_episodes: Episode-stat dictionaries for each risk level.
    :param rollout_statistics: Summary statistics computed from rollout data.
    :param fig_dir: Optional directory where the figures are also saved as PNG.
    :param fig_prefix: File-name prefix for saved figures (e.g. "vi_").
    :return: None.
    """
    def _path(name):
        return None if fig_dir is None else os.path.join(fig_dir, f"{fig_prefix}{name}.png")

    plot_cvar_performance_and_return(alphas, all_alpha_episodes, return_stats=rollout_statistics,
                                     save_path=_path("cvar_returns_and_performance"))

    plot_cliff_falls_vs_alpha(alphas, all_alpha_episodes, save_path=_path("cvar_discounted_falls"))


# ---------------------------------------------------------------------------
# Grid-world navigation figures (CliffWalk)
# ---------------------------------------------------------------------------

_ARROW_OFFSETS = {0: (0.0, -0.32), 1: (0.32, 0.0), 2: (0.0, 0.32), 3: (-0.32, 0.0)}  # UP, RIGHT, DOWN, LEFT


def _n_cells(env) -> int:
    """Number of grid-cell states (GridEnv may append non-cell FAIL/SINK states)."""
    return getattr(env, "n_cells", env.nS)


def _cell_kinds(env) -> np.ndarray:
    """
    Classify each grid cell: 0 safe, 1 cliff, 2 start, 3 goal.

    :param env: Unwrapped CliffWalk environment.
    :return: Integer array of shape (height, width).
    """
    kind = np.zeros((env.height, env.width), dtype=int)
    for s in env.get_cliff_states():
        if s < _n_cells(env):
            kind[env.from_state(s)] = 1
    kind[env.from_state(env.start_state)] = 2
    kind[env.from_state(env.goal_state)] = 3
    return kind


def _draw_grid(ax, env, title: str | None = None, label_fontsize: int = 9) -> None:
    """
    Draw the CliffWalk grid (safe/cliff/start/goal cells) on an axis.

    :param ax: Matplotlib axis.
    :param env: Unwrapped CliffWalk environment.
    :param title: Optional axis title.
    :param label_fontsize: Font size of the S/G labels.
    :return: None.
    """
    cmap = ListedColormap(["#f4f4f4", "#e8a39a", "#a9c8ec", "#a6d8a8"])
    ax.imshow(_cell_kinds(env), cmap=cmap, vmin=-0.5, vmax=3.5)
    for r in range(env.height + 1):
        ax.axhline(r - 0.5, color="#888888", lw=0.8)
    for c in range(env.width + 1):
        ax.axvline(c - 0.5, color="#888888", lw=0.8)
    ax.set_xticks(range(env.width))
    ax.set_yticks(range(env.height))
    ax.tick_params(length=0, labelsize=8)
    for state, label, color in ((env.start_state, "S", "#1f4e8c"), (env.goal_state, "G", "#1e6b28")):
        r, c = env.from_state(state)
        ax.text(c - 0.42, r - 0.3, label, fontsize=label_fontsize, weight="bold", color=color)
    if title:
        ax.set_title(title, fontsize=10)


def _draw_policy_arrows(ax, env, actions: np.ndarray, color: str = "k") -> None:
    """
    Draw one arrow per non-goal cell for the given action per state.

    :param ax: Matplotlib axis.
    :param env: Unwrapped CliffWalk environment.
    :param actions: Action index per state, shape (nS,).
    :param color: Arrow color.
    :return: None.
    """
    for s in range(_n_cells(env)):
        if s == env.goal_state:
            continue
        r, c = env.from_state(s)
        dx, dy = _ARROW_OFFSETS[int(actions[s])]
        ax.annotate("", xy=(c + dx, r + dy), xytext=(c - 0.4 * dx, r - 0.4 * dy),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))


def plot_cliffwalk_layout(env, save_path: str | None = None) -> None:
    """
    Plot the CliffWalk grid with the reward collected when leaving each cell.

    :param env: Unwrapped CliffWalk environment.
    :param save_path: Optional output path; the figure is also saved there.
    :return: None.
    """
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    _draw_grid(ax, env, "CliffWalk layout (reward for leaving each cell)")
    for s in range(_n_cells(env)):
        r, c = env.from_state(s)
        ax.text(c, r + 0.12, f"{env.R[s, 0]:g}", ha="center", va="center", fontsize=10)
    # Read slip probabilities from the transition kernel at an interior cell, action UP.
    r0, c0 = 1, 1
    s0 = env.to_state((r0, c0))
    p_int, p_side, p_opp = (env.P[s0, 0, env.to_state(rc)] for rc in ((r0 - 1, c0), (r0, c0 + 1), (r0 + 1, c0)))
    ax.text(0.5, -0.13,
            f"slip: intended {p_int:.3g}, each side {p_side:.3g}, opposite {p_opp:.3g}",
            transform=ax.transAxes, ha="center", fontsize=8, color="#555555")
    plt.tight_layout()
    _show_and_maybe_save(save_path)


def plot_grid_trajectories(
    env,
    alphas,
    all_alpha_episodes: list,
    policy: np.ndarray,
    z_alpha_idx,
    z_grid: np.ndarray,
    *,
    show_alphas=None,
    max_path_steps: int = 40,
    save_path: str | None = None,
) -> None:
    """
    Plot sampled CliffWalk trajectories and state-visitation frequencies per risk level.

    Top row: greedy action at the initial budget z*_alpha (arrows) and the recorded
    sample paths from ``simulate_policy(record_paths=...)``. Bottom row: mean visits
    per episode to each cell, counted until the goal is reached.

    :param env: Unwrapped CliffWalk environment.
    :param alphas: Risk levels (code convention) matching all_alpha_episodes.
    :param all_alpha_episodes: Episode-stat dictionaries from simulate_policy, one per alpha.
    :param policy: Greedy augmented policy, shape (z_dim, nS).
    :param z_alpha_idx: Initial budget index per alpha.
    :param z_grid: Discretized budget grid.
    :param show_alphas: Subset of alphas to draw (default: all).
    :param max_path_steps: Number of steps of each sample path to draw.
    :param save_path: Optional output path; the figure is also saved there.
    :return: None.
    """
    alphas = [float(a) for a in alphas]
    if show_alphas is None:
        cols = list(range(len(alphas)))
    else:
        cols = [i for i, a in enumerate(alphas) if np.any(np.isclose(a, show_alphas))]
    if not cols:
        return
    cliff_states = set(env.get_cliff_states())

    fig, axes = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 7.0), squeeze=False)
    for j, i in enumerate(cols):
        eps = all_alpha_episodes[i]
        z0 = float(z_grid[int(z_alpha_idx[i])])
        rets = np.asarray(eps["eps_return"], dtype=float)

        ax = axes[0, j]
        _draw_grid(ax, env, rf"$\alpha$={1 - alphas[i]:.2f} (code alpha={alphas[i]:g}),  $z_0$={z0:.2f}")
        _draw_policy_arrows(ax, env, policy[int(z_alpha_idx[i])], color="#444444")
        paths = eps.get("paths", [])
        colors = plt.cm.viridis(np.linspace(0.0, 0.9, max(1, len(paths))))
        for k, path in enumerate(paths):
            path = path[path < _n_cells(env)]  # drop FAIL/SINK states
            rc = np.array([env.from_state(int(s)) for s in path[: max_path_steps + 1]], dtype=float)
            jitter = (k - len(paths) / 2) * 0.035
            ax.plot(rc[:, 1] + jitter, rc[:, 0] + jitter, "-o", color=colors[k], lw=1.4, ms=3, alpha=0.8)
        ax.set_xlabel(rf"arrows: greedy action at $z_0$ · lines: {len(paths)} sample episodes "
                      f"(first {max_path_steps} steps)", fontsize=8)

        ax = axes[1, j]
        freq = np.asarray(eps["state_visits"], dtype=float)[: _n_cells(env)].reshape(env.height, env.width)
        im = ax.imshow(freq, cmap="magma_r", vmin=0)
        for r in range(env.height):
            for c in range(env.width):
                mark = " (cliff)" if env.to_state((r, c)) in cliff_states else ""
                ax.text(c, r, f"{freq[r, c]:.2f}{mark}", ha="center", va="center", fontsize=7,
                        color="white" if freq[r, c] > 0.6 * freq.max() else "black")
        ax.set_xticks(range(env.width))
        ax.set_yticks(range(env.height))
        ax.set_title(f"mean visits per episode (until goal), {rets.size} episodes\n"
                     f"mean return {rets.mean():.2f}, goal reached "
                     f"{100 * np.mean(eps['eps_goal_reached']):.0f}%\n"
                     f"discounted cliff entries {np.mean(eps['eps_discounted_cliff_falls']):.3f}", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.035)
    plt.tight_layout()
    _show_and_maybe_save(save_path)


def plot_policy_vs_budget(
    env,
    policy: np.ndarray,
    z_grid: np.ndarray,
    z_values=(0.0, 2.0, 5.0, 10.0, 20.0, 50.0),
    *,
    z_mapping: str = "floor",
    save_path: str | None = None,
) -> None:
    """
    Plot the greedy augmented policy argmax_a Q(z, s, a) at several budgets z.

    :param env: Unwrapped CliffWalk environment.
    :param policy: Greedy augmented policy, shape (z_dim, nS).
    :param z_grid: Discretized budget grid.
    :param z_values: Budgets to show; each is projected onto z_grid.
    :param z_mapping: Projection mode used to map z_values onto z_grid.
    :param save_path: Optional output path; the figure is also saved there.
    :return: None.
    """
    fig, axes = plt.subplots(1, len(z_values), figsize=(3.0 * len(z_values), 2.9), squeeze=False)
    for ax, zv in zip(axes[0], z_values):
        z_proj, zi = map_z_to_index(z_grid, float(zv), mode=z_mapping)
        _draw_grid(ax, env, f"z = {z_proj:.2f}", label_fontsize=8)
        _draw_policy_arrows(ax, env, policy[zi])
    fig.suptitle("Greedy policy argmax$_a$ Q(z, s, a) at several budgets z "
                 "(z ≤ 0: risk-neutral; large z: rewards are 'free')", fontsize=10)
    plt.tight_layout()
    _show_and_maybe_save(save_path)


def plot_grid_navigation(
    env,
    alphas,
    all_alpha_episodes: list,
    policy: np.ndarray,
    z_alpha_idx,
    z_grid: np.ndarray,
    *,
    show_alphas=None,
    z_mapping: str = "floor",
    fig_dir: str | None = None,
    fig_prefix: str = "",
) -> None:
    """
    Render the three CliffWalk navigation figures: layout, sampled trajectories, policy vs budget.

    :param env: Unwrapped CliffWalk environment.
    :param alphas: Risk levels matching all_alpha_episodes.
    :param all_alpha_episodes: Episode-stat dictionaries from simulate_policy, one per alpha.
    :param policy: Greedy augmented policy, shape (z_dim, nS).
    :param z_alpha_idx: Initial budget index per alpha.
    :param z_grid: Discretized budget grid.
    :param show_alphas: Subset of alphas to draw in the trajectory figure.
    :param z_mapping: Projection mode used for the policy-vs-budget figure.
    :param fig_dir: Optional directory where the figures are also saved as PNG.
    :param fig_prefix: File-name prefix for the algorithm-specific figures (e.g. "vi_").
    :return: None.
    """
    def _path(name):
        return None if fig_dir is None else os.path.join(fig_dir, f"{name}.png")

    plot_cliffwalk_layout(env, save_path=_path("cliffwalk_layout"))
    plot_grid_trajectories(env, alphas, all_alpha_episodes, policy, z_alpha_idx, z_grid,
                           show_alphas=show_alphas, save_path=_path(f"{fig_prefix}grid_trajectories"))
    plot_policy_vs_budget(env, policy, z_grid, z_mapping=z_mapping,
                          save_path=_path(f"{fig_prefix}grid_policy_vs_budget"))


# ---------------------------------------------------------------------------
# Single-alpha summary: reward, CVaR value, trajectories
# ---------------------------------------------------------------------------

def _mark_start_goal(ax, env, fontsize: float | None = 9) -> None:
    """Outline the S/G cells of an imshow grid; add boxed S/G letters unless fontsize is None."""
    from matplotlib.patches import Rectangle
    for state, label in ((env.start_state, "S"), (env.goal_state, "G")):
        r, c = env.from_state(state)
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="k", lw=1.5))
        if fontsize is not None:
            ax.text(c, r, label, ha="center", va="center", weight="bold", fontsize=fontsize,
                    bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))


def draw_shared_moves(ax, env, paths: list, min_share: float = 0.1, offset: float = 0.0,
                      color: str = "#ff4d4d", outline: str = "w") -> list:
    """
    Draw the moves the trips share. Exact routes rarely repeat under slips, so for each pair of
    neighbouring cells this counts the fraction of trips that step between them (either direction)
    at least once, and draws the pairs with at least min_share as lines of width proportional to it.

    :param ax: Matplotlib axes showing the grid.
    :param env: Unwrapped grid environment (from_state maps a state to (row, col)).
    :param paths: State-index arrays, one per trip; states >= the number of grid cells are skipped.
    :param min_share: Smallest fraction of trips a move must appear in to be drawn.
    :param offset: Added to cell coordinates (0 when cell centres are integers, 0.5 for extent (0, w, h, 0)).
    :param color: Line colour.
    :param outline: Colour of the line's outline.
    :return: Legend handles for the line widths at 10%, 50% and 100%.
    """
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D

    n = _n_cells(env)
    count: dict[tuple[int, int], int] = {}
    for path in paths:
        path = np.asarray(path)
        path = path[path < n]
        for e in {(min(a, b), max(a, b)) for a, b in zip(path[:-1].tolist(), path[1:].tolist()) if a != b}:
            count[e] = count.get(e, 0) + 1
    n_trips = max(len(paths), 1)

    def width(f: float) -> float:
        return 0.8 + 7.0 * f

    for (a, b), cnt in sorted(count.items(), key=lambda kv: kv[1]):  # thickest on top
        f = cnt / n_trips
        if f < min_share:
            continue
        (ra, ca), (rb, cb) = env.from_state(a), env.from_state(b)
        ax.plot([ca + offset, cb + offset], [ra + offset, rb + offset], "-", color=color, lw=width(f),
                solid_capstyle="round", path_effects=[pe.Stroke(linewidth=width(f) + 1.6, foreground=outline),
                                                      pe.Normal()])
    return [Line2D([], [], color=color, lw=width(f), label=f"{f:.0%}") for f in (0.1, 0.5, 1.0)]


def plot_vi_maps(env, maps: dict, paths: list, alpha: float, save_path: str, min_share: float = 0.1) -> None:
    """
    Four grid maps: reward per cell (numbers); optimal budget z*(s) per cell (numbers);
    max_a Q(s, z*(s), a) with the greedy action as an arrow; the moves between neighbouring cells shared by
    at least min_share of the trips, line width proportional to that share, over the CVaR value.

    :param env: Unwrapped grid environment (CliffWalkEnv or GridEnv).
    :param maps: Output of common.utils.cvar_state_maps (keys z, q, action, value; arrays of shape (nS,)).
    :param paths: State-index arrays from simulate_policy(record_paths=...).
    :param alpha: Risk level in the paper convention (tail mass; 1 = risk-neutral).
    :param save_path: Output PNG path.
    :param min_share: Smallest fraction of trips a move must appear in to be drawn.
    :return: None.
    """
    h, w, n = env.height, env.width, _n_cells(env)
    reward = env.R[:n, 0].reshape(h, w)
    z_star = np.asarray(maps["z"], dtype=float)[:n].reshape(h, w)
    q_star = np.asarray(maps["q"], dtype=float)[:n].reshape(h, w)
    value = np.asarray(maps["value"], dtype=float)[:n].reshape(h, w)
    fs = min(9.0, 110.0 / max(h, w))  # cell-label font size, shrinks with the grid

    fig, ax = plt.subplots(1, 4, figsize=(23, 5.6), layout="constrained")
    im = ax[0].imshow(reward, cmap="Reds_r")
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="reward")
    norm = im.norm
    for r in range(h):
        for c in range(w):
            txt = f"{reward[r, c] + 0.0:.1f}".removesuffix(".0")
            ax[0].text(c, r, txt, ha="center", va="center", fontsize=fs,
                       color="w" if norm(reward[r, c]) < 0.4 else "k")

    # Optimal budget z*(s) = -VaR when starting from s
    im = ax[1].imshow(z_star, cmap="cividis")
    fig.colorbar(im, ax=ax[1], shrink=0.8, label=r"$z^*(s) = -\mathrm{VaR}_\alpha$ from cell")
    norm = im.norm
    for r in range(h):
        for c in range(w):
            ax[1].text(c, r, f"{z_star[r, c]:.1f}", ha="center", va="center", fontsize=fs,
                       color="w" if norm(z_star[r, c]) < 0.5 else "k")

    # max_a Q(s, z*(s), a) and the greedy action at that budget
    im = ax[2].imshow(q_star, cmap="magma")
    fig.colorbar(im, ax=ax[2], shrink=0.8, label=r"$\max_a Q(s, z^*(s), a)$")
    norm = im.norm
    actions = np.asarray(maps["action"])
    for st in range(n):
        r, c = env.from_state(st)
        if st != env.goal_state:  # arrow in the upper part of the cell
            dx, dy = (0.7 * v for v in _ARROW_OFFSETS[int(actions[st])])
            ax[2].annotate("", xy=(c + dx, r - 0.12 + dy), xytext=(c - dx, r - 0.12 - dy),
                           arrowprops=dict(arrowstyle="->", color="#40e0ff", lw=1.4))
        ax[2].text(c, r + 0.3, f"{round(q_star[r, c], 1) + 0.0:.1f}", ha="center", va="center", fontsize=0.75 * fs,
                   color="w" if norm(q_star[r, c]) < 0.5 else "k")

    im = ax[3].imshow(value, cmap="viridis")
    fig.colorbar(im, ax=ax[3], shrink=0.8, label=r"CVaR$_\alpha$ from cell")
    handles = draw_shared_moves(ax[3], env, paths, min_share=min_share)
    ax[3].legend(handles=handles, title="share of trips", loc="upper left", bbox_to_anchor=(1.0, 0.0),
                 fontsize=8, title_fontsize=8, frameon=False)

    titles = ("Reward", rf"Optimal budget $z^*$ ($\alpha$ = {alpha:g})",
              r"Optimal $Q$ at $z^*$, greedy action",
              rf"Moves used by $\geq${min_share:.0%} of {len(paths)} trips")
    for a, t in zip(ax, titles):
        _mark_start_goal(a, env, fontsize=None if a in (ax[0], ax[1], ax[2]) else max(fs + 2, 7))  # keep numbers visible
        a.set_title(t, fontsize=12)
        a.set_xticks([])
        a.set_yticks([])
    save_current_figure(save_path)
