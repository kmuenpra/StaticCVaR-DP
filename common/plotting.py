import numpy as np
import matplotlib.pyplot as plt
from common.utils import sweep_outer_opt_over_alphas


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


def plot_cvar_performance_and_return(
        alphas: list,
        rollouts: list,
        return_stats: dict = None,
        ylim: tuple[float, float] | None = None
) -> None:
    """
    Plot return distributions and empirical CVaR markers across risk levels.

    :param alphas: Risk levels corresponding to rollout collections.
    :param rollouts: List of episodic statistics dictionaries, one per alpha.
    :param return_stats: Optional summary dictionary containing empirical CVaR series.
    :param ylim: Optional y-axis limits as (ymin, ymax).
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
    plt.show()


def plot_cliff_falls_vs_alpha(
        alphas: list,
        all_alpha_episodes: list
) -> None:
    """
    Plot discounted cliff entries as a function of risk level.

    :param alphas: Risk levels corresponding to episode collections.
    :param all_alpha_episodes: List of episodic statistics dictionaries, one per alpha.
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
    plt.show()


def plot_empirical_results(
    *,
    alphas,
    all_alpha_episodes,
    rollout_statistics: dict,
) -> None:
    """
    Render the standard empirical evaluation plots.

    :param alphas: Risk levels corresponding to evaluated policies.
    :param all_alpha_episodes: Episode-stat dictionaries for each risk level.
    :param rollout_statistics: Summary statistics computed from rollout data.
    :return: None.
    """
    plot_cvar_performance_and_return(alphas, all_alpha_episodes, return_stats=rollout_statistics)

    plot_cliff_falls_vs_alpha(alphas, all_alpha_episodes)
