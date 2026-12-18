"""
Build a GridEnv config from one DeepGlobe train tile.

    python -m deepglobe.build_config [--tile ID [ID ...] | --seed N] [--grid H W] [--window ROW COL SIZE]

Writes environments/grid_configs/deepglobe_<id>_<H>x<W>.json, plus maps (.npz) and figures
in figures/deepglobe_<id>_<H>x<W>/. With --window, only the SIZE x SIZE pixel square at (ROW, COL)
is used (0.5 m/pixel); the config stores it as `tile` and `window`. One config per tile and grid size:
building another window of the same tile at the same size overwrites it.
Run value iteration with --tile <id> or --grid-config <json>.
The JSON points to class_params.csv (`label_params`), which GridEnv reads at load: edit the CSV to change
per-label rewards, slips and hazard flags for every config; a `label_*` block in one JSON overrides it for that tile.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from common.plotting import save_current_figure
from deepglobe import terrain as T

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def config_name(tile, grid):
    """deepglobe_<tile>_<H>x<W>"""
    return f"deepglobe_{tile}_{grid[0]}x{grid[1]}"


def config_source(config):
    """(tile, window) a labeled GridConfig was cut from, or None if it does not record a DeepGlobe tile."""
    tile = getattr(config, "tile", None)
    return (str(tile), None if config.window is None else tuple(config.window)) if tile else None


def _crop(img, window):
    """Pixel square (row, col, size) of an image; whole image if window is None."""
    if window is None:
        return img
    r, c, s = window
    if r < 0 or c < 0 or r + s > img.shape[0] or c + s > img.shape[1]:
        raise ValueError(f"window {window} lies outside the {img.shape[0]}x{img.shape[1]} tile")
    return img[r:r + s, c:c + s]


def _decorate(ax, terrain, gh, gw, title):
    """Cell grid, hazard hatching, S/G labels."""
    for r in range(gh + 1):
        ax.axhline(r, color="w", lw=0.3)
    for c in range(gw + 1):
        ax.axvline(c, color="w", lw=0.3)
    for r, c in np.argwhere(terrain["hazard"]):
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, hatch="xxx", edgecolor="red", lw=0))
    for key, lab in (("start", "S"), ("goal", "G")):
        r, c = terrain[key]
        ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold", color="k",
                bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_maps(tile, sat, labels, colors, names, fractions, terrain, fig_dir):
    gh, gw, k = fractions.shape
    ext = (0, gw, gh, 0)  # cell units, row 0 at top
    step = max(1, sat.shape[0] // 600)  # downsample only large images
    cmap = ListedColormap(colors / 255.0)
    legend = [Patch(fc=colors[i] / 255.0, ec="k", label=n) for i, n in enumerate(names)]

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    ax[0].imshow(sat[::step, ::step], extent=ext)
    ax[1].imshow(colors[labels[::step, ::step]].astype(np.uint8), extent=ext)
    ax[2].imshow(fractions.argmax(-1), cmap=cmap, vmin=-0.5, vmax=k - 0.5, extent=ext)
    for a, t in zip(ax, (f"satellite {tile}", "decoded mask", f"dominant class per cell ({gh}x{gw})")):
        _decorate(a, terrain, gh, gw, t)
    fig.legend(handles=legend, loc="lower center", ncol=len(names), fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    save_current_figure(os.path.join(fig_dir, "tile_classes.png"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
    ax[0].imshow(sat[::step, ::step], extent=ext)
    im = ax[0].imshow(terrain["reward"], cmap="magma", alpha=0.65, extent=ext)
    fig.colorbar(im, ax=ax[0], fraction=0.046, label=r"reward $r(s)=\sum_k \pi_k(s)\,r_k$")
    im = ax[1].imshow(terrain["slip"], cmap="Blues", extent=ext)
    fig.colorbar(im, ax=ax[1], fraction=0.046, label=r"total slip $\sum_k \pi_k(s)\,(2\,side_k + back_k)$")
    _decorate(ax[0], terrain, gh, gw, "reward over satellite (red hatch: hazard)")
    _decorate(ax[1], terrain, gh, gw, "total slip probability (2 side + back)")
    plt.tight_layout()
    save_current_figure(os.path.join(fig_dir, "terrain_config.png"))


def draw_mdp_grid(ax, env, names, colors, hazard=True):
    """
    Draw a labeled GridEnv as cells coloured by their dominant land-cover class, hazards hatched red.
    Axes run in cell units with row 0 at the top, so cell (r, c) is centred at (c + 0.5, r + 0.5).

    :param ax: Matplotlib axes.
    :param env: Unwrapped GridEnv built from a labeled config.
    :param names: Class names from class_dict.csv.
    :param colors: (K, 3) RGB colours from class_dict.csv.
    :param hazard: Hatch the hazard cells.
    :return: Indices into names of the classes that dominate at least one cell.
    """
    gh, gw = env.height, env.width
    color_of = dict(zip(names, colors))
    dominant = np.asarray(env.config.labels, dtype=float).argmax(-1)
    cell_rgb = np.array([color_of[n] for n in env.config.label_names])[dominant]
    ax.imshow(cell_rgb.astype(np.uint8), extent=(0, gw, gh, 0))
    for r in range(gh + 1):
        ax.axhline(r, color="0.35", lw=0.4)
    for c in range(gw + 1):
        ax.axvline(c, color="0.35", lw=0.4)
    for r, c in np.argwhere(env.hazard) if hazard else []:
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False, hatch="xxx", edgecolor="red", lw=0))
    return sorted({names.index(env.config.label_names[k]) for k in np.unique(dominant)})


def plot_tile_mdp(tile, env, save_path, data_dir=None, window=None):
    """
    Satellite image | land-cover mask | MDP grid (dominant class per cell, hazards hatched), one legend.

    :param tile: DeepGlobe train tile id.
    :param env: Unwrapped GridEnv built from that tile's labeled config.
    :param save_path: Output PNG path.
    :param data_dir: Dataset root (default: kagglehub cache).
    :param window: Pixel square (row, col, size) the config was built from, or None for the whole tile.
    """
    root = T.dataset_path(data_dir)
    names, colors = T.load_class_table(os.path.join(root, "class_dict.csv"))
    labels, _ = T.decode_mask(os.path.join(root, "train", f"{tile}_mask.png"), colors,
                              unknown=names.index("unknown"))
    sat = np.asarray(Image.open(os.path.join(root, "train", f"{tile}_sat.jpg")).convert("RGB"))
    labels, sat = _crop(labels, window), _crop(sat, window)
    gh, gw = env.height, env.width
    ch, cw = labels.shape[0] // gh, labels.shape[1] // gw  # cells drop the remainder pixels, as in class_fractions
    step = max(1, labels.shape[0] // 600)
    sat = sat[: gh * ch: step, : gw * cw: step]
    labels = labels[: gh * ch: step, : gw * cw: step]

    ext = (0, gw, gh, 0)  # cell units, row 0 at top
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.6))
    ax[0].imshow(sat, extent=ext)
    ax[1].imshow(colors[labels].astype(np.uint8), extent=ext)
    draw_mdp_grid(ax[2], env, names, colors)
    for a, title in zip(ax, ("Satellite", "Land-cover mask", f"MDP grid ({gh}x{gw})")):
        for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
            r, c = env.from_state(state)
            a.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))
        a.set_title(title, fontsize=12)
        a.set_xticks([])
        a.set_yticks([])

    present = [i for i in range(len(names)) if np.any(labels == i)]
    legend = [Patch(fc=colors[i] / 255.0, ec="k", label=names[i].replace("_", " ")) for i in present]
    legend.append(Patch(fc="w", ec="red", hatch="xxx", label="hazard"))
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=10, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    save_current_figure(save_path)


def main():
    p = argparse.ArgumentParser(description="DeepGlobe tile -> GridEnv JSON config.")
    p.add_argument("--data-dir", default=None, help="Dataset root (default: kagglehub cache).")
    p.add_argument("--tile", nargs="+", default=None, help="Train tile id(s) (default: one random by --seed).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid", type=int, nargs=2, default=(24, 24), metavar=("H", "W"))
    p.add_argument("--params", default=os.path.join(HERE, "class_params.csv"))
    p.add_argument("--hazard-thresh", type=float, default=0.5)
    p.add_argument("--window", type=int, nargs=3, default=None, metavar=("ROW", "COL", "SIZE"),
                   help="Use only this SIZE x SIZE pixel square of the tile (0.5 m/pixel; 100 = 50 m).")
    args = p.parse_args()
    if args.window and len(args.tile or []) != 1:
        p.error("--window needs exactly one --tile")

    root = T.dataset_path(args.data_dir)
    names, colors = T.load_class_table(os.path.join(root, "class_dict.csv"))
    tiles = sorted(os.path.basename(f)[: -len("_mask.png")]
                   for f in glob.glob(os.path.join(root, "train", "*_mask.png")))
    for tile in args.tile or [tiles[np.random.default_rng(args.seed).integers(len(tiles))]]:
        build(root, names, colors, tile, args)


def build(root, names, colors, tile, args):
    """One tile -> JSON config, maps.npz and figures."""
    name = config_name(tile, args.grid)
    out = os.path.join(REPO, "environments", "grid_configs", f"{name}.json")
    fig_dir = os.path.join(REPO, "figures", name)
    os.makedirs(fig_dir, exist_ok=True)

    labels, unmatched = T.decode_mask(os.path.join(root, "train", f"{tile}_mask.png"),
                                      colors, unknown=names.index("unknown"))
    sat = np.asarray(Image.open(os.path.join(root, "train", f"{tile}_sat.jpg")).convert("RGB"))
    labels, sat = _crop(labels, args.window), _crop(sat, args.window)
    fractions = T.class_fractions(labels, len(names), tuple(args.grid))
    params = T.class_params(args.params, names)
    terrain = T.build_terrain(fractions, params, args.hazard_thresh)
    label_params = os.path.relpath(os.path.abspath(args.params), REPO).replace(os.sep, "/")
    T.to_grid_config(fractions, names, label_params, terrain, args.hazard_thresh,
                     tile=tile, window=args.window).to_json(out)

    np.savez(os.path.join(fig_dir, "maps.npz"), class_fractions=fractions, class_names=names,
             reward=terrain["reward"], slip=terrain["slip"], hazard=terrain["hazard"],
             start=terrain["start"], goal=terrain["goal"], tile_id=tile,
             window=np.asarray(args.window if args.window else [], dtype=int))
    plot_maps(tile, sat, labels, colors, names, fractions, terrain, fig_dir)

    r_max = float(-terrain["reward"].min())
    share = {n: round(float(v), 3) for n, v in zip(names, fractions.mean((0, 1)))}
    print(f"tile {tile} | class shares {share}")
    print(f"unmatched pixels {unmatched:.4%} (counted as unknown) | hazard cells {int(terrain['hazard'].sum())}"
          f" | start {terrain['start']} goal {terrain['goal']}")
    print(f"max|r| = {r_max:.3f} -> z-grid needs about +-{r_max / 0.1:.0f} (gamma 0.9), "
          f"+-{r_max / 0.05:.0f} (gamma 0.95)")
    print(f"config  {out}\nfigures {fig_dir}")


if __name__ == "__main__":
    main()
