"""
Interactive trajectory viewer: the MDP grid of tile_overview.png with the moves the simulated trips
share drawn on top, one frame per risk level, and a slider over alpha.

Reads what scripts/run_value_iteration.py saved in results/<grid>/ (alpha*/trips.npz, metrics.csv),
so value iteration does not rerun. Writes:
  results/<grid>/trajectories/alpha<a>.png   one frame per alpha (code convention in the file name)
  results/<grid>/trajectories.html           self-contained page with the frames and an alpha slider

    python -m deepglobe.trajectory_viewer --tile 331533
"""

import argparse
import base64
import csv
import glob
import html
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common.plotting import draw_shared_moves
from deepglobe import terrain as T
from deepglobe.build_config import draw_mdp_grid
from environments.grid import GridEnv, deepglobe_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_trips(path: str) -> list[np.ndarray]:
    """trips.npz -> one state-index array per trip."""
    with np.load(path) as d:  # read each array once: indexing the NpzFile decompresses it again every time
        states, s = d["paths"], d["path_start"]
    return np.split(states, s[1:-1])


def render_frame(env, names, colors, paths, row: dict, min_share: float) -> bytes:
    """One alpha: MDP grid, shared moves, start/goal, legend. Returns PNG bytes (fixed pixel size)."""
    fig, ax = plt.subplots(figsize=(6.4, 7.6))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.17)  # fixed layout: same frame every alpha
    present = draw_mdp_grid(ax, env, names, colors)
    widths = draw_shared_moves(ax, env, paths, min_share=min_share, offset=0.5, color="k", outline="w")
    for state, lab in ((env.start_state, "S"), (env.goal_state, "G")):
        r, c = env.from_state(state)
        ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", weight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="k", lw=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(rf"$\alpha$ = {float(row['alpha_paper']):g}" "\n"
                 f"goal {float(row['success_rate']):.1%} · water {float(row['water_rate']):.1%} · "
                 f"CVaR {float(row['cvar']):.2f}", fontsize=11)
    terrain = [Patch(fc=colors[i] / 255.0, ec="k", label=names[i].replace("_", " ")) for i in present]
    terrain.append(Patch(fc="w", ec="red", hatch="xxx", label="hazard"))
    fig.legend(handles=terrain, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=3, fontsize=8, frameon=False)
    fig.legend(handles=widths, title=f"share of {len(paths)} trips (moves ≥ {min_share:.0%})", loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, title_fontsize=8, frameon=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)  # no tight bbox: every frame has the same size
    plt.close(fig)
    return buf.getvalue()


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 24px; color: #222; }}
 .wrap {{ display: flex; gap: 28px; align-items: flex-start; flex-wrap: wrap; }}
 img {{ width: 640px; max-width: 100%; height: auto; border: 1px solid #ddd; }}
 input[type=range] {{ width: 640px; max-width: 100%; }}
 .ticks {{ display: flex; justify-content: space-between; width: 640px; max-width: 100%; font-size: 12px; color: #666; }}
 table {{ border-collapse: collapse; font-size: 13px; }}
 td, th {{ padding: 3px 10px; text-align: right; border-bottom: 1px solid #eee; }}
 tr.on {{ background: #fff3c4; font-weight: 600; }}
 tr {{ cursor: pointer; }}
 .note {{ font-size: 12px; color: #666; max-width: 640px; }}
</style></head><body>
<h2>{title}</h2>
<div class="wrap">
 <div>
  <img id="frame" alt="trajectories">
  <div><label for="s"><b>&alpha; = <span id="a"></span></b> (tail mass; 1 = risk-neutral, smaller = more risk-averse)</label></div>
  <input id="s" type="range" min="0" max="{last}" step="1" value="0">
  <div class="ticks">{ticks}</div>
  <p class="note">Black lines: moves between neighbouring cells made by at least {min_share:.0%} of the
  {n_trips} simulated trips, width proportional to that share. Exact routes rarely repeat under slips,
  so this shows where trajectories overlap. Use the slider or the arrow keys.</p>
 </div>
 <table><thead><tr><th>&alpha;</th><th>z0</th><th>CVaR (VI)</th><th>CVaR (trips)</th><th>mean R</th>
 <th>goal</th><th>water</th><th>steps</th></tr></thead><tbody id="rows">{rows}</tbody></table>
</div>
<script>
const frames = {frames};
const alphas = {alphas};
const s = document.getElementById("s"), img = document.getElementById("frame"), a = document.getElementById("a");
const rows = document.querySelectorAll("#rows tr");
function show(i) {{
  s.value = i; img.src = "data:image/png;base64," + frames[i]; a.textContent = alphas[i];
  rows.forEach((r, k) => r.classList.toggle("on", k === i));
}}
s.addEventListener("input", () => show(+s.value));
rows.forEach((r, k) => r.addEventListener("click", () => show(k)));
show(0);
</script></body></html>
"""


def build_viewer(results_dir: str, env, min_share: float = 0.1, data_dir: str | None = None) -> str:
    """
    Render one frame per alpha found in results_dir and write trajectories.html next to them.

    :param results_dir: results/<grid> folder written by run_value_iteration.py.
    :param env: Unwrapped GridEnv built from the same labeled config.
    :param min_share: Smallest fraction of trips a move must appear in to be drawn.
    :param data_dir: DeepGlobe dataset root (default: kagglehub cache), for class colours.
    :return: Path of the HTML page.
    """
    names, colors = T.load_class_table(os.path.join(T.dataset_path(data_dir), "class_dict.csv"))
    with open(os.path.join(results_dir, "metrics.csv")) as f:
        metrics = {f"{float(r['alpha']):g}": r for r in csv.DictReader(f)}
    found = {os.path.basename(d)[len("alpha"):] for d in glob.glob(os.path.join(results_dir, "alpha*"))
             if os.path.isfile(os.path.join(d, "trips.npz"))}
    keys = sorted(found & metrics.keys(), key=float)  # code alpha ascending = risk-neutral first
    if not keys:
        raise SystemExit(f"no alpha*/trips.npz with a metrics.csv row in {results_dir}")

    frame_dir = os.path.join(results_dir, "trajectories")
    os.makedirs(frame_dir, exist_ok=True)
    frames, n_trips = [], 0
    for k in keys:
        paths = load_trips(os.path.join(results_dir, f"alpha{k}", "trips.npz"))
        n_trips = len(paths)
        png = render_frame(env, names, colors, paths, metrics[k], min_share)
        with open(os.path.join(frame_dir, f"alpha{k}.png"), "wb") as f:
            f.write(png)
        frames.append(base64.b64encode(png).decode())

    alphas = [f"{float(metrics[k]['alpha_paper']):g}" for k in keys]
    rows = "".join(
        "<tr><td>{a}</td><td>{z0:.2f}</td><td>{cv:.2f}</td><td>{ct:.2f}</td><td>{mr:.2f}</td>"
        "<td>{g:.1%}</td><td>{w:.1%}</td><td>{st:.1f}</td></tr>".format(
            a=a, z0=float(m["z0"]), cv=float(m["cvar_vi"]), ct=float(m["cvar"]), mr=float(m["mean_return"]),
            g=float(m["success_rate"]), w=float(m["water_rate"]), st=float(m["mean_steps_to_goal"]))
        for a, m in zip(alphas, (metrics[k] for k in keys)))
    title = f"{os.path.basename(os.path.normpath(results_dir))}: trajectories by risk level"
    page = PAGE.format(title=html.escape(title), last=len(keys) - 1, min_share=min_share, n_trips=n_trips,
                       ticks="".join(f"<span>{a}</span>" for a in alphas), rows=rows,
                       frames="[" + ",".join(f'"{b}"' for b in frames) + "]",
                       alphas="[" + ",".join(f'"{a}"' for a in alphas) + "]")
    out = os.path.join(results_dir, "trajectories.html")
    with open(out, "w") as f:
        f.write(page)
    return out


def main():
    p = argparse.ArgumentParser(description="Alpha-slider trajectory viewer for a value-iteration results folder.")
    p.add_argument("--tile", required=True, help="DeepGlobe tile id, e.g. 331533 or 331533_10x10.")
    p.add_argument("--results-dir", default=None, help="Default: results/<config name>.")
    p.add_argument("--min-share", type=float, default=0.1,
                   help="Draw a move if at least this fraction of trips use it (default 0.1).")
    p.add_argument("--data-dir", default=None, help="DeepGlobe dataset root (default: kagglehub cache).")
    args = p.parse_args()
    config = deepglobe_config(args.tile)
    results_dir = args.results_dir or os.path.join(REPO, "results", os.path.splitext(os.path.basename(config))[0])
    out = build_viewer(results_dir, GridEnv(config), args.min_share, args.data_dir)
    print(f"Wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
