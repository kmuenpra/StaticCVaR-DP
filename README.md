# Setup

This code builds on the original implementation of:

> Aneri Muni, Vincent Taboga, Esther Derman, Pierre-Luc Bacon, Erick Delage. **Reward Redistribution for CVaR MDPs using a Bellman Operator on L-infinity.** ICML 2026. [arXiv:2602.03778](https://arxiv.org/abs/2602.03778)

```bibtex
@article{muni2026reward,
  title      = {Reward Redistribution for {CV}aR {MDP}s using a Bellman Operator on L-infinity},
  author     = {Muni, Aneri and Taboga, Vincent and Derman, Esther and Bacon, Pierre-Luc and Delage, Erick},
  conference = {Forty-third International Conference on Machine Learning (ICML)},
  year       = {2026}
}
```

Run every command from the repo root, in a terminal with conda available (Anaconda Prompt, or any Linux/macOS shell).

## 1. Install

```
conda create -n staticcvar python=3.10 -y
```
Creates an isolated Python 3.10 environment.

```
conda activate staticcvar
```
Switches the terminal to that environment (repeat in every new terminal).

```
pip install -r requirements.txt
```
Installs numpy, gymnasium, matplotlib and kagglehub.

```
pip install -e .
```
Makes the repo packages (`environments`, `algos`, `common`, `configs`) importable.

## 2. DeepGlobe → CVaR MDP

```
 ┌──────────────────────────────┐
 │ 1. DeepGlobe dataset         │  kagglehub cache (~/.cache/kagglehub)
 └──────────────┬───────────────┘
                │  python -m deepglobe.build_config
                ▼
 ┌──────────────────────────────┐     ┌──────────────────────────────┐
 │ 2. Grid config (the map)     │◀────│ deepglobe/class_params.csv   │
 │ environments/grid_configs/   │     │ reward, slip, hazard / label │
 │   deepglobe_<id>_<H>x<W>.json│     └──────────────────────────────┘
 └──────────────┬───────────────┘
                │  python scripts/run_value_iteration.py --tile <id>
                ▼                     (alphas, gamma, z-grid: configs/config.py)
 ┌──────────────────────────────┐
 │ 3. CVaR policy + figures     │  results/<grid>/  (VI)
 └──────────────────────────────┘
```

### 2.1 Download the dataset (once, about 3 GB)

Save a Kaggle API token as `kaggle.json` in the `.kaggle` folder of your home directory, then:

```
python -c "import kagglehub; print(kagglehub.dataset_download('balraj98/deepglobe-land-cover-classification-dataset'))"
```

The run scripts read the satellite images and label colours from this download.

### 2.2 Run one example

The 15 test maps are already in `environments/grid_configs/`, so nothing needs converting. This solves tile 989499 for the risk-neutral policy (`--alpha 0`) and nine risk-averse levels, about 5 minutes:

```
python scripts/run_value_iteration.py --tile 989499 --z-min -10 --z-max 210 --z-dim 1101 --alpha 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
```

When it finishes, the terminal prints a metrics table and everything is saved in `results/deepglobe_989499_10x10/`:

| File | What it shows |
|---|---|
| `trajectories.html` | Open in a browser. Drag the slider over α to see the routes change. |
| `metrics.csv` | Per α: empirical CVaR (95% interval), mean return, success rate, water-entry rate, steps to goal. |
| `tile_overview.png` | Satellite image, land-cover mask and the 10×10 MDP grid. |
| `alpha<a>/vi_maps.png` | Reward, optimal budget z\*, greedy policy and trajectories for that α. |
| `alpha<a>/trips.npz` | All 5000 simulated trips (returns, paths, goal and water flags). |

Notes:
- `--alpha` uses the code convention: `0` is risk-neutral and `0.9` is the paper's α = 0.1.
- Ignore the z-grid warning: rewards are ≤ 0, so only z ≥ 0 is used.
- To run another map, replace `989499` with any tile id from the table below.

### 2.3 Test studies

15 maps, one per tile: `environments/grid_configs/deepglobe_<id>_10x10.json` (50 m × 50 m, 5 m cells). The start and goal in each config are chosen so that the risk-averse route differs from the risk-neutral one.

| Tile id | Start (row, col) | Goal (row, col) |
|---|---|---|
| 855 | (2, 9) | (8, 6) |
| 149624 | (0, 1) | (9, 6) |
| 255876 | (4, 9) | (3, 1) |
| 331533 | (9, 0) | (0, 7) |
| 397137 | (9, 1) | (7, 8) |
| 402002 | (5, 5) | (0, 1) |
| 442329 | (0, 9) | (4, 4) |
| 444902 | (9, 3) | (5, 9) |
| 496948 | (0, 7) | (5, 3) |
| 512669 | (8, 0) | (1, 6) |
| 586670 | (1, 8) | (7, 5) |
| 651312 | (6, 2) | (1, 4) |
| 799523 | (4, 0) | (0, 6) |
| 989499 | (0, 5) | (9, 9) |
| 990619 | (1, 5) | (9, 7) |

989499 and 442329 set water to −20 in their config (all others use −10 from the CSV).

### 2.4 Convert a new tile (optional)

```
python -m deepglobe.find_tiles --top 10
```
A tile id is the number in the dataset's `train/<id>_sat.jpg` file names. This command ranks the tiles that contain some water by how many land-cover labels they mix, so pick an id from the `tile` column.

```
python -m deepglobe.build_config --tile 331533 --window 800 1700 100 --grid 10 10
```
Uses only the 100×100-pixel square at row 800, column 1700 (50 m × 50 m at 0.5 m/pixel) and writes `environments/grid_configs/deepglobe_331533_10x10.json` (5 m cells). The crop is stored in the config as `"tile"` and `"window": [row, col, size]`, so names stay short; there is one config per tile and grid size. Without `--window` the whole 1.2 km tile is used.

### 2.5 Where to set things

| What | Where |
|---|---|
| Reward, slip, hazard flag per label | `deepglobe/class_params.csv` (shared by all DeepGlobe configs) |
| Start, goal (`[row, col]`), hazard threshold | `start`, `goal`, `hazard_thresh` in the grid-config JSON |
| Risk levels alpha, gamma, z-grid | `configs/config.py` (`alphas`, `gamma`, `z_min`, `z_max`, `z_dim`) |

Code `alpha` = 1 − paper α: `0` is risk-neutral, `0.99` is very risk-averse.

### 2.6 Run the CVaR MDP on one map

```
python scripts/run_value_iteration.py --tile <id> [optional flags]
```

| Optional flag | Default | Meaning |
|---|---|---|
| `--tile ID` | | A study's tile id such as `331533` (or `331533_10x10` to pick a grid size) |
| `--z-dim N` | 501 | Budget-grid points; more is more accurate but slower (the paper uses 5001) |
| `--z-min`, `--z-max` | -110, 110 | Budget-grid range; must cover ±max\|r\|/(1−γ) (the script warns if not) |
| `--tol` | 1e-4 | Value iteration stops when a sweep changes no Q-value by more than this; `1e-2` takes about half as many sweeps |
| `--z-mapping` | floor | `floor` gives a lower bound on CVaR, `ceil` an upper bound |
| `--gamma` | 0.95 | Discount factor |
| `--alpha A [A ...]` | 0.95 | Risk level(s), code convention; one `alpha<A>/` folder each |
| `--num-simulations` | 5000 | Rollouts per alpha for the empirical CVaR and plots |
| `--max-steps` | 500 | Step limit per rollout (a rollout stops at the goal) |
| `--seed` | 1 | Random seed |
| `--min-share` | 0.1 | Trajectory map: draw a move between neighbouring cells if at least this share of trips use it (line width = share) |
| `--results-dir DIR` | `results/<grid>` | Output folder |
| `--grid-config PATH` | | Any grid-config JSON, instead of `--tile` |

### 2.7 Risk-neutral baseline

```
python scripts/run_mdp_baseline.py --tile 331533
```
Standard value iteration on the expected discounted return: no budget `z`, no `--alpha`. Takes `--tile` or `--grid-config` (default: CliffWalk), plus `--gamma`, `--tol`, `--seed`, `--num-simulations`, `--max-steps`, `--min-share` and `--results-dir`, with the same defaults as above. Saves to `results/<grid>/mdp/`: `mdp_maps.png` (value and greedy policy | moves shared by the trips), `trips.npz` and `metrics.csv` in the same formats. Its policy and metrics match the `--alpha 0` run of `run_value_iteration.py`.

## 3. Results

### Trajectories and policy

![Trajectories and greedy policy for two test maps](figures/deepglobe_windows/policy_989499_255876_goal8-4.png)

Tile 989499 (top) and tile 255876 with the goal moved to (8, 4) (bottom), for the risk-neutral policy, α = 0.5 and α = 0.1. In each pair, the left panel shows the moves made by at least 10% of 5000 trips. The right panel shows the greedy action at z\*(s) over max_a Q(s, z\*, a): lighter cells have less tail cost, and water cells are outlined in blue. As α decreases, the route moves away from the water. On the bottom map at α = 0.1 the agent is overly cautious and circles near the start instead of reaching the goal.

```
python -m deepglobe.plot_policy_pairs 989499 environments/grid_configs/variants/deepglobe_255876_10x10_goal8-4.json
```

### Metrics vs risk level

![Return, distance to goal, water-entry rate and steps to goal vs alpha](figures/deepglobe_windows/metrics_vs_alpha.png)

All 15 test maps pooled. Lowering α cuts the worst returns and the water-entry rate at little cost to the mean return. The price is longer trips, and below α ≈ 0.4 some trips stop short of the goal.

```
python -m deepglobe.plot_summary
```

## Appendix: DeepGlobe labels

The 7 labels in the dataset's `class_dict.csv`. Avg. share is over the 803 train tiles. Reward, slips and hazard are the current values in `deepglobe/class_params.csv`. Side slip applies to each of the two perpendicular directions; the intended move gets 1 − 2·side − back.

| Label | Mask colour (RGB) | Covers | Avg. share | Reward | Side slip | Back slip | Hazard |
|---|---|---|---|---|---|---|---|
| `urban_land` | cyan (0, 255, 255) | built-up areas, roads, buildings | 10.8% | −1.0 | 0.05 | 0.05 | no |
| `agriculture_land` | yellow (255, 255, 0) | farms, cropland, orchards, plantations | 57.7% | −1.2 | 0.10 | 0 | no |
| `rangeland` | magenta (255, 0, 255) | green land that isn't forest or farm, such as grass and shrubs | 8.5% | −1.1 | 0.08 | 0 | no |
| `forest_land` | green (0, 255, 0) | land with substantial tree cover | 11.2% | −1.3 | 0.12 | 0.08 | no |
| `water` | blue (0, 0, 255) | rivers, lakes, ponds, wetlands, sea | 3.3% | **−10** | 0.20 | 0 | yes |
| `barren_land` | white (255, 255, 255) | bare rock, sand, beach, mountains, no vegetation | 8.5% | −1.1 | 0.15 | 0 | no |
| `unknown` | black (0, 0, 0) | clouds and unlabelled areas | 0.1% | **−5** | 0.15 | 0 | yes |
