# Setup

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

## 2. Smoke test (CliffWalk, about 10 s)

```
python scripts/run_value_iteration.py --z-dim 201 --num-simulations 200 --results-dir results/smoke_vi
```
Runs value iteration at `alpha=0.8` and saves `vi_maps.png` to `results/smoke_vi/alpha0.8/`.

```
python scripts/run_q_learning.py --z-dim 201 --num-simulations 200 --num-episodes 2000 --fig-dir figures/smoke_ql
```
Runs the Q-learning version with the same small settings.

Full runs: drop the small flags (default `z_dim=501`). Add `--z-dim 5001` to match the paper; that takes several minutes.

## 3. DeepGlobe → CVaR MDP (optional, about 3 GB of data)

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

### 3.1 Load the dataset

Save a Kaggle API token as `kaggle.json` in the `.kaggle` folder of your home directory, then:

```
python -c "import kagglehub; print(kagglehub.dataset_download('balraj98/deepglobe-land-cover-classification-dataset'))"
```

### 3.2 Convert a tile into a grid config

```
python -m deepglobe.find_tiles --top 10
```
A tile id is the number in the dataset's `train/<id>_sat.jpg` file names. This command ranks the tiles that contain some water by how many land-cover labels they mix, so pick an id from the `tile` column; `533952` is the top-ranked one.

```
python -m deepglobe.build_config --tile 533952 --grid 12 12
```
Writes `environments/grid_configs/deepglobe_533952_12x12.json`.

### 3.3 Where to set things

| What | Where |
|---|---|
| Reward, slip, hazard flag per label | `deepglobe/class_params.csv` (shared by all DeepGlobe configs) |
| Start, goal (`[row, col]`), hazard threshold | `start`, `goal`, `hazard_thresh` in the grid-config JSON |
| Risk levels alpha, gamma, z-grid | `configs/config.py` (`alphas`, `gamma`, `z_min`, `z_max`, `z_dim`) |

Code `alpha` = 1 − paper α: `0` is risk-neutral, `0.99` is very risk-averse.

### 3.4 Run the CVaR MDP on one map

```
python scripts/run_value_iteration.py --tile 533952 --alpha 0 0.5 0.9
```
Solves the map once, then for each `--alpha` picks the optimal initial budget and rolls out the policy. Figures go to `results/deepglobe_533952_12x12/`:
- `tile_overview.png`: satellite image, land-cover mask and MDP grid (hazards hatched).
- `alpha<alpha>/vi_maps.png`: reward per cell; optimal budget z* per cell (= −VaR when starting there); max_a Q at z* with the greedy action as an arrow; sample trajectories over the CVaR value map.

`scripts/run_q_learning.py` takes `--tile` too, but it sweeps `alphas` from `configs/config.py` and saves its figures to `figures/deepglobe_533952_12x12/ql/`.

| Optional flag | Default | Meaning |
|---|---|---|
| `--tile ID` | | `533952` uses the smallest grid built for the tile; `533952_24x24` picks one |
| `--z-dim N` | 501 | Budget-grid points; more is more accurate but slower (the paper uses 5001) |
| `--z-min`, `--z-max` | -110, 110 | Budget-grid range; must cover ±max\|r\|/(1−γ) (the script warns if not) |
| `--tol` | 1e-4 | Value iteration stops when a sweep changes no Q-value by more than this; `1e-2` takes about half as many sweeps |
| `--z-mapping` | floor | `floor` gives a lower bound on CVaR, `ceil` an upper bound |
| `--gamma` | 0.9 | Discount factor |
| `--alpha A [A ...]` | 0.8 | Risk level(s), code convention; one `alpha<A>/` folder each |
| `--num-simulations` | 5000 | Rollouts per alpha for the empirical CVaR and plots |
| `--max-steps` | 500 | Step limit per rollout (a rollout stops at the goal) |
| `--seed` | 1 | Random seed |
| `--num-paths` | 10 | Sample trajectories drawn on the value map, one colour each |
| `--results-dir DIR` | `results/<grid>` | Output folder |
| `--grid-config PATH` | | Any grid-config JSON, instead of `--tile` |

`run_q_learning.py` takes `--trajectory-alphas` and `--fig-dir NAME` (save to `figures/NAME/`) instead of `--alpha`, `--num-paths` and `--results-dir`. It also takes `--num-episodes`, `--learning-rate`, `--min-learning-rate`, `--lr-decay`, `--epsilon-start`, `--epsilon-end` and `--epsilon-decay`. The alpha sweep itself is `alphas` in `configs/config.py`.

## Appendix: DeepGlobe labels

The 7 labels in the dataset's `class_dict.csv`. Avg. share is over the 803 train tiles; reward, side slip and hazard are the current values in `deepglobe/class_params.csv` (back slip is 0 for all).

| Label | Mask colour (RGB) | Covers | Avg. share | Reward | Side slip | Hazard |
|---|---|---|---|---|---|---|
| `urban_land` | cyan (0, 255, 255) | built-up areas, roads, buildings | 10.8% | −1.0 | 0.025 | no |
| `agriculture_land` | yellow (255, 255, 0) | farms, cropland, orchards, plantations | 57.7% | −2.0 | 0.05 | no |
| `rangeland` | magenta (255, 0, 255) | green land that isn't forest or farm, such as grass and shrubs | 8.5% | −1.5 | 0.05 | no |
| `forest_land` | green (0, 255, 0) | land with substantial tree cover | 11.2% | −3.0 | 0.075 | no |
| `water` | blue (0, 0, 255) | rivers, lakes, ponds, wetlands, sea | 3.3% | −10.0 | 0.15 | yes |
| `barren_land` | white (255, 255, 255) | bare rock, sand, beach, mountains, no vegetation | 8.5% | −1.5 | 0.10 | no |
| `unknown` | black (0, 0, 0) | clouds and unlabelled areas | 0.1% | −20.0 | 0.10 | yes |
