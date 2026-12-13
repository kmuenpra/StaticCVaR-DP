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
python scripts/run_value_iteration.py --z-dim 201 --num-simulations 200 --fig-dir figures/smoke_vi
```
Runs value iteration and saves the figures. Close any plot windows that open. The output should end with `Estimated CVaR and VaR:  0.8 -12.9... -11.0...`.

```
python scripts/run_q_learning.py --z-dim 201 --num-simulations 200 --num-episodes 2000 --fig-dir figures/smoke_ql
```
Runs the Q-learning version with the same small settings.

Full runs: drop the small flags. At the default `z_dim=5001`, value iteration takes several minutes.

## 3. DeepGlobe terrain data (optional, about 3 GB)

Get a Kaggle API token (Kaggle, Settings, API, Create New Token) and save it as `kaggle.json` in your `.kaggle` folder in your home directory.

```
python -c "import kagglehub; print(kagglehub.dataset_download('balraj98/deepglobe-land-cover-classification-dataset'))"
```
Downloads the dataset to the kagglehub cache and prints its path. Do not copy it into the repo.

```
python -m deepglobe.find_tiles --top 10
```
Lists tiles with varied labels including water (about 30 s the first time).

```
python -m deepglobe.build_config --tile 533952 --grid 12 12
```
Converts one tile into `environments/grid_configs/deepglobe_533952_12x12.json`.

```
python scripts/run_value_iteration.py --grid-config environments/grid_configs/deepglobe_533952_12x12.json --z-min -110 --z-max 110 --z-dim 221 --num-simulations 500 --fig-dir figures/deepglobe_533952_12x12/vi
```
Runs value iteration on that tile. Set `--z-min/--z-max` to cover the `max|r|/(1-gamma)` value that the converter prints. Edit per-label rewards (all ≤ 0) in the JSON's `label_rewards` block.
