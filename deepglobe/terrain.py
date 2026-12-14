"""
DeepGlobe tile -> per-cell terrain maps -> GridConfig.

Cells are row-major with row 0 at the image top (matches GridEnv.to_state).
Per-cell values blend class parameters by pixel fraction: x(s) = sum_k pi_k(s) x_k.
"""

import csv

import numpy as np
from PIL import Image

from environments.grid import GridConfig

DATASET = "balraj98/deepglobe-land-cover-classification-dataset"


def dataset_path(data_dir: str | None = None) -> str:
    """Dataset root: data_dir if given, else the kagglehub cache (downloads once)."""
    if data_dir:
        return data_dir
    import kagglehub
    return kagglehub.dataset_download(DATASET)


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, skipinitialspace=True))  # allows space-aligned columns


def load_class_table(path: str) -> tuple[list[str], np.ndarray]:
    """class_dict.csv -> class names and (K, 3) RGB colors."""
    rows = read_csv(path)
    return [r["name"] for r in rows], np.array([[int(r[c]) for c in "rgb"] for r in rows])


def decode_mask(mask_path: str, colors: np.ndarray, unknown: int) -> tuple[np.ndarray, float]:
    """RGB mask -> class index per pixel. Channels binarized at 128; unmatched pixels -> unknown."""
    rgb = np.asarray(Image.open(mask_path).convert("RGB")) >= 128
    code = rgb[..., 0] * 4 + rgb[..., 1] * 2 + rgb[..., 2]  # 3-bit color code
    lut = np.full(8, unknown)
    bits = colors >= 128
    lut[bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2]] = np.arange(len(colors))
    matched = np.isin(code, bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2])
    return lut[code], 1.0 - matched.mean()


def class_fractions(labels: np.ndarray, n_classes: int, grid: tuple[int, int]) -> np.ndarray:
    """(H, W) labels -> (gh, gw, K) pixel fractions. Remainder pixels cropped from bottom/right."""
    gh, gw = grid
    ch, cw = labels.shape[0] // gh, labels.shape[1] // gw
    blocks = labels[: gh * ch, : gw * cw].reshape(gh, ch, gw, cw)
    return np.stack([(blocks == k).mean(axis=(1, 3)) for k in range(n_classes)], axis=-1)


def class_params(path: str, names: list[str]) -> dict[str, np.ndarray]:
    """class_params.csv -> per-class arrays ordered like `names`."""
    rows = {r["name"]: r for r in read_csv(path)}
    missing = set(names) - set(rows)
    if missing:
        raise ValueError(f"class_params.csv lacks classes {sorted(missing)}")
    return {key: np.array([float(rows[n][key]) for n in names]) for key in ("reward", "side_slip", "back_slip", "hazard")}


def nearest_safe(hazard: np.ndarray, corner: tuple[int, int]) -> tuple[int, int]:
    """Non-hazard cell closest (Euclidean) to the given corner cell."""
    safe = np.argwhere(~hazard)
    if safe.size == 0:
        raise ValueError("no safe cell on this tile")
    return tuple(int(v) for v in safe[np.argmin(((safe - corner) ** 2).sum(1))])


def build_terrain(fractions: np.ndarray, params: dict, hazard_thresh: float = 0.5) -> dict:
    """Per-cell reward, total slip, hazard mask (hazard-class fraction >= thresh), and SW/NE start/goal."""
    gh, gw, _ = fractions.shape
    hazard = fractions @ params["hazard"] >= hazard_thresh
    return {
        "reward": fractions @ params["reward"],
        "slip": fractions @ (2 * params["side_slip"] + params["back_slip"]),  # for plots
        "hazard": hazard,
        "start": nearest_safe(hazard, (gh - 1, 0)),  # SW corner
        "goal": nearest_safe(hazard, (0, gw - 1)),   # NE corner
    }


def to_grid_config(fractions: np.ndarray, names: list[str], label_params: str, terrain: dict,
                   hazard_thresh: float = 0.5, tile: str | None = None, window=None) -> GridConfig:
    """Labeled GridConfig: per-cell label fractions; per-label reward/slips/hazard read from `label_params` at load.
    `tile` and `window` ([row, col, size] pixels) record where the map was cut from."""
    gh, gw, _ = fractions.shape
    return GridConfig(height=gh, width=gw, start=terrain["start"], goal=terrain["goal"],
                      tile=tile, window=None if window is None else [int(v) for v in window],
                      label_params=label_params, hazard_thresh=hazard_thresh,
                      label_names=list(names), labels=np.round(fractions, 4))
