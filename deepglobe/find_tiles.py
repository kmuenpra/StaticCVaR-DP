"""
Rank DeepGlobe train tiles by label variety, keeping tiles with water.

    python -m deepglobe.find_tiles [--min-water 0.05] [--max-water 0.4] [--top 10]

Per-tile label shares are cached in deepglobe/tile_index.csv (first run decodes all masks, ~1 min).
Score = number of labels with share >= --min-share, ties broken by Shannon entropy of the shares.
"""

import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from deepglobe import terrain as T

INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tile_index.csv")


def _shares(job):
    path, colors, unknown = job
    labels, _ = T.decode_mask(path, colors, unknown)
    return np.bincount(labels.ravel(), minlength=len(colors)) / labels.size


def build_index(root: str) -> None:
    names, colors = T.load_class_table(os.path.join(root, "class_dict.csv"))
    paths = sorted(glob.glob(os.path.join(root, "train", "*_mask.png")))
    jobs = [(p, colors, names.index("unknown")) for p in paths]
    with ProcessPoolExecutor() as ex:
        shares = list(ex.map(_shares, jobs, chunksize=8))
    with open(INDEX, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", *names])
        for p, s in zip(paths, shares):
            w.writerow([os.path.basename(p)[: -len("_mask.png")], *np.round(s, 5)])


def main():
    p = argparse.ArgumentParser(description="Find DeepGlobe tiles with varied labels incl. water.")
    p.add_argument("--data-dir", default=None, help="Dataset root (default: kagglehub cache).")
    p.add_argument("--min-water", type=float, default=0.05)
    p.add_argument("--max-water", type=float, default=0.40)
    p.add_argument("--max-unknown", type=float, default=0.02)
    p.add_argument("--min-share", type=float, default=0.03, help="Share for a label to count as present.")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--rebuild", action="store_true", help="Recompute tile_index.csv.")
    args = p.parse_args()

    if args.rebuild or not os.path.exists(INDEX):
        build_index(T.dataset_path(args.data_dir))
    rows = T.read_csv(INDEX)
    names = [k for k in rows[0] if k != "tile"]
    S = np.array([[float(r[n]) for n in names] for r in rows])
    water, unknown = S[:, names.index("water")], S[:, names.index("unknown")]
    keep = (water >= args.min_water) & (water <= args.max_water) & (unknown <= args.max_unknown)
    n_present = (S >= args.min_share).sum(1)
    entropy = -(S * np.log(np.clip(S, 1e-12, None))).sum(1)
    order = [i for i in np.lexsort((-entropy, -n_present)) if keep[i]][: args.top]

    print(f"{keep.sum()} of {len(rows)} tiles pass the water/unknown filter; top {len(order)}:")
    short = [n.split("_")[0][:6] for n in names]
    print(f"{'tile':>8} {'labels':>6} {'entropy':>7}  " + " ".join(f"{s:>6}" for s in short))
    for i in order:
        print(f"{rows[i]['tile']:>8} {n_present[i]:>6} {entropy[i]:>7.3f}  " + " ".join(f"{v:>6.2f}" for v in S[i]))


if __name__ == "__main__":
    main()
