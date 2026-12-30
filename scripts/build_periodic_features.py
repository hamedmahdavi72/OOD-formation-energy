"""Regenerate `periodic_feats.npy` and record exact column metadata from XenonPy.

Requires `xenonpy` (`pip install xenonpy`).
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
from itertools import chain

import numpy as np


def build_periodic_edges(remove_horizontal: bool = False) -> np.ndarray:
    periodic_edges = [
        [(1, 3), (3, 11), (11, 19)],
        [(4, 12), (12, 20)],
        [(3, 4), (11, 12)],
        [(2, 10)],
        [(i, i + 18) for i in chain(range(13, 19), range(19, 37), range(37, 40))],
        [(i, i + 8) for i in range(5, 11)],
        [(i, i + 32) for i in chain(range(40, 55), range(55, 63))],
        [
            (i, i + 1)
            for i in chain(
                range(5, 10),
                range(13, 18),
                range(19, 36),
                range(37, 54),
                range(55, 86),
                range(87, 94),
            )
        ],
    ]
    edges = []
    for edge_list in periodic_edges:
        edges.extend(edge_list)
    if remove_horizontal:
        edges = [e for e in edges if e[1] > e[0] + 1]
    return np.array(edges, dtype=np.int64).transpose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build periodic_feats.npy from XenonPy elements_completed.")
    parser.add_argument("--out-dir", default=osp.dirname(osp.dirname(osp.abspath(__file__))))
    parser.add_argument("--deduplicate", action="store_true", help="Drop exact duplicate feature columns.")
    args = parser.parse_args()

    from xenonpy.datatools import preset

    preset.sync("elements_completed")
    df = preset.elements_completed.copy()
    if "atomic_number" in df.columns:
        df = df.drop(columns=["atomic_number"])
    df = df.sort_index()  # H (Z=1) .. Pu (Z=94)

    dropped_cols: list[str] = []
    if args.deduplicate:
        arr_raw = df.to_numpy(dtype=np.float64)
        keep_idx: list[int] = []
        for j in range(arr_raw.shape[1]):
            if any(np.allclose(arr_raw[:, j], arr_raw[:, k], atol=0.0, rtol=0.0) for k in keep_idx):
                dropped_cols.append(df.columns[j])
            else:
                keep_idx.append(j)
        df = df.iloc[:, keep_idx]

    col_min = df.min(axis=0)
    col_max = df.max(axis=0)
    denom = (col_max - col_min).replace(0.0, 1.0)
    norm_df = (df - col_min) / denom

    feats = norm_df.to_numpy(dtype=np.float64)
    edges = build_periodic_edges()

    np.save(osp.join(args.out_dir, "periodic_feats.npy"), feats)
    np.save(osp.join(args.out_dir, "periodic_edges.npy"), edges)
    meta = {
        "source": "xenonpy.datatools.preset.elements_completed",
        "shape": list(feats.shape),
        "elements_range": [1, int(feats.shape[0])],
        "columns": list(df.columns),
        "dropped_duplicate_columns": dropped_cols,
        "normalization": "min-max per column to [0, 1]",
    }
    with open(osp.join(args.out_dir, "periodic_feats_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"Saved {feats.shape} features, {edges.shape} edges, and metadata to {args.out_dir}")


if __name__ == "__main__":
    main()
