from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def midpoint_upsample(points: np.ndarray, factor: int, k: int, seed: int) -> np.ndarray:
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return points.copy()
    if len(points) < 2:
        raise ValueError("Need at least two points for midpoint interpolation.")

    target_count = len(points) * factor
    new_count = target_count - len(points)
    k = max(1, min(k, len(points) - 1))

    tree = cKDTree(points)
    _, indices = tree.query(points, k=k + 1, workers=-1)
    neighbor_indices = indices[:, 1:]

    midpoints = []
    for neighbor_rank in range(k):
        mids = (points + points[neighbor_indices[:, neighbor_rank]]) * 0.5
        midpoints.append(mids)
    candidates = np.vstack(midpoints)

    rng = np.random.default_rng(seed)
    if len(candidates) >= new_count:
        selected = rng.choice(len(candidates), size=new_count, replace=False)
        extra = candidates[selected]
    else:
        selected = rng.choice(len(candidates), size=new_count - len(candidates), replace=True)
        extra = np.vstack([candidates, candidates[selected]])

    return np.vstack([points, extra])


def default_output_path(input_path: Path, factor: int) -> Path:
    return input_path.with_name(f"{input_path.stem}_midpoint_{factor}x.xyz")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upsample one xyz point cloud by midpoint interpolation.")
    parser.add_argument("input", type=Path, help="Input .xyz file.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output .xyz file.")
    parser.add_argument("--factor", type=int, default=4, help="Upsampling factor. Default: 4.")
    parser.add_argument("--k", type=int, default=6, help="Number of nearest neighbors used for midpoint candidates.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for candidate selection.")
    parser.add_argument("--fmt", default="%.8f", help="Output numeric format.")
    args = parser.parse_args()

    points = load_xyz(args.input)
    upsampled = midpoint_upsample(points, factor=args.factor, k=args.k, seed=args.seed)
    output = args.output or default_output_path(args.input, args.factor)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, upsampled, fmt=args.fmt)

    print(f"input:  {args.input}")
    print(f"output: {output}")
    print(f"points: {len(points)} -> {len(upsampled)} ({args.factor}x)")


if __name__ == "__main__":
    main()
