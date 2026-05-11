from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = {
    "ours": ROOT / "kitti_4x_ours",
    "gradpu": ROOT / "kitti_4x_gradpu",
}
DEFAULT_OUT = ROOT / "kitti_4x_normalized"


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points


def normalize_bbox(points: np.ndarray) -> np.ndarray:
    coords = points[:, :3]
    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0)
    center = (bbox_min + bbox_max) * 0.5
    scale = float((bbox_max - bbox_min).max() * 0.5)
    if scale <= 0:
        raise ValueError("Degenerate point cloud scale.")

    normalized = points.copy()
    normalized[:, :3] = (coords - center) / scale
    return normalized


def normalize_dir(input_dir: Path, output_dir: Path, fmt: str) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(input_dir.glob("*.xyz")):
        points = load_xyz(path)
        normalized = normalize_bbox(points)
        np.savetxt(output_dir / path.name, normalized, fmt=fmt)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize KITTI 4x non-PUDM xyz files into a new folder.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fmt", default="%.8f", help="Output numeric format for np.savetxt.")
    args = parser.parse_args()

    total = 0
    for method, input_dir in DEFAULT_INPUTS.items():
        if not input_dir.exists():
            raise SystemExit(f"Missing input directory: {input_dir}")
        out_dir = args.out_dir / f"kitti_4x_{method}"
        count = normalize_dir(input_dir, out_dir, args.fmt)
        total += count
        print(f"{method}: normalized {count} files -> {out_dir}")
    print(f"done: {total} files")


if __name__ == "__main__":
    main()
