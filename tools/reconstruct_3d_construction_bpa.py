from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "3d-constuction"
SKIP_SUFFIXES = ("_sp.xyz", "_point2mesh_distance.xyz")


def import_open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise SystemExit("Open3D is not installed in this Python environment. Install open3d before running BPA.") from exc
    return o3d


def find_method_sources(root: Path) -> list[tuple[str, Path]]:
    sources: list[tuple[str, Path]] = []
    for method_dir in sorted([path for path in root.iterdir() if path.is_dir()]):
        xyz_subdir = method_dir / "xyz"
        source_dir = xyz_subdir if xyz_subdir.is_dir() else method_dir
        if list(source_dir.glob("*.xyz")):
            sources.append((method_dir.name, source_dir))
    return sources


def xyz_files(source_dir: Path) -> list[Path]:
    files = []
    for path in sorted(source_dir.glob("*.xyz")):
        if path.name.endswith(SKIP_SUFFIXES):
            continue
        files.append(path)
    return files


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def estimate_ball_radii(points: np.ndarray, nn_k: int, multipliers: list[float]) -> list[float]:
    if len(points) < 4:
        raise ValueError("Need at least 4 points for BPA reconstruction.")
    k = max(2, min(nn_k, len(points) - 1))
    tree = cKDTree(points)
    dist, _ = tree.query(points, k=k + 1, workers=-1)
    nn = dist[:, 1]
    base = float(np.median(nn))
    if not np.isfinite(base) or base <= 0.0:
        raise ValueError("Failed to estimate a valid nearest-neighbor spacing.")
    return [base * scale for scale in multipliers]


def make_point_cloud(o3d, points: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def reconstruct_one(
    o3d,
    xyz_path: Path,
    out_path: Path,
    normal_knn: int,
    radius_knn: int,
    radii_scales: list[float],
    orient_knn: int,
) -> None:
    points = load_xyz(xyz_path)
    pcd = make_point_cloud(o3d, points)

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=min(normal_knn, len(points) - 1)))
    pcd.normalize_normals()
    pcd.orient_normals_consistent_tangent_plane(k=min(orient_knn, len(points) - 1))

    radii = estimate_ball_radii(points, nn_k=radius_knn, multipliers=radii_scales)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd,
        o3d.utility.DoubleVector(radii),
    )

    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError(f"BPA produced an empty mesh for {xyz_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=True)
    if not ok:
        raise RuntimeError(f"Failed to write mesh: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ball Pivoting surface reconstruction for plot/3d-constuction.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Optional method directory names to reconstruct, e.g. Ours Grad-PU RepKPU",
    )
    parser.add_argument("--normal-knn", type=int, default=30, help="KNN size for normal estimation.")
    parser.add_argument("--radius-knn", type=int, default=8, help="KNN size used to estimate BPA ball radius.")
    parser.add_argument(
        "--radii-scales",
        type=float,
        nargs="*",
        default=[1.0, 2.0, 4.0, 8.0],
        help="Ball radius multipliers relative to the median nearest-neighbor spacing.",
    )
    parser.add_argument("--orient-knn", type=int, default=24, help="KNN size for consistent normal orientation.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .off files.")
    args = parser.parse_args()

    o3d = import_open3d()
    all_sources = find_method_sources(args.data_root)
    if not all_sources:
        raise SystemExit(f"No xyz method folders found under {args.data_root}")

    selected = [
        (method_name, source_dir)
        for method_name, source_dir in all_sources
        if args.methods is None or method_name in args.methods
    ]
    if not selected:
        raise SystemExit("No method folders match --methods.")

    total = 0
    for method_name, source_dir in selected:
        out_dir = args.data_root / f"{method_name}_mesh"
        files = xyz_files(source_dir)
        print(f"\n[{method_name}] source={source_dir} files={len(files)} -> {out_dir}")
        for xyz_path in files:
            out_path = out_dir / f"{xyz_path.stem}.off"
            if out_path.exists() and not args.overwrite:
                print(f"skip existing {out_path.name}")
                continue
            try:
                reconstruct_one(
                    o3d,
                    xyz_path=xyz_path,
                    out_path=out_path,
                    normal_knn=args.normal_knn,
                    radius_knn=args.radius_knn,
                    radii_scales=args.radii_scales,
                    orient_knn=args.orient_knn,
                )
                total += 1
                print(f"ok   {xyz_path.name} -> {out_path.name}")
            except Exception as exc:
                print(f"fail {xyz_path.name}: {exc}")
    print(f"\nDone. Wrote {total} mesh files.")


if __name__ == "__main__":
    main()
