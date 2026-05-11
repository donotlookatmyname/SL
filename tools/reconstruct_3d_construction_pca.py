from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "3d-constuction"
SKIP_SUFFIXES = ("_sp.xyz", "_point2mesh_distance.xyz")


def import_open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Open3D is not installed in this Python environment. Install open3d before running PCA reconstruction."
        ) from exc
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


def make_point_cloud(o3d, points: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def reconstruct_one(
    o3d,
    xyz_path: Path,
    out_path: Path,
    normal_knn: int,
    orient_knn: int,
    poisson_depth: int,
    poisson_scale: float,
    density_quantile: float,
) -> None:
    points = load_xyz(xyz_path)
    if len(points) < 10:
        raise ValueError("Need at least 10 points for PCA/Poisson reconstruction.")

    pcd = make_point_cloud(o3d, points)

    # Open3D's estimate_normals is PCA-based local plane fitting on the KNN neighborhood.
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=min(normal_knn, len(points) - 1)))
    pcd.normalize_normals()
    pcd.orient_normals_consistent_tangent_plane(k=min(orient_knn, len(points) - 1))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=poisson_depth,
        scale=poisson_scale,
        linear_fit=False,
    )

    densities = np.asarray(densities, dtype=np.float64)
    if len(densities) != len(mesh.vertices):
        raise RuntimeError(f"Unexpected density size for {xyz_path}")

    if 0.0 < density_quantile < 1.0:
        threshold = float(np.quantile(densities, density_quantile))
        remove_mask = densities < threshold
        mesh.remove_vertices_by_mask(remove_mask)

    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise RuntimeError(f"PCA/Poisson produced an empty mesh for {xyz_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=True)
    if not ok:
        raise RuntimeError(f"Failed to write mesh: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PCA-normal-estimation + Poisson surface reconstruction for plot/3d-constuction."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Optional method directory names to reconstruct, e.g. Ours Grad-PU RepKPU",
    )
    parser.add_argument("--normal-knn", type=int, default=30, help="KNN size for PCA normal estimation.")
    parser.add_argument("--orient-knn", type=int, default=24, help="KNN size for consistent normal orientation.")
    parser.add_argument("--poisson-depth", type=int, default=9, help="Poisson reconstruction octree depth.")
    parser.add_argument("--poisson-scale", type=float, default=1.1, help="Poisson reconstruction scale.")
    parser.add_argument(
        "--density-quantile",
        type=float,
        default=0.02,
        help="Remove vertices below this density quantile after Poisson. Set 0 to keep all.",
    )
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
        out_dir = args.data_root / f"{method_name}_mesh_pca"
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
                    orient_knn=args.orient_knn,
                    poisson_depth=args.poisson_depth,
                    poisson_scale=args.poisson_scale,
                    density_quantile=args.density_quantile,
                )
                total += 1
                print(f"ok   {xyz_path.name} -> {out_path.name}")
            except Exception as exc:
                print(f"fail {xyz_path.name}: {exc}")
    print(f"\nDone. Wrote {total} mesh files.")


if __name__ == "__main__":
    main()
