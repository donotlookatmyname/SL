from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "pugan-compare"
OUT_ROOT = ROOT / "pugan_visual_analysis"
METHOD_DIRS = {
    "Grad-PU": DATA_ROOT / "Grad-PU",
    "PUDM": DATA_ROOT / "PUDM",
    "RepKPU": DATA_ROOT / "RepKPU",
    "ours": DATA_ROOT / "ours",
}
METHOD_ORDER = ["Grad-PU", "PUDM", "RepKPU", "ours"]
COLORS = {
    "Grad-PU": "#e7298a",
    "PUDM": "#d95f02",
    "RepKPU": "#7570b3",
    "ours": "#1b9e77",
}


@dataclass(frozen=True)
class View:
    name: str
    azim: float
    elev: float


VIEWS = [
    View("front", 0, 0),
    View("front_up", 0, 22),
    View("left_up", 45, 18),
    View("right_up", -45, 18),
    View("back_up", 135, 18),
    View("top_oblique", 30, 55),
    View("low_front", 20, -12),
    View("low_side", -70, -8),
    View("steep_side", 90, 35),
    View("three_quarter", -135, 25),
    View("profile_up", 90, 18),
    View("rear_low", 160, -10),
]


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def common_files() -> list[str]:
    names = []
    for path in sorted(METHOD_DIRS["ours"].glob("*.xyz")):
        if all((method_dir / path.name).exists() for method_dir in METHOD_DIRS.values()):
            names.append(path.name)
    return names


def normalize(points: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return (points - center) / scale


def nn_metrics(points: np.ndarray) -> dict[str, float]:
    tree = cKDTree(points)
    dist, idx = tree.query(points, k=9, workers=-1)
    nn = dist[:, 1]
    mean_nn = float(np.mean(nn))
    q25, q75 = np.quantile(nn, [0.25, 0.75])
    iqr = q75 - q25
    outlier_ratio = float(np.mean(nn > q75 + 1.5 * iqr))
    cv_nn = float(np.std(nn) / (mean_nn + 1e-12))

    neigh = points[idx[:, 1:]]
    centered = neigh - neigh.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / max(neigh.shape[1] - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    roughness = float(np.mean(eig[:, 0] / (eig.sum(axis=1) + 1e-12)))
    return {
        "mean_nn": mean_nn,
        "cv_nn": cv_nn,
        "outlier_ratio": outlier_ratio,
        "roughness": roughness,
    }


def rotation_matrix(azim_deg: float, elev_deg: float) -> np.ndarray:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    rz = np.array(
        [[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]]
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(el), -math.sin(el)], [0.0, math.sin(el), math.cos(el)]]
    )
    return rx @ rz


def projection_metrics(points: np.ndarray, view: View, grid: int = 190) -> dict[str, float]:
    projected = points @ rotation_matrix(view.azim, view.elev).T
    xy = projected[:, :2]
    xy = xy - xy.min(axis=0, keepdims=True)
    span = np.maximum(xy.max(axis=0), 1e-12)
    xy = xy / span
    ij = np.clip((xy * (grid - 1)).astype(np.int32), 0, grid - 1)
    occ = np.zeros((grid, grid), dtype=np.int32)
    np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
    filled = occ > 0
    vals = occ[filled].astype(np.float64)
    if len(vals) == 0:
        return {"occ_ratio": 0.0, "proj_cv": 9.0, "hole_ratio": 1.0}

    rows, cols = np.where(filled)
    bbox = filled[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    return {
        "occ_ratio": float(np.mean(filled)),
        "proj_cv": float(vals.std() / (vals.mean() + 1e-12)),
        "hole_ratio": float(1.0 - bbox.mean()),
    }


def badness(row: dict[str, float]) -> float:
    return (
        row["cv_nn"]
        + 1.8 * row["outlier_ratio"]
        + 2.5 * row["roughness"]
        + 0.45 * row["proj_cv"]
        + 0.6 * row["hole_ratio"]
        - 0.15 * row["occ_ratio"]
    )


def camera_params(name: str, view: View, center: np.ndarray, scale: float, zoom: float = 0.78) -> dict:
    az = math.radians(view.azim)
    el = math.radians(view.elev)
    front = np.array(
        [
            -math.cos(el) * math.sin(az),
            -math.sin(el),
            -math.cos(el) * math.cos(az),
        ],
        dtype=np.float64,
    )
    front /= np.linalg.norm(front)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(front, world_up))) > 0.95:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, front)
    right /= np.linalg.norm(right)
    up = np.cross(front, right)
    up /= np.linalg.norm(up)
    return {
        "point_cloud": name,
        "view_name": view.name,
        "azim_deg": view.azim,
        "elev_deg": view.elev,
        "lookat": center.tolist(),
        "front": front.tolist(),
        "up": up.tolist(),
        "zoom": zoom,
        "model_scale": float(scale),
        "recommended_point_size": 2.0,
        "zoom_crop_projected": [-0.28, 0.28, -0.28, 0.28],
    }


def render_grid(name: str, view: View, crop: tuple[float, float, float, float] | None = None, suffix: str = "") -> None:
    pts_by_method = {method: load_xyz(method_dir / name) for method, method_dir in METHOD_DIRS.items()}
    all_pts = np.vstack(list(pts_by_method.values()))
    center = all_pts.mean(axis=0)
    scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
    rot = rotation_matrix(view.azim, view.elev)

    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.35), dpi=240)
    all_proj = []
    for method in METHOD_ORDER:
        pts = normalize(pts_by_method[method], center, scale)
        all_proj.append((pts @ rot.T)[:, :2])
    all_proj_arr = np.vstack(all_proj)
    pad = 0.035
    if crop is None:
        xmin, ymin = all_proj_arr.min(axis=0) - pad
        xmax, ymax = all_proj_arr.max(axis=0) + pad
    else:
        xmin, xmax, ymin, ymax = crop

    for ax, method in zip(axes, METHOD_ORDER):
        pts = normalize(pts_by_method[method], center, scale)
        projected = pts @ rot.T
        ax.scatter(
            projected[:, 0],
            projected[:, 1],
            s=0.16 if crop is None else 0.36,
            c=COLORS[method],
            alpha=0.86,
            linewidths=0,
        )
        ax.set_title(method, fontsize=11, pad=5)
        ax.set_axis_off()
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()

    fig.tight_layout(pad=0.55, w_pad=0.7)
    OUT_ROOT.mkdir(exist_ok=True)
    fig.savefig(OUT_ROOT / f"{Path(name).stem}_{view.name}{suffix}.png", transparent=False, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_ROOT.mkdir(exist_ok=True)
    names = common_files()
    if not names:
        raise RuntimeError("No common PUGAN xyz files found.")

    records: list[dict[str, float | str]] = []
    for name in names:
        pts_by_method = {method: load_xyz(method_dir / name) for method, method_dir in METHOD_DIRS.items()}
        all_pts = np.vstack(list(pts_by_method.values()))
        center = all_pts.mean(axis=0)
        scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
        norm = {method: normalize(points, center, scale) for method, points in pts_by_method.items()}
        base = {method: nn_metrics(points) for method, points in norm.items()}

        for view in VIEWS:
            rows = {}
            for method, points in norm.items():
                row = {
                    "name": name,
                    "method": method,
                    "view": view.name,
                    "point_count": len(points),
                    **base[method],
                    **projection_metrics(points, view),
                }
                row["badness"] = badness(row)
                rows[method] = row
                records.append(row)
            other_best = min(rows[method]["badness"] for method in METHOD_ORDER if method != "ours")
            rows["ours"]["margin_vs_best_other"] = other_best - rows["ours"]["badness"]

    margins = {
        (row["name"], row["view"]): row.get("margin_vs_best_other")
        for row in records
        if row["method"] == "ours" and "margin_vs_best_other" in row
    }
    for row in records:
        row["margin_vs_best_other"] = margins.get((row["name"], row["view"]), "")

    csv_path = OUT_ROOT / "metrics_by_view.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    ours_rows = [row for row in records if row["method"] == "ours"]
    ranked = sorted(ours_rows, key=lambda row: float(row["margin_vs_best_other"]), reverse=True)
    selected = []
    used_names = set()
    for row in ranked:
        if row["name"] in used_names:
            continue
        if float(row["margin_vs_best_other"]) <= 0:
            continue
        selected.append(row)
        used_names.add(row["name"])
        if len(selected) == 3:
            break

    params = []
    for row in selected:
        name = str(row["name"])
        view = next(candidate for candidate in VIEWS if candidate.name == row["view"])
        all_pts = np.vstack([load_xyz(method_dir / name) for method_dir in METHOD_DIRS.values()])
        center = all_pts.mean(axis=0)
        scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
        params.append(camera_params(name, view, center, scale))
        render_grid(name, view)
        render_grid(name, view, crop=(-0.28, 0.28, -0.28, 0.28), suffix="_zoom")

    with (OUT_ROOT / "selected_views.json").open("w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    report = OUT_ROOT / "selection_summary.md"
    with report.open("w", encoding="utf-8") as f:
        f.write("# PUGAN Visual Selection\n\n")
        for row in selected:
            f.write(
                f"- {row['name']} / {row['view']}: "
                f"margin={float(row['margin_vs_best_other']):.4f}, "
                f"badness={float(row['badness']):.4f}, "
                f"cv_nn={float(row['cv_nn']):.4f}, "
                f"outlier={float(row['outlier_ratio']):.4f}, "
                f"roughness={float(row['roughness']):.4f}, "
                f"proj_cv={float(row['proj_cv']):.4f}, "
                f"hole={float(row['hole_ratio']):.4f}\n"
            )

    print("selected:")
    for row in selected:
        print(
            row["name"],
            row["view"],
            "margin",
            f"{float(row['margin_vs_best_other']):.4f}",
            "badness",
            f"{float(row['badness']):.4f}",
        )
    print(f"wrote {csv_path}")
    print(f"wrote {OUT_ROOT / 'selected_views.json'}")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
