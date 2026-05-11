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
DATA_ROOT = ROOT / "pu1k对比"
OUT_ROOT = ROOT / "pu1k_visual_analysis"
METHOD_DIRS = {
    "ours": DATA_ROOT / "ours",
    "PUDM": DATA_ROOT / "PUDM",
    "RepKPU": DATA_ROOT / "RepKPU" / "xyz",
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
]


def load_xyz(path: Path) -> np.ndarray:
    pts = np.loadtxt(path, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return pts[:, :3]


def common_files() -> list[str]:
    names = []
    for path in sorted(METHOD_DIRS["ours"].glob("*.xyz")):
        if all((d / path.name).exists() for d in METHOD_DIRS.values()):
            names.append(path.name)
    return names


def normalize_for_measure(points: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    return (points - center) / scale


def nn_metrics(points: np.ndarray) -> dict[str, float]:
    tree = cKDTree(points)
    dist, idx = tree.query(points, k=9, workers=-1)
    nn = dist[:, 1]
    mean_nn = float(np.mean(nn))
    cv_nn = float(np.std(nn) / (mean_nn + 1e-12))
    outlier_ratio = float(np.mean(nn > np.quantile(nn, 0.75) + 1.5 * (np.quantile(nn, 0.75) - np.quantile(nn, 0.25))))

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


def projection_metrics(points: np.ndarray, view: View, grid: int = 180) -> dict[str, float]:
    rot = rotation_matrix(view.azim, view.elev)
    proj = points @ rot.T
    xy = proj[:, :2]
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
    occ_ratio = float(np.mean(filled))
    proj_cv = float(vals.std() / (vals.mean() + 1e-12))

    # Restrict the hole estimate to the projected bounding box to avoid rewarding tiny silhouettes.
    rows, cols = np.where(filled)
    bbox = filled[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    hole_ratio = float(1.0 - bbox.mean())
    return {"occ_ratio": occ_ratio, "proj_cv": proj_cv, "hole_ratio": hole_ratio}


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
    # Open3D's lookat/front/up/zoom camera model.  Matplotlib azimuth/elevation are
    # converted to a stable oblique front vector for reproducible screenshots.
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
    front = front / np.linalg.norm(front)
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
    }


def render_grid(name: str, view: View, crop: tuple[float, float, float, float] | None = None, suffix: str = "") -> None:
    paths = {m: d / name for m, d in METHOD_DIRS.items()}
    pts_by_method = {m: load_xyz(p) for m, p in paths.items()}
    all_pts = np.vstack(list(pts_by_method.values()))
    center = all_pts.mean(axis=0)
    scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
    rot = rotation_matrix(view.azim, view.elev)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=240)
    all_proj = []
    for method in ["RepKPU", "PUDM", "ours"]:
        pts = (pts_by_method[method] - center) / scale
        all_proj.append((pts @ rot.T)[:, :2])
    all_proj_arr = np.vstack(all_proj)
    pad = 0.035
    if crop is None:
        xmin, ymin = all_proj_arr.min(axis=0) - pad
        xmax, ymax = all_proj_arr.max(axis=0) + pad
    else:
        xmin, xmax, ymin, ymax = crop

    for i, method in enumerate(["RepKPU", "PUDM", "ours"], start=1):
        ax = axes[i - 1]
        pts = (pts_by_method[method] - center) / scale
        p = pts @ rot.T
        color = "#1b9e77" if method == "ours" else ("#d95f02" if method == "PUDM" else "#7570b3")
        ax.scatter(p[:, 0], p[:, 1], s=0.18 if crop is None else 0.35, c=color, alpha=0.86, linewidths=0)
        ax.set_title(method, fontsize=11, pad=5)
        ax.set_axis_off()
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
    fig.tight_layout(pad=0.6, w_pad=0.8)
    out = OUT_ROOT / f"{Path(name).stem}_{view.name}{suffix}.png"
    fig.savefig(out, transparent=False, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_ROOT.mkdir(exist_ok=True)
    names = common_files()
    records = []
    for n, name in enumerate(names, start=1):
        pts_by_method = {m: load_xyz(d / name) for m, d in METHOD_DIRS.items()}
        all_pts = np.vstack(list(pts_by_method.values()))
        center = all_pts.mean(axis=0)
        scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
        norm = {m: normalize_for_measure(p, center, scale) for m, p in pts_by_method.items()}
        base = {m: nn_metrics(p) for m, p in norm.items()}
        for view in VIEWS:
            rows = {}
            for method, pts in norm.items():
                row = {"name": name, "method": method, "view": view.name, **base[method], **projection_metrics(pts, view)}
                row["badness"] = badness(row)
                rows[method] = row
                records.append(row)
            other_best = min(rows["PUDM"]["badness"], rows["RepKPU"]["badness"])
            rows["ours"]["margin_vs_best_other"] = other_best - rows["ours"]["badness"]
        if n % 20 == 0:
            print(f"processed {n}/{len(names)}")

    # Fill missing margin values for non-ours rows to keep CSV rectangular.
    margins = {
        (r["name"], r["view"]): r.get("margin_vs_best_other")
        for r in records
        if r["method"] == "ours" and "margin_vs_best_other" in r
    }
    for r in records:
        r["margin_vs_best_other"] = margins.get((r["name"], r["view"]), "")

    csv_path = OUT_ROOT / "metrics_by_view.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    ours_rows = [r for r in records if r["method"] == "ours"]
    ranked_views = sorted(ours_rows, key=lambda r: float(r["margin_vs_best_other"]), reverse=True)
    selected = []
    used_names = set()
    for row in ranked_views:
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
        name = row["name"]
        view = next(v for v in VIEWS if v.name == row["view"])
        all_pts = np.vstack([load_xyz(d / name) for d in METHOD_DIRS.values()])
        center = all_pts.mean(axis=0)
        scale = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0)))
        params.append(camera_params(name, view, center, scale))
        render_grid(name, view)
        # A fixed central zoom crop gives a direct local-density comparison.
        render_grid(name, view, crop=(-0.28, 0.28, -0.28, 0.28), suffix="_zoom")

    with (OUT_ROOT / "selected_views.json").open("w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    print("selected:")
    for row in selected:
        print(
            row["name"],
            row["view"],
            "margin",
            f"{float(row['margin_vs_best_other']):.4f}",
            "ours_badness",
            f"{row['badness']:.4f}",
        )
    print(f"wrote {csv_path}")
    print(f"wrote {OUT_ROOT / 'selected_views.json'}")


if __name__ == "__main__":
    main()
