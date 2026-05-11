from __future__ import annotations

import csv
import hashlib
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
OUT_ROOT = ROOT / "kitti4x_visual_analysis"
METHOD_DIRS = {
    "GradPU": ROOT / "kitti_4x_gradpu",
    "PUDM": ROOT / "kitti_4x_pudm",
    "ours": ROOT / "kitti_4x_ours",
}
METHOD_ORDER = ["GradPU", "PUDM", "ours"]
COLORS = {
    "GradPU": "#e7298a",
    "PUDM": "#d95f02",
    "ours": "#0072b2",
}


@dataclass(frozen=True)
class View:
    name: str
    front: tuple[float, float, float]
    up: tuple[float, float, float]


VIEWS = [
    View("bird_eye", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    View("front_high", (-0.62, 0.0, -0.78), (0.0, 0.0, 1.0)),
    View("rear_high", (0.62, 0.0, -0.78), (0.0, 0.0, 1.0)),
    View("left_high", (0.0, -0.62, -0.78), (0.0, 0.0, 1.0)),
    View("right_high", (0.0, 0.62, -0.78), (0.0, 0.0, 1.0)),
    View("front_left_high", (-0.48, -0.48, -0.73), (0.0, 0.0, 1.0)),
    View("front_right_high", (-0.48, 0.48, -0.73), (0.0, 0.0, 1.0)),
    View("low_front", (-0.86, 0.0, -0.50), (0.0, 0.0, 1.0)),
    View("low_side", (0.0, -0.86, -0.50), (0.0, 0.0, 1.0)),
]


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def stable_sample(points: np.ndarray, max_points: int, seed_key: str) -> np.ndarray:
    if len(points) <= max_points:
        return points
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16) % (2**32)
    rng = np.random.default_rng(seed)
    index = rng.choice(len(points), size=max_points, replace=False)
    return points[index]


def common_files() -> list[str]:
    sets = [{path.name for path in method_dir.glob("*.xyz")} for method_dir in METHOD_DIRS.values()]
    return sorted(set.intersection(*sets))


def camera_basis(view: View) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    front = np.asarray(view.front, dtype=np.float64)
    front /= np.linalg.norm(front)
    up_hint = np.asarray(view.up, dtype=np.float64)
    right = np.cross(up_hint, front)
    if np.linalg.norm(right) < 1e-8:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(up_hint, front)
    right /= np.linalg.norm(right)
    up = np.cross(front, right)
    up /= np.linalg.norm(up)
    return right, up, front


def project(points: np.ndarray, view: View, center: np.ndarray, scale: float) -> np.ndarray:
    right, up, front = camera_basis(view)
    normalized = (points - center) / scale
    return np.column_stack([normalized @ right, normalized @ up, normalized @ front])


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


def projection_metrics(points: np.ndarray, view: View, center: np.ndarray, scale: float, grid: int = 220) -> dict[str, float]:
    p = project(points, view, center, scale)
    xy = p[:, :2]
    span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-12)
    xy01 = (xy - xy.min(axis=0)) / span
    ij = np.clip((xy01 * (grid - 1)).astype(np.int32), 0, grid - 1)
    occ = np.zeros((grid, grid), dtype=np.int32)
    np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
    filled = occ > 0
    vals = occ[filled].astype(np.float64)
    if len(vals) == 0:
        return {"occ_ratio": 0.0, "proj_cv": 9.0, "entropy": 0.0, "aspect": 0.0, "depth_span": 0.0}

    probs = vals / vals.sum()
    entropy = float(-(probs * np.log(probs + 1e-12)).sum() / math.log(grid * grid))
    aspect = float(min(span) / max(span))
    depth_span = float(np.quantile(p[:, 2], 0.98) - np.quantile(p[:, 2], 0.02))
    return {
        "occ_ratio": float(np.mean(filled)),
        "proj_cv": float(vals.std() / (vals.mean() + 1e-12)),
        "entropy": entropy,
        "aspect": aspect,
        "depth_span": depth_span,
    }


def badness(row: dict[str, float]) -> float:
    return (
        row["cv_nn"]
        + 1.6 * row["outlier_ratio"]
        + 2.0 * row["roughness"]
        + 0.34 * row["proj_cv"]
        - 0.18 * row["occ_ratio"]
        - 0.35 * row["entropy"]
    )


def expressive_score(row: dict[str, float]) -> float:
    # Prefer views with broad scene coverage, rich projected structure and non-flat depth.
    return (
        1.2 * row["entropy"]
        + 0.8 * row["occ_ratio"]
        + 0.25 * min(row["depth_span"], 1.0)
        + 0.12 * row["aspect"]
        - 0.08 * row["proj_cv"]
    )


def render_grid(name: str, view: View, suffix: str = "") -> None:
    points_by_method = {method: load_xyz(method_dir / name) for method, method_dir in METHOD_DIRS.items()}
    projected_by_method = {}
    for method in METHOD_ORDER:
        sampled = stable_sample(points_by_method[method], 85000, f"{name}-{method}-plot")
        center = sampled.mean(axis=0)
        scale = float(np.linalg.norm(sampled.max(axis=0) - sampled.min(axis=0)))
        p = project(sampled, view, center, scale)
        projected_by_method[method] = p

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), dpi=220)
    for ax, method in zip(axes, METHOD_ORDER):
        p = projected_by_method[method]
        order = np.argsort(p[:, 2])
        p = p[order]
        pad = 0.025
        xmin, ymin = p[:, :2].min(axis=0) - pad
        xmax, ymax = p[:, :2].max(axis=0) + pad
        ax.scatter(p[:, 0], p[:, 1], s=0.045, c=COLORS[method], alpha=0.78, linewidths=0)
        ax.set_title(method, fontsize=11, pad=5)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
    fig.tight_layout(pad=0.45, w_pad=0.65)
    OUT_ROOT.mkdir(exist_ok=True)
    fig.savefig(OUT_ROOT / f"{Path(name).stem}_{view.name}{suffix}.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_ROOT.mkdir(exist_ok=True)
    names = common_files()
    if not names:
        raise RuntimeError("No common KITTI xyz files found.")

    records: list[dict[str, float | str | int]] = []
    for index, name in enumerate(names, start=1):
        points_by_method = {
            method: stable_sample(load_xyz(method_dir / name), 35000, f"{name}-{method}-metric")
            for method, method_dir in METHOD_DIRS.items()
        }
        all_points = np.vstack(list(points_by_method.values()))
        center = all_points.mean(axis=0)
        scale = float(np.linalg.norm(all_points.max(axis=0) - all_points.min(axis=0)))
        normalized = {method: (points - center) / scale for method, points in points_by_method.items()}
        base = {method: nn_metrics(points) for method, points in normalized.items()}

        for view in VIEWS:
            rows = {}
            for method, points in points_by_method.items():
                row = {
                    "name": name,
                    "method": method,
                    "view": view.name,
                    "sample_count": len(points),
                    **base[method],
                    **projection_metrics(points, view, center, scale),
                }
                row["badness"] = badness(row)
                row["expressive_score"] = expressive_score(row)
                rows[method] = row
                records.append(row)
            other_best = min(rows["GradPU"]["badness"], rows["PUDM"]["badness"])
            rows["ours"]["margin_vs_best_other"] = other_best - rows["ours"]["badness"]
            rows["ours"]["selection_score"] = (
                -rows["ours"]["badness"]
                + 0.42 * rows["ours"]["expressive_score"]
            )
        if index % 25 == 0:
            print(f"processed {index}/{len(names)}")

    margins = {
        (row["name"], row["view"]): row.get("margin_vs_best_other")
        for row in records
        if row["method"] == "ours" and "margin_vs_best_other" in row
    }
    scores = {
        (row["name"], row["view"]): row.get("selection_score")
        for row in records
        if row["method"] == "ours" and "selection_score" in row
    }
    for row in records:
        row["margin_vs_best_other"] = margins.get((row["name"], row["view"]), "")
        row["selection_score"] = scores.get((row["name"], row["view"]), "")

    csv_path = OUT_ROOT / "metrics_by_view.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    ours_rows = [row for row in records if row["method"] == "ours"]
    ranked = sorted(ours_rows, key=lambda row: float(row["selection_score"]), reverse=True)
    selected = []
    used_names = set()
    for row in ranked:
        if row["name"] in used_names:
            continue
        selected.append(row)
        used_names.add(row["name"])
        if len(selected) == 3:
            break
    if len(selected) < 3:
        selected = ranked[:3]

    selected_payload = []
    for row in selected:
        view = next(view for view in VIEWS if view.name == row["view"])
        selected_payload.append(
            {
                "point_cloud": row["name"],
                "view_name": row["view"],
                "front": list(view.front),
                "up": list(view.up),
                "ours_badness": float(row["badness"]),
                "expressive_score": float(row["expressive_score"]),
                "margin_vs_best_other": float(row["margin_vs_best_other"]),
                "selection_score": float(row["selection_score"]),
            }
        )
        render_grid(str(row["name"]), view)

    selected_json = OUT_ROOT / "selected_views.json"
    selected_json.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    report = OUT_ROOT / "selection_summary.md"
    with report.open("w", encoding="utf-8") as f:
        f.write("# KITTI 4x Visual Selection\n\n")
        for i, row in enumerate(selected, start=1):
            f.write(
                f"{i}. {row['name']} / {row['view']}: "
                f"selection={float(row['selection_score']):.4f}, "
                f"badness={float(row['badness']):.4f}, "
                f"expressive={float(row['expressive_score']):.4f}, "
                f"margin={float(row['margin_vs_best_other']):.4f}, "
                f"entropy={float(row['entropy']):.4f}, "
                f"occ={float(row['occ_ratio']):.4f}\n"
            )

    print("selected:")
    for row in selected:
        print(
            row["name"],
            row["view"],
            "selection",
            f"{float(row['selection_score']):.4f}",
            "badness",
            f"{float(row['badness']):.4f}",
            "expressive",
            f"{float(row['expressive_score']):.4f}",
            "margin",
            f"{float(row['margin_vs_best_other']):.4f}",
        )
    print(f"wrote {csv_path}")
    print(f"wrote {selected_json}")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
