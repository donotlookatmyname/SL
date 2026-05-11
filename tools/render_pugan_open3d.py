from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import open3d as o3d


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "pugan-compare"
DEFAULT_CAMERA_JSON = ROOT / "pugan_visual_analysis" / "selected_views.json"
DEFAULT_OUT = ROOT / "pugan_visual_analysis" / "open3d_renders"
METHOD_DIRS = {
    "Grad-PU": DATA_ROOT / "Grad-PU",
    "PUDM": DATA_ROOT / "PUDM",
    "RepKPU": DATA_ROOT / "RepKPU",
    "ours": DATA_ROOT / "ours",
}
COLORS = {
    "Grad-PU": np.array([0.906, 0.161, 0.541]),
    "PUDM": np.array([0.851, 0.373, 0.008]),
    "RepKPU": np.array([0.459, 0.439, 0.702]),
    "ours": np.array([0.106, 0.620, 0.467]),
}


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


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


def projected_crop(points: np.ndarray, camera: dict, crop: tuple[float, float, float, float]) -> np.ndarray:
    center = np.asarray(camera["lookat"], dtype=np.float64)
    scale = float(camera["model_scale"])
    rot = rotation_matrix(float(camera["azim_deg"]), float(camera["elev_deg"]))
    projected = ((points - center) / scale) @ rot.T
    xmin, xmax, ymin, ymax = crop
    keep = (
        (projected[:, 0] >= xmin)
        & (projected[:, 0] <= xmax)
        & (projected[:, 1] >= ymin)
        & (projected[:, 1] <= ymax)
    )
    return points[keep]


def make_pcd(points: np.ndarray, color: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (len(points), 1)))
    return pcd


def render_one(
    points: np.ndarray,
    color: np.ndarray,
    camera: dict,
    out_path: Path,
    width: int,
    height: int,
    point_size: float,
    zoom: float | None = None,
) -> None:
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(make_pcd(points, color))

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])
    opt.point_size = point_size
    opt.light_on = False

    ctr = vis.get_view_control()
    ctr.set_lookat(camera["lookat"])
    ctr.set_front(camera["front"])
    ctr.set_up(camera["up"])
    ctr.set_zoom(float(camera["zoom"] if zoom is None else zoom))

    vis.poll_events()
    vis.update_renderer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(out_path), do_render=True)
    vis.destroy_window()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render selected PUGAN comparison views with Open3D.")
    parser.add_argument("--camera-json", type=Path, default=DEFAULT_CAMERA_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--zoom-crop", action="store_true", help="Also render projected crop evidence images.")
    args = parser.parse_args()

    cameras = json.loads(args.camera_json.read_text(encoding="utf-8"))
    for camera in cameras:
        cloud_name = camera["point_cloud"]
        stem = Path(cloud_name).stem
        view = camera["view_name"]
        crop = tuple(camera.get("zoom_crop_projected", [-0.28, 0.28, -0.28, 0.28]))
        for method, method_dir in METHOD_DIRS.items():
            points = load_xyz(method_dir / cloud_name)
            render_one(
                points,
                COLORS[method],
                camera,
                args.out_dir / stem / f"{method}_{view}.png",
                args.width,
                args.height,
                args.point_size,
            )
            if args.zoom_crop:
                cropped = projected_crop(points, camera, crop=crop)
                render_one(
                    cropped,
                    COLORS[method],
                    camera,
                    args.out_dir / stem / f"{method}_{view}_zoom.png",
                    args.width,
                    args.height,
                    args.point_size * 1.4,
                    zoom=1.25,
                )


if __name__ == "__main__":
    main()
