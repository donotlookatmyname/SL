from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "high_rate"
OUT_ROOT = ROOT / "plot" / "high_rate_renders"
DEFAULT_CAMERA = OUT_ROOT / "selected_camera.json"

FILENAME_RE = re.compile(r"^(?P<object>.+)_(?P<method>GradPU|PUDM|ours|gt)_(?P<rate>\d+x)\.xyz$")
METHOD_ORDER = ["gt", "GradPU", "PUDM", "ours"]
RATE_ORDER = ["16x", "20x", "24x", "32x"]

# Palettes are intentionally color-blind friendly and commonly used in papers.
# The colors are assigned by upsampling rate, as requested.
PALETTES = {
    "okabe_ito": {
        "16x": [0.000, 0.447, 0.698],  # blue
        "20x": [0.902, 0.624, 0.000],  # orange
        "24x": [0.000, 0.620, 0.451],  # bluish green
        "32x": [0.835, 0.369, 0.000],  # vermillion
    },
    "nature": {
        "16x": [0.122, 0.467, 0.706],
        "20x": [1.000, 0.498, 0.055],
        "24x": [0.173, 0.627, 0.173],
        "32x": [0.839, 0.153, 0.157],
    },
    "science": {
        "16x": [0.231, 0.298, 0.753],
        "20x": [0.865, 0.865, 0.865],
        "24x": [0.706, 0.016, 0.150],
        "32x": [0.000, 0.620, 0.451],
    },
    "muted": {
        "16x": [0.282, 0.470, 0.816],
        "20x": [0.933, 0.521, 0.290],
        "24x": [0.415, 0.800, 0.392],
        "32x": [0.839, 0.372, 0.372],
    },
    "gray_plus": {
        "16x": [0.250, 0.250, 0.250],
        "20x": [0.000, 0.447, 0.698],
        "24x": [0.000, 0.620, 0.451],
        "32x": [0.835, 0.369, 0.000],
    },
}


@dataclass(frozen=True)
class CloudItem:
    path: Path
    object_name: str
    method: str
    rate: str


def import_open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise SystemExit("Open3D is not installed in this Python environment. Install it before running rendering.") from exc
    return o3d


def parse_item(path: Path) -> CloudItem | None:
    match = FILENAME_RE.match(path.name)
    if not match:
        return None
    return CloudItem(
        path=path,
        object_name=match.group("object"),
        method=match.group("method"),
        rate=match.group("rate"),
    )


def scan_items(data_root: Path) -> list[CloudItem]:
    items = []
    for path in sorted(data_root.glob("*.xyz")):
        item = parse_item(path)
        if item is not None:
            items.append(item)
    return sorted(
        items,
        key=lambda item: (
            item.object_name,
            RATE_ORDER.index(item.rate) if item.rate in RATE_ORDER else 999,
            METHOD_ORDER.index(item.method) if item.method in METHOD_ORDER else 999,
            item.path.name,
        ),
    )


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def make_pcd(o3d, points: np.ndarray, color: list[float]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, dtype=np.float64), (len(points), 1)))
    return pcd


def camera_to_json(params, width: int, height: int, source: Path, point_size: float) -> dict:
    return {
        "source_file": str(source),
        "width": width,
        "height": height,
        "point_size": point_size,
        "intrinsic": {
            "width": params.intrinsic.width,
            "height": params.intrinsic.height,
            "intrinsic_matrix": np.asarray(params.intrinsic.intrinsic_matrix).tolist(),
        },
        "extrinsic": np.asarray(params.extrinsic).tolist(),
    }


def camera_from_json(o3d, data: dict):
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(data["intrinsic"]["width"]),
        int(data["intrinsic"]["height"]),
        np.asarray(data["intrinsic"]["intrinsic_matrix"], dtype=np.float64),
    )
    params.extrinsic = np.asarray(data["extrinsic"], dtype=np.float64)
    return params


def pick_view(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    source = args.file
    if source is None:
        items = scan_items(args.data_root)
        if not items:
            raise SystemExit(f"No xyz files found in {args.data_root}")
        source = items[0].path

    item = parse_item(source)
    rate = item.rate if item else args.default_rate
    color = PALETTES[args.palette].get(rate, [0.1, 0.1, 0.1])
    points = load_xyz(source)
    pcd = make_pcd(o3d, points, color)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Pick view: {source.name}", width=args.width, height=args.height)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.asarray(args.background, dtype=np.float64)
    opt.point_size = args.point_size
    opt.light_on = False

    args.camera_out.parent.mkdir(parents=True, exist_ok=True)
    screenshot_out = args.camera_out.with_suffix(".png")

    def save_callback(vis_obj) -> bool:
        params = vis_obj.get_view_control().convert_to_pinhole_camera_parameters()
        args.camera_out.write_text(
            json.dumps(camera_to_json(params, args.width, args.height, source, args.point_size), indent=2),
            encoding="utf-8",
        )
        vis_obj.capture_screen_image(str(screenshot_out), do_render=True)
        print(f"Saved camera: {args.camera_out}")
        print(f"Saved preview: {screenshot_out}")
        return False

    vis.register_key_callback(ord("S"), save_callback)
    print("Open3D window controls:")
    print("  rotate/zoom/pan with mouse")
    print("  press S to save the current camera and preview image")
    print("  close the window after saving")
    vis.run()
    vis.destroy_window()


def render_file(
    o3d,
    item: CloudItem,
    camera: dict,
    palette: dict[str, list[float]],
    out_path: Path,
    width: int,
    height: int,
    point_size: float,
    background: list[float],
) -> None:
    points = load_xyz(item.path)
    pcd = make_pcd(o3d, points, palette.get(item.rate, [0.1, 0.1, 0.1]))
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.asarray(background, dtype=np.float64)
    opt.point_size = point_size
    opt.light_on = False

    params = camera_from_json(o3d, camera)
    vis.get_view_control().convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)
    vis.poll_events()
    vis.update_renderer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(out_path), do_render=True)
    vis.destroy_window()


def render_grid(
    o3d,
    items: list[CloudItem],
    camera: dict,
    palette: dict[str, list[float]],
    out_path: Path,
    width: int,
    height: int,
    point_size: float,
    background: list[float],
) -> None:
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)

    all_points = [load_xyz(item.path) for item in items]
    mins = np.vstack([points.min(axis=0) for points in all_points])
    maxs = np.vstack([points.max(axis=0) for points in all_points])
    span = maxs.max(axis=0) - mins.min(axis=0)
    x_step = float(span[0] * 1.35 if span[0] > 0 else 1.0)
    y_step = float(span[1] * 1.35 if span[1] > 0 else 1.0)

    for index, (item, points) in enumerate(zip(items, all_points)):
        row = index // len(METHOD_ORDER)
        col = index % len(METHOD_ORDER)
        shifted = points.copy()
        shifted[:, 0] += col * x_step
        shifted[:, 1] -= row * y_step
        vis.add_geometry(make_pcd(o3d, shifted, palette.get(item.rate, [0.1, 0.1, 0.1])))

    opt = vis.get_render_option()
    opt.background_color = np.asarray(background, dtype=np.float64)
    opt.point_size = point_size
    opt.light_on = False

    params = camera_from_json(o3d, camera)
    vis.get_view_control().convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)
    vis.poll_events()
    vis.update_renderer()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(out_path), do_render=True)
    vis.destroy_window()


def render_batch(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    items = scan_items(args.data_root)
    if not items:
        raise SystemExit(f"No xyz files found in {args.data_root}")
    camera = json.loads(args.camera.read_text(encoding="utf-8"))
    palette = PALETTES[args.palette]
    width = args.width or int(camera.get("width", 1200))
    height = args.height or int(camera.get("height", 900))
    point_size = args.point_size or float(camera.get("point_size", 2.0))

    selected = [
        item
        for item in items
        if (args.object is None or item.object_name == args.object)
        and (args.method is None or item.method == args.method)
        and (args.rate is None or item.rate == args.rate)
    ]
    if not selected:
        raise SystemExit("No files match the requested filters.")

    for item in selected:
        out_path = args.out_dir / item.object_name / item.rate / f"{item.object_name}_{item.method}_{item.rate}.png"
        render_file(o3d, item, camera, palette, out_path, width, height, point_size, args.background)
        print(f"Rendered {out_path}")

    if args.make_grids:
        grouped: dict[tuple[str, str], list[CloudItem]] = {}
        for item in selected:
            grouped.setdefault((item.object_name, item.rate), []).append(item)
        for (object_name, rate), group in grouped.items():
            ordered = sorted(group, key=lambda item: METHOD_ORDER.index(item.method) if item.method in METHOD_ORDER else 999)
            out_path = args.out_dir / object_name / f"{object_name}_{rate}_grid.png"
            render_grid(o3d, ordered, camera, palette, out_path, width * len(ordered), height, point_size, args.background)
            print(f"Rendered grid {out_path}")


def list_palettes(_: argparse.Namespace) -> None:
    print("Available rate color palettes:")
    for name, palette in PALETTES.items():
        print(f"\n{name}")
        for rate in RATE_ORDER:
            rgb = palette[rate]
            rgb255 = tuple(round(v * 255) for v in rgb)
            print(f"  {rate}: RGB {rgb} / {rgb255}")


def list_files(args: argparse.Namespace) -> None:
    items = scan_items(args.data_root)
    for item in items:
        print(json.dumps(asdict(item) | {"path": str(item.path)}, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open3D tools for high-rate point cloud visualization.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=DATA_ROOT)

    pick = sub.add_parser("pick-view", parents=[common], help="Interactively pick and save a camera view.")
    pick.add_argument("--file", type=Path, default=None, help="XYZ file to inspect. Defaults to the first parsed file.")
    pick.add_argument("--camera-out", type=Path, default=DEFAULT_CAMERA)
    pick.add_argument("--palette", choices=sorted(PALETTES), default="okabe_ito")
    pick.add_argument("--default-rate", default="16x")
    pick.add_argument("--width", type=int, default=1200)
    pick.add_argument("--height", type=int, default=900)
    pick.add_argument("--point-size", type=float, default=2.0)
    pick.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick.set_defaults(func=pick_view)

    batch = sub.add_parser("render-batch", parents=[common], help="Render all matching xyz files with a saved camera.")
    batch.add_argument("--camera", type=Path, default=DEFAULT_CAMERA)
    batch.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    batch.add_argument("--palette", choices=sorted(PALETTES), default="okabe_ito")
    batch.add_argument("--object", default=None, help="Optional object filter, e.g. kitten.")
    batch.add_argument("--method", choices=METHOD_ORDER, default=None)
    batch.add_argument("--rate", choices=RATE_ORDER, default=None)
    batch.add_argument("--width", type=int, default=None)
    batch.add_argument("--height", type=int, default=None)
    batch.add_argument("--point-size", type=float, default=None)
    batch.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    batch.add_argument("--make-grids", action="store_true", help="Also render one method-comparison grid per rate.")
    batch.set_defaults(func=render_batch)

    palettes = sub.add_parser("list-palettes", help="Print available rate color palettes.")
    palettes.set_defaults(func=list_palettes)

    files = sub.add_parser("list-files", parents=[common], help="Print parsed xyz files.")
    files.set_defaults(func=list_files)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
