from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "pugan-4x"
OUT_ROOT = ROOT / "plot" / "pugan_4x_renders"
CAMERA_DIR = OUT_ROOT / "cameras"

FILENAME_RE = re.compile(r"^(?P<method>gt|GradPU|PUDM|RepKPU|PUGCN|PU-Dense|PDANS|ours)_(?P<object>camel|elk)\.xyz$")
METHOD_ORDER = ["gt", "GradPU", "PUDM", "RepKPU", "PUGCN", "PU-Dense", "PDANS", "ours"]
OBJECT_ORDER = ["camel", "elk"]

COLORS = {
    "blue": [0.000, 0.447, 0.698],
    "paper_blue": [0.122, 0.467, 0.706],
    "deep_blue": [0.050, 0.220, 0.520],
    "cyan": [0.000, 0.620, 0.800],
    "teal": [0.000, 0.620, 0.451],
    "green": [0.173, 0.627, 0.173],
    "orange": [0.902, 0.624, 0.000],
    "red": [0.835, 0.369, 0.000],
    "purple": [0.459, 0.439, 0.702],
    "gray": [0.350, 0.350, 0.350],
    "black": [0.050, 0.050, 0.050],
}


@dataclass(frozen=True)
class CloudItem:
    path: Path
    object_name: str
    method: str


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
    return CloudItem(path=path, object_name=match.group("object"), method=match.group("method"))


def scan_items(data_root: Path) -> list[CloudItem]:
    items = []
    for path in sorted(data_root.glob("*.xyz")):
        item = parse_item(path)
        if item is not None:
            items.append(item)
    return sorted(
        items,
        key=lambda item: (
            OBJECT_ORDER.index(item.object_name) if item.object_name in OBJECT_ORDER else 999,
            METHOD_ORDER.index(item.method) if item.method in METHOD_ORDER else 999,
            item.path.name,
        ),
    )


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def parse_color(value: str) -> list[float]:
    if value in COLORS:
        return COLORS[value]
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Unknown color '{value}'. Use a named color or r,g,b.")
    try:
        rgb = [float(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Bad RGB color '{value}'.") from exc
    if any(channel < 0.0 or channel > 1.0 for channel in rgb):
        raise argparse.ArgumentTypeError("RGB channels must be in [0, 1].")
    return rgb


def make_pcd(o3d, points: np.ndarray, color: list[float]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, dtype=np.float64), (len(points), 1)))
    return pcd


def camera_to_json(params, width: int, height: int, source: Path, object_name: str, point_size: float) -> dict:
    return {
        "object": object_name,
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


def default_camera_path(object_name: str) -> Path:
    return CAMERA_DIR / f"{object_name}_camera.json"


def crop_image(image_path: Path, crop_pixels: list[int], out_path: Path) -> None:
    from PIL import Image

    image = Image.open(image_path)
    width, height = image.size
    left, top, right, bottom = crop_pixels
    left = max(0, min(width - 1, int(left)))
    top = max(0, min(height - 1, int(top)))
    right = max(left + 1, min(width, int(right)))
    bottom = max(top + 1, min(height, int(bottom)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.crop((left, top, right, bottom)).save(out_path)


def select_crop_on_preview(image_path: Path, camera_path: Path) -> None:
    from PIL import Image
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    image = Image.open(image_path).convert("RGB")
    pixels = np.asarray(image)
    image_width, image_height = image.size
    selected: dict[str, list[int]] = {}

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(pixels)
    ax.set_axis_off()
    ax.set_title("Drag a rectangle, then press Enter to save crop. Press Esc to skip.", fontsize=11)

    def onselect(eclick, erelease) -> None:
        if eclick.xdata is None or eclick.ydata is None or erelease.xdata is None or erelease.ydata is None:
            return
        x1, x2 = sorted([eclick.xdata, erelease.xdata])
        y1, y2 = sorted([eclick.ydata, erelease.ydata])
        left = max(0, min(image_width - 1, int(round(x1))))
        top = max(0, min(image_height - 1, int(round(y1))))
        right = max(left + 1, min(image_width, int(round(x2))))
        bottom = max(top + 1, min(image_height, int(round(y2))))
        selected["crop_pixels"] = [left, top, right, bottom]

    def on_key(event) -> None:
        if event.key == "escape":
            print("Crop selection skipped.")
            plt.close(fig)
            return
        if event.key not in {"enter", " "}:
            return
        crop_pixels = selected.get("crop_pixels")
        if crop_pixels is None:
            print("No crop rectangle selected yet.")
            return
        camera = json.loads(camera_path.read_text(encoding="utf-8"))
        camera["crop_pixels"] = crop_pixels
        camera["crop_width"] = crop_pixels[2] - crop_pixels[0]
        camera["crop_height"] = crop_pixels[3] - crop_pixels[1]
        camera_path.write_text(json.dumps(camera, indent=2), encoding="utf-8")
        crop_out = image_path.with_name(f"{image_path.stem}_crop{image_path.suffix}")
        crop_image(image_path, crop_pixels, crop_out)
        print(f"Saved crop pixels: {crop_pixels}")
        print(f"Saved crop preview: {crop_out}")
        plt.close(fig)

    selector = RectangleSelector(
        ax,
        onselect,
        useblit=True,
        button=[1],
        minspanx=5,
        minspany=5,
        spancoords="pixels",
        interactive=True,
    )
    _ = selector
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


def pick_view(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    source = args.file
    item = parse_item(source)
    if item is None:
        raise SystemExit(f"Filename does not match METHOD_OBJECT.xyz pattern: {source}")
    if args.object is not None and item.object_name != args.object:
        raise SystemExit(f"Requested object '{args.object}' but file is '{item.object_name}'.")

    camera_out = args.camera_out or default_camera_path(item.object_name)
    screenshot_out = camera_out.with_suffix(".png")
    points = load_xyz(source)
    pcd = make_pcd(o3d, points, args.color)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Pick {item.object_name} view: {source.name}", width=args.width, height=args.height)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.asarray(args.background, dtype=np.float64)
    opt.point_size = args.point_size
    opt.light_on = False

    camera_out.parent.mkdir(parents=True, exist_ok=True)

    def save_callback(vis_obj) -> bool:
        params = vis_obj.get_view_control().convert_to_pinhole_camera_parameters()
        camera_out.write_text(
            json.dumps(
                camera_to_json(params, args.width, args.height, source, item.object_name, args.point_size),
                indent=2,
            ),
            encoding="utf-8",
        )
        vis_obj.capture_screen_image(str(screenshot_out), do_render=True)
        print(f"Saved camera: {camera_out}")
        print(f"Saved preview: {screenshot_out}")
        return False

    vis.register_key_callback(ord("S"), save_callback)
    print("Open3D window controls:")
    print("  rotate/zoom/pan with mouse")
    print("  press S to save the current camera and preview image")
    print("  close the window after saving")
    vis.run()
    vis.destroy_window()
    if args.select_crop and camera_out.exists() and screenshot_out.exists():
        select_crop_on_preview(screenshot_out, camera_out)


def render_one(
    o3d,
    item: CloudItem,
    camera: dict,
    out_path: Path,
    color: list[float],
    width: int,
    height: int,
    point_size: float,
    background: list[float],
) -> None:
    points = load_xyz(item.path)
    pcd = make_pcd(o3d, points, color)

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
    crop_pixels = camera.get("crop_pixels")
    if crop_pixels is not None:
        crop_out = out_path.with_name(f"{out_path.stem}_crop{out_path.suffix}")
        crop_image(out_path, crop_pixels, crop_out)


def render_batch(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    items = scan_items(args.data_root)
    if not items:
        raise SystemExit(f"No xyz files found in {args.data_root}")

    selected = [
        item
        for item in items
        if (args.object is None or item.object_name == args.object)
        and (args.method is None or item.method == args.method)
    ]
    if not selected:
        raise SystemExit("No files match the requested filters.")

    camera_by_object = {}
    for object_name in sorted({item.object_name for item in selected}):
        camera_path = args.camera_dir / f"{object_name}_camera.json"
        if not camera_path.exists():
            raise SystemExit(f"Missing camera for {object_name}: {camera_path}")
        camera_by_object[object_name] = json.loads(camera_path.read_text(encoding="utf-8"))

    for item in selected:
        camera = camera_by_object[item.object_name]
        width = args.width or int(camera.get("width", 1200))
        height = args.height or int(camera.get("height", 900))
        point_size = args.point_size or float(camera.get("point_size", 2.0))
        out_path = args.out_dir / item.object_name / f"{item.method}_{item.object_name}.png"
        render_one(o3d, item, camera, out_path, args.color, width, height, point_size, args.background)
        print(f"Rendered {out_path}")


def list_colors(_: argparse.Namespace) -> None:
    print("Available single-color choices:")
    for name, rgb in COLORS.items():
        rgb255 = tuple(round(channel * 255) for channel in rgb)
        print(f"  {name}: RGB {rgb} / {rgb255}")
    print("You can also pass a custom color as --color r,g,b, for example --color 0.1,0.35,0.8")


def list_files(args: argparse.Namespace) -> None:
    for item in scan_items(args.data_root):
        print(json.dumps(asdict(item) | {"path": str(item.path)}, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open3D tools for PUGAN 4x camel/elk visualization.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=DATA_ROOT)

    pick = sub.add_parser("pick-view", parents=[common], help="Interactively pick and save one object camera.")
    pick.add_argument("--file", type=Path, required=True, help="XYZ file to inspect, e.g. ours_camel.xyz.")
    pick.add_argument("--object", choices=OBJECT_ORDER, default=None, help="Optional guard against picking the wrong object.")
    pick.add_argument("--camera-out", type=Path, default=None, help="Defaults to plot/pugan_4x_renders/cameras/<object>_camera.json.")
    pick.add_argument("--color", type=parse_color, default=COLORS["blue"])
    pick.add_argument("--width", type=int, default=1200)
    pick.add_argument("--height", type=int, default=900)
    pick.add_argument("--point-size", type=float, default=2.0)
    pick.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick.add_argument(
        "--select-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After saving the camera, select a crop rectangle on the saved preview image.",
    )
    pick.set_defaults(func=pick_view)

    batch = sub.add_parser("render-batch", parents=[common], help="Render all files with object-specific saved cameras.")
    batch.add_argument("--camera-dir", type=Path, default=CAMERA_DIR)
    batch.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    batch.add_argument("--object", choices=OBJECT_ORDER, default=None)
    batch.add_argument("--method", choices=METHOD_ORDER, default=None)
    batch.add_argument("--color", type=parse_color, default=COLORS["blue"])
    batch.add_argument("--width", type=int, default=None)
    batch.add_argument("--height", type=int, default=None)
    batch.add_argument("--point-size", type=float, default=None)
    batch.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    batch.set_defaults(func=render_batch)

    colors = sub.add_parser("list-colors", help="Print available single-color choices.")
    colors.set_defaults(func=list_colors)

    files = sub.add_parser("list-files", parents=[common], help="Print parsed xyz files.")
    files.set_defaults(func=list_files)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
