from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "scannet_4x"
OUT_ROOT = ROOT / "plot" / "scannet_4x_renders"
CAMERA_DIR = OUT_ROOT / "cameras"
DEFAULT_SCENE = "scene070"

METHOD_DIRS = {
    "input": DATA_ROOT / "scannet_input",
    "GradPU": DATA_ROOT / "scannet_gradpu",
    "PUDM": DATA_ROOT / "scannet_pudm",
    "ours": DATA_ROOT / "scannet_ours",
}
METHOD_ORDER = ["input", "GradPU", "PUDM", "ours"]

# The default is estimated from the orange points in the provided reference image.
# Open3D expects RGB channels in [0, 1].
COLORS = {
    "image_orange": [1.000, 0.718, 0.000],  # approx. #FFB700
    "gold_orange": [1.000, 0.690, 0.000],  # approx. #FFB000
    "paper_orange": [0.902, 0.624, 0.000],  # Okabe-Ito orange
    "bright_orange": [1.000, 0.753, 0.000],  # approx. #FFC000
    "soft_orange": [0.961, 0.663, 0.000],  # approx. #F5A900
    "blue": [0.000, 0.447, 0.698],
    "gray": [0.350, 0.350, 0.350],
    "black": [0.050, 0.050, 0.050],
}


@dataclass(frozen=True)
class CloudItem:
    path: Path
    scene: str
    method: str


def import_open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise SystemExit("Open3D is not installed in this Python environment. Install it before running rendering.") from exc
    return o3d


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


def scan_items(scene: str, data_root: Path) -> list[CloudItem]:
    items = []
    filename = f"{scene}.xyz"
    for method in METHOD_ORDER:
        path = data_root / f"scannet_{method.lower()}" / filename
        if path.exists():
            items.append(CloudItem(path=path, scene=scene, method=method))
    return items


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


def camera_to_json(params, width: int, height: int, source: Path, scene: str, point_size: float) -> dict:
    return {
        "scene": scene,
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


def default_camera_path(scene: str) -> Path:
    return CAMERA_DIR / f"{scene}_camera.json"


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


def draw_crop_boxes(image_path: Path, crops: list[list[int]], out_path: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for crop in crops:
        left, top, right, bottom = crop
        for offset in range(4):
            draw.rectangle([left - offset, top - offset, right + offset, bottom + offset], outline=(230, 0, 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def select_crops_on_preview(image_path: Path, camera_path: Path, num_crops: int) -> None:
    from PIL import Image
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    image = Image.open(image_path).convert("RGB")
    pixels = np.asarray(image)
    image_width, image_height = image.size
    state: dict[str, object] = {"current": None, "crops": []}

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(pixels)
    ax.set_axis_off()

    def refresh_title() -> None:
        crops = state["crops"]
        ax.set_title(
            f"Drag crop {len(crops) + 1}/{num_crops}, press Enter to save it. "
            "Backspace removes last, Esc finishes.",
            fontsize=11,
        )
        fig.canvas.draw_idle()

    def onselect(eclick, erelease) -> None:
        if eclick.xdata is None or eclick.ydata is None or erelease.xdata is None or erelease.ydata is None:
            return
        x1, x2 = sorted([eclick.xdata, erelease.xdata])
        y1, y2 = sorted([eclick.ydata, erelease.ydata])
        left = max(0, min(image_width - 1, int(round(x1))))
        top = max(0, min(image_height - 1, int(round(y1))))
        right = max(left + 1, min(image_width, int(round(x2))))
        bottom = max(top + 1, min(image_height, int(round(y2))))
        state["current"] = [left, top, right, bottom]

    def save_crops_and_close() -> None:
        crops = state["crops"]
        camera = json.loads(camera_path.read_text(encoding="utf-8"))
        camera["crop_pixels"] = crops
        camera["crop_count"] = len(crops)
        camera["crop_sizes"] = [[crop[2] - crop[0], crop[3] - crop[1]] for crop in crops]
        camera_path.write_text(json.dumps(camera, indent=2), encoding="utf-8")

        for index, crop in enumerate(crops, start=1):
            crop_out = image_path.with_name(f"{image_path.stem}_crop{index}{image_path.suffix}")
            crop_image(image_path, crop, crop_out)
            print(f"Saved crop {index}: {crop_out} {crop}")
        boxed_out = image_path.with_name(f"{image_path.stem}_boxed{image_path.suffix}")
        draw_crop_boxes(image_path, crops, boxed_out)
        print(f"Saved boxed preview: {boxed_out}")
        plt.close(fig)

    def on_key(event) -> None:
        if event.key == "escape":
            if state["crops"]:
                save_crops_and_close()
            else:
                print("Crop selection skipped.")
                plt.close(fig)
            return
        if event.key == "backspace":
            crops = state["crops"]
            if crops:
                removed = crops.pop()
                print(f"Removed crop: {removed}")
            refresh_title()
            return
        if event.key not in {"enter", " "}:
            return
        crop = state.get("current")
        if crop is None:
            print("No crop rectangle selected yet.")
            return
        crops = state["crops"]
        crops.append(crop)
        print(f"Selected crop {len(crops)}/{num_crops}: {crop}")
        state["current"] = None
        if len(crops) >= num_crops:
            save_crops_and_close()
        else:
            refresh_title()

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
    refresh_title()
    plt.show()


def pick_view(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    source = args.file
    scene = source.stem
    camera_out = args.camera_out or default_camera_path(scene)
    screenshot_out = camera_out.with_suffix(".png")
    points = load_xyz(source)
    pcd = make_pcd(o3d, points, args.color)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Pick ScanNet view: {source.name}", width=args.width, height=args.height)
    vis.add_geometry(pcd)

    opt = vis.get_render_option()
    opt.background_color = np.asarray(args.background, dtype=np.float64)
    opt.point_size = args.point_size
    opt.light_on = False

    camera_out.parent.mkdir(parents=True, exist_ok=True)

    def save_callback(vis_obj) -> bool:
        params = vis_obj.get_view_control().convert_to_pinhole_camera_parameters()
        camera_out.write_text(
            json.dumps(camera_to_json(params, args.width, args.height, source, scene, args.point_size), indent=2),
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
        select_crops_on_preview(screenshot_out, camera_out, args.num_crops)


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

    crops = camera.get("crop_pixels", [])
    if crops:
        for index, crop in enumerate(crops, start=1):
            crop_out = out_path.with_name(f"{out_path.stem}_crop{index}{out_path.suffix}")
            crop_image(out_path, crop, crop_out)
        boxed_out = out_path.with_name(f"{out_path.stem}_boxed{out_path.suffix}")
        draw_crop_boxes(out_path, crops, boxed_out)


def render_batch(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    items = scan_items(args.scene, args.data_root)
    if not items:
        raise SystemExit(f"No files found for scene {args.scene} in {args.data_root}")

    if args.method is not None:
        items = [item for item in items if item.method == args.method]
    if not items:
        raise SystemExit("No files match the requested filters.")

    camera_path = args.camera or default_camera_path(args.scene)
    if not camera_path.exists():
        raise SystemExit(f"Missing camera: {camera_path}")
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    width = args.width or int(camera.get("width", 1400))
    height = args.height or int(camera.get("height", 900))
    point_size = args.point_size or float(camera.get("point_size", 1.6))

    for item in items:
        out_path = args.out_dir / item.scene / f"{item.method}_{item.scene}.png"
        render_one(o3d, item, camera, out_path, args.color, width, height, point_size, args.background)
        print(f"Rendered {out_path}")


def list_colors(_: argparse.Namespace) -> None:
    print("Available colors:")
    for name, rgb in COLORS.items():
        rgb255 = tuple(round(channel * 255) for channel in rgb)
        print(f"  {name}: RGB {rgb} / {rgb255}")
    print("You can also pass a custom color as --color r,g,b, for example --color 1.0,0.72,0.0")


def list_files(args: argparse.Namespace) -> None:
    for item in scan_items(args.scene, args.data_root):
        print(json.dumps(asdict(item) | {"path": str(item.path)}, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open3D tools for ScanNet 4x scene visualization.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=DATA_ROOT)

    pick = sub.add_parser("pick-view", parents=[common], help="Interactively pick scene camera and crop boxes.")
    pick.add_argument("--file", type=Path, default=METHOD_DIRS["ours"] / f"{DEFAULT_SCENE}.xyz")
    pick.add_argument("--camera-out", type=Path, default=None)
    pick.add_argument("--color", type=parse_color, default=COLORS["image_orange"])
    pick.add_argument("--width", type=int, default=1400)
    pick.add_argument("--height", type=int, default=900)
    pick.add_argument("--point-size", type=float, default=1.6)
    pick.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick.add_argument("--num-crops", type=int, default=2)
    pick.add_argument(
        "--select-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After saving the camera, select crop rectangles on the saved preview image.",
    )
    pick.set_defaults(func=pick_view)

    batch = sub.add_parser("render-batch", parents=[common], help="Render ScanNet scene files with a saved camera.")
    batch.add_argument("--scene", default=DEFAULT_SCENE)
    batch.add_argument("--camera", type=Path, default=None)
    batch.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    batch.add_argument("--method", choices=METHOD_ORDER, default=None)
    batch.add_argument("--color", type=parse_color, default=COLORS["image_orange"])
    batch.add_argument("--width", type=int, default=None)
    batch.add_argument("--height", type=int, default=None)
    batch.add_argument("--point-size", type=float, default=None)
    batch.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    batch.set_defaults(func=render_batch)

    colors = sub.add_parser("list-colors", help="Print available color choices.")
    colors.set_defaults(func=list_colors)

    files = sub.add_parser("list-files", parents=[common], help="Print parsed files for a scene.")
    files.add_argument("--scene", default=DEFAULT_SCENE)
    files.set_defaults(func=list_files)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
