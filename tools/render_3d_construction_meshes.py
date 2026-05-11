from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "plot" / "3d-constuction"
OUT_ROOT = DATA_ROOT / "mesh_renders"
CAMERA_DIR = OUT_ROOT / "cameras"
DEFAULT_MODEL = "camel"
MESH_DIR_SUFFIX = "_mesh"
METHOD_ORDER = [
    "GT_mesh",
    "Grad-PU_mesh",
    "PU-Dense_mesh",
    "PU-Flow_mesh",
    "PU-GCN_mesh",
    "PUDM_mesh",
    "RepKPU_mesh",
    "PDANS_mesh",
    "Ours_mesh",
]

COLORS = {
    "paper_blue": [0.000, 0.447, 0.698],  # RGB(0,114,178), common paper blue
    "nature_blue": [0.122, 0.467, 0.706],  # RGB(31,119,180)
    "deep_blue": [0.050, 0.220, 0.520],
    "cyan_blue": [0.000, 0.620, 0.800],
    "gray": [0.350, 0.350, 0.350],
    "black": [0.050, 0.050, 0.050],
}


def import_open3d():
    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        raise SystemExit("Open3D is not installed in this Python environment. Install open3d before rendering meshes.") from exc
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


def list_models(data_root: Path) -> list[str]:
    ours_dir = data_root / "Ours_mesh"
    return sorted(path.stem for path in ours_dir.glob("*.off"))


def mesh_dirs(data_root: Path) -> list[Path]:
    dirs = []
    for name in METHOD_ORDER:
        path = data_root / name
        if path.is_dir():
            dirs.append(path)
    for path in sorted(data_root.glob(f"*{MESH_DIR_SUFFIX}")):
        if path not in dirs and path.is_dir():
            dirs.append(path)
    return dirs


def default_camera_path(model_name: str) -> Path:
    return CAMERA_DIR / f"{model_name}_mesh_camera.json"


def camera_to_json(params, width: int, height: int, source: Path) -> dict:
    return {
        "source_file": str(source),
        "width": width,
        "height": height,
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


def load_mesh(o3d, path: Path, color: list[float]):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty():
        raise ValueError(f"Empty mesh: {path}")
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(np.asarray(color, dtype=np.float64))
    return mesh


def configure_render_option(vis, background: list[float], mesh_show_back_face: bool) -> None:
    opt = vis.get_render_option()
    opt.background_color = np.asarray(background, dtype=np.float64)
    opt.light_on = True
    opt.mesh_show_back_face = mesh_show_back_face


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


def draw_crop_box(image_path: Path, crop_pixels: list[int], out_path: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = crop_pixels
    for offset in range(4):
        draw.rectangle([left - offset, top - offset, right + offset, bottom + offset], outline=(230, 0, 18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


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
    ax.set_title("Drag one crop rectangle, press Enter to save. Esc skips.", fontsize=11)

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
        boxed_out = image_path.with_name(f"{image_path.stem}_boxed{image_path.suffix}")
        crop_image(image_path, crop_pixels, crop_out)
        draw_crop_box(image_path, crop_pixels, boxed_out)
        print(f"Saved crop pixels: {crop_pixels}")
        print(f"Saved crop preview: {crop_out}")
        print(f"Saved boxed preview: {boxed_out}")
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
    source = args.data_root / "Ours_mesh" / f"{args.model}.off"
    if not source.exists():
        raise SystemExit(f"Reference mesh not found: {source}")

    camera_out = args.camera_out or default_camera_path(args.model)
    preview_out = camera_out.with_suffix(".png")
    mesh = load_mesh(o3d, source, args.color)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Pick mesh view: {source.name}", width=args.width, height=args.height)
    vis.add_geometry(mesh)
    configure_render_option(vis, args.background, args.mesh_show_back_face)

    camera_out.parent.mkdir(parents=True, exist_ok=True)

    def save_callback(vis_obj) -> bool:
        params = vis_obj.get_view_control().convert_to_pinhole_camera_parameters()
        camera_out.write_text(json.dumps(camera_to_json(params, args.width, args.height, source), indent=2), encoding="utf-8")
        vis_obj.capture_screen_image(str(preview_out), do_render=True)
        print(f"Saved camera: {camera_out}")
        print(f"Saved preview: {preview_out}")
        return False

    vis.register_key_callback(ord("S"), save_callback)
    print("Open3D window controls:")
    print("  rotate/zoom/pan with mouse")
    print("  press S to save the current camera and preview image")
    print("  close the window after saving")
    vis.run()
    vis.destroy_window()

    if args.select_crop and camera_out.exists() and preview_out.exists():
        select_crop_on_preview(preview_out, camera_out)


def render_one(
    o3d,
    mesh_path: Path,
    camera: dict,
    out_path: Path,
    color: list[float],
    width: int,
    height: int,
    background: list[float],
    mesh_show_back_face: bool,
) -> None:
    mesh = load_mesh(o3d, mesh_path, color)
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(mesh)
    configure_render_option(vis, background, mesh_show_back_face)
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
        boxed_out = out_path.with_name(f"{out_path.stem}_boxed{out_path.suffix}")
        crop_image(out_path, crop_pixels, crop_out)
        draw_crop_box(out_path, crop_pixels, boxed_out)


def render_batch(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    camera_path = args.camera or default_camera_path(args.model)
    if not camera_path.exists():
        raise SystemExit(f"Missing camera file: {camera_path}")
    camera = json.loads(camera_path.read_text(encoding="utf-8"))
    width = args.width or int(camera.get("width", 1400))
    height = args.height or int(camera.get("height", 900))

    for method_dir in mesh_dirs(args.data_root):
        mesh_path = method_dir / f"{args.model}.off"
        if not mesh_path.exists():
            print(f"skip missing {mesh_path}")
            continue
        out_dir = args.out_dir / args.model
        out_path = out_dir / f"{method_dir.name}.png"
        render_one(
            o3d,
            mesh_path=mesh_path,
            camera=camera,
            out_path=out_path,
            color=args.color,
            width=width,
            height=height,
            background=args.background,
            mesh_show_back_face=args.mesh_show_back_face,
        )
        print(f"Rendered {out_path}")


def print_models(args: argparse.Namespace) -> None:
    for name in list_models(args.data_root):
        print(name)


def list_colors(_: argparse.Namespace) -> None:
    print("Available mesh colors:")
    for name, rgb in COLORS.items():
        rgb255 = tuple(round(channel * 255) for channel in rgb)
        print(f"  {name}: RGB {rgb} / {rgb255}")
    print("You can also pass a custom color as --color r,g,b, for example --color 0,0.447,0.698")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pick one Ours_mesh camera and render all same-name OFF meshes.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, default=DATA_ROOT)

    models = sub.add_parser("list-models", parents=[common], help="List the 27 available model names.")
    models.set_defaults(func=print_models)

    pick = sub.add_parser("pick-view", parents=[common], help="Pick a camera from Ours_mesh/<model>.off.")
    pick.add_argument("--model", default=DEFAULT_MODEL, help="Model stem from Ours_mesh, e.g. camel or star.")
    pick.add_argument("--camera-out", type=Path, default=None)
    pick.add_argument("--color", type=parse_color, default=COLORS["paper_blue"])
    pick.add_argument("--width", type=int, default=1400)
    pick.add_argument("--height", type=int, default=900)
    pick.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick.add_argument("--mesh-show-back-face", action="store_true")
    pick.add_argument(
        "--select-crop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optionally select one crop rectangle after saving the preview.",
    )
    pick.set_defaults(func=pick_view)

    render = sub.add_parser("render-batch", parents=[common], help="Render all *_mesh/<model>.off with the saved camera.")
    render.add_argument("--model", default=DEFAULT_MODEL, help="Model stem, e.g. camel or star.")
    render.add_argument("--camera", type=Path, default=None)
    render.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    render.add_argument("--color", type=parse_color, default=COLORS["paper_blue"])
    render.add_argument("--width", type=int, default=None)
    render.add_argument("--height", type=int, default=None)
    render.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    render.add_argument("--mesh-show-back-face", action="store_true")
    render.set_defaults(func=render_batch)

    colors = sub.add_parser("list-colors", help="Print available mesh colors.")
    colors.set_defaults(func=list_colors)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
