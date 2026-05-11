from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "open3d_dual_view"

COLORS = {
    "orange": [1.000, 0.718, 0.000],
    "blue": [0.000, 0.447, 0.698],
    "green": [0.000, 0.620, 0.451],
    "red": [0.835, 0.369, 0.000],
    "purple": [0.459, 0.439, 0.702],
    "gray": [0.350, 0.350, 0.350],
    "black": [0.050, 0.050, 0.050],
}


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


def load_xyz(path: Path) -> np.ndarray:
    points = np.loadtxt(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Bad xyz file: {path}")
    return points[:, :3]


def bbox_diagonal(points: np.ndarray) -> float:
    span = points.max(axis=0) - points.min(axis=0)
    return float(np.linalg.norm(span))


def make_pcd(o3d, points: np.ndarray, color: list[float]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, dtype=np.float64), (len(points), 1)))
    return pcd


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Zero-length direction vector is not allowed.")
    return vector / norm


def rotation_matrix_from_z(direction: np.ndarray) -> np.ndarray:
    target = normalize_vector(direction.astype(np.float64))
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(z_axis, target)
    dot = float(np.clip(np.dot(z_axis, target), -1.0, 1.0))
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm <= 1e-12:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + skew + (skew @ skew) * ((1.0 - dot) / (cross_norm**2))


def make_sphere(o3d, center: np.ndarray, radius: float, color: list[float]):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(np.asarray(color, dtype=np.float64))
    mesh.translate(center.astype(np.float64))
    return mesh


def make_arrow(
    o3d,
    origin: np.ndarray,
    direction: np.ndarray,
    length: float,
    color: list[float],
    cylinder_radius: float,
    cone_radius: float,
    cone_height: float,
):
    mesh = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=float(cylinder_radius),
        cone_radius=float(cone_radius),
        cylinder_height=float(max(length - cone_height, 1e-6)),
        cone_height=float(cone_height),
    )
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(np.asarray(color, dtype=np.float64))
    mesh.rotate(rotation_matrix_from_z(np.asarray(direction, dtype=np.float64)), center=np.zeros(3))
    mesh.translate(origin.astype(np.float64))
    return mesh


def parse_annotations(path: Path | None) -> dict | None:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_annotation_geometries(o3d, points: np.ndarray, annotations: dict | None) -> list:
    if not annotations:
        return []
    diag = bbox_diagonal(points)
    if diag <= 1e-12:
        diag = 1.0

    default_sphere_scale = float(annotations.get("default_sphere_scale", 1.0))
    default_arrow_length_scale = float(annotations.get("default_arrow_length_scale", 0.08))
    default_arrow_color = annotations.get("default_arrow_color", COLORS["red"])
    default_cylinder_radius_scale = float(annotations.get("default_cylinder_radius_scale", 0.004))
    default_cone_radius_scale = float(annotations.get("default_cone_radius_scale", 0.008))
    default_cone_height_scale = float(annotations.get("default_cone_height_scale", 0.018))
    base_radius_scale = float(annotations.get("base_radius_scale", 0.006))

    sphere_base_radius = diag * base_radius_scale
    geometries = []
    for item in annotations.get("annotations", []):
        if "point" in item:
            point = np.asarray(item["point"], dtype=np.float64)
        elif "index" in item:
            index = int(item["index"])
            if index < 0 or index >= len(points):
                raise IndexError(f"Annotation point index out of range: {index}")
            point = points[index]
        else:
            raise ValueError("Each annotation needs either 'point' or 'index'.")

        point_color = item.get("point_color", default_arrow_color)
        sphere_scale = float(item.get("sphere_scale", default_sphere_scale))
        sphere_radius = sphere_base_radius * sphere_scale
        geometries.append(make_sphere(o3d, point, sphere_radius, point_color))

        if "arrow_direction" in item:
            direction = np.asarray(item["arrow_direction"], dtype=np.float64)
            arrow_length_value = item.get("arrow_length")
            arrow_length = float(diag * default_arrow_length_scale if arrow_length_value is None else arrow_length_value)
            arrow_color = item.get("arrow_color", default_arrow_color)
            cylinder_radius_value = item.get("cylinder_radius")
            cone_radius_value = item.get("cone_radius")
            cone_height_value = item.get("cone_height")
            cylinder_radius = float(
                diag * default_cylinder_radius_scale if cylinder_radius_value is None else cylinder_radius_value
            )
            cone_radius = float(diag * default_cone_radius_scale if cone_radius_value is None else cone_radius_value)
            cone_height = float(diag * default_cone_height_scale if cone_height_value is None else cone_height_value)
            geometries.append(
                make_arrow(
                    o3d,
                    point,
                    direction,
                    arrow_length,
                    arrow_color,
                    cylinder_radius,
                    cone_radius,
                    cone_height,
                )
            )
    return geometries


def camera_to_dict(params, width: int, height: int, source: Path, point_size: float) -> dict:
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


def camera_from_dict(o3d, data: dict):
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(data["intrinsic"]["width"]),
        int(data["intrinsic"]["height"]),
        np.asarray(data["intrinsic"]["intrinsic_matrix"], dtype=np.float64),
    )
    params.extrinsic = np.asarray(data["extrinsic"], dtype=np.float64)
    return params


def rotate_camera_180_clockwise(camera: dict) -> dict:
    """Roll the camera 180 degrees around its optical axis.

    In pinhole camera coordinates this is equivalent to negating camera x/y
    while keeping z unchanged. The camera center and viewing direction stay the
    same; the image is rotated 180 degrees clockwise in the screen plane.
    """
    rotated = json.loads(json.dumps(camera))
    extrinsic = np.asarray(rotated["extrinsic"], dtype=np.float64)
    roll = np.eye(4, dtype=np.float64)
    roll[0, 0] = -1.0
    roll[1, 1] = -1.0
    rotated["extrinsic"] = (roll @ extrinsic).tolist()
    rotated["rotation"] = "clockwise_180_screen_roll"
    return rotated


def apply_camera(vis, o3d, camera: dict) -> None:
    params = camera_from_dict(o3d, camera)
    vis.get_view_control().convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)
    vis.poll_events()
    vis.update_renderer()


def configure_render_option(vis, color: list[float], point_size: float, background: list[float]) -> None:
    opt = vis.get_render_option()
    opt.background_color = np.asarray(background, dtype=np.float64)
    opt.point_size = point_size
    opt.light_on = False


def write_camera_bundle(path: Path, current: dict, rotated: dict) -> None:
    bundle = {
        "views": {
            "current": current,
            "rotated_180": rotated,
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    path.with_name(f"{path.stem}_current.json").write_text(json.dumps(current, indent=2), encoding="utf-8")
    path.with_name(f"{path.stem}_rotated_180.json").write_text(json.dumps(rotated, indent=2), encoding="utf-8")


def load_view_json(path: Path, view: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "views" in data:
        return data["views"][view]
    return data


def default_annotation_path(input_path: Path) -> Path:
    return DEFAULT_OUT / f"{input_path.stem}_annotations.json"


def pick_view(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    points = load_xyz(args.input)
    pcd = make_pcd(o3d, points, args.color)

    camera_json = args.camera_out or (DEFAULT_OUT / f"{args.input.stem}_views.json")
    current_png = camera_json.with_name(f"{camera_json.stem}_current.png")
    rotated_png = camera_json.with_name(f"{camera_json.stem}_rotated_180.png")

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"Pick view: {args.input.name}", width=args.width, height=args.height)
    vis.add_geometry(pcd)
    configure_render_option(vis, args.color, args.point_size, args.background)

    def save_callback(vis_obj) -> bool:
        params = vis_obj.get_view_control().convert_to_pinhole_camera_parameters()
        current = camera_to_dict(params, args.width, args.height, args.input, args.point_size)
        rotated = rotate_camera_180_clockwise(current)

        camera_json.parent.mkdir(parents=True, exist_ok=True)
        vis_obj.capture_screen_image(str(current_png), do_render=True)
        apply_camera(vis_obj, o3d, rotated)
        vis_obj.capture_screen_image(str(rotated_png), do_render=True)
        write_camera_bundle(camera_json, current, rotated)

        print(f"Saved camera bundle: {camera_json}")
        print(f"Saved current camera: {camera_json.with_name(f'{camera_json.stem}_current.json')}")
        print(f"Saved rotated camera: {camera_json.with_name(f'{camera_json.stem}_rotated_180.json')}")
        print(f"Saved current image: {current_png}")
        print(f"Saved rotated image: {rotated_png}")
        return False

    vis.register_key_callback(ord("S"), save_callback)
    print("Open3D window controls:")
    print("  rotate/zoom/pan with mouse")
    print("  press S to save current view, current image, 180-degree rotated view and rotated image")
    print("  close the window after saving")
    vis.run()
    vis.destroy_window()


def pick_points(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    points = load_xyz(args.input)
    pcd = make_pcd(o3d, points, args.color)

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name=f"Pick points: {args.input.name}", width=args.width, height=args.height)
    vis.add_geometry(pcd)
    configure_render_option(vis, args.color, args.point_size, args.background)

    print("Open3D point picking controls:")
    print("  Shift + left click: pick point")
    print("  Shift + right click: undo last point")
    print("  press Q to finish and save picked points")
    vis.run()
    vis.destroy_window()

    picked = vis.get_picked_points()
    if not picked:
        raise SystemExit("No points were picked.")
    if args.count is not None and len(picked) != args.count:
        print(f"Warning: expected {args.count} points, but picked {len(picked)}.")

    output = args.output or default_annotation_path(args.input)
    annotations = {
        "source_file": str(args.input),
        "default_sphere_scale": args.default_sphere_scale,
        "default_arrow_length_scale": args.default_arrow_length_scale,
        "default_arrow_color": args.arrow_color,
        "default_cylinder_radius_scale": args.default_cylinder_radius_scale,
        "default_cone_radius_scale": args.default_cone_radius_scale,
        "default_cone_height_scale": args.default_cone_height_scale,
        "base_radius_scale": args.base_radius_scale,
        "annotations": [],
    }
    for index in picked:
        point = points[int(index)].tolist()
        annotations["annotations"].append(
            {
                "index": int(index),
                "point": point,
                "sphere_scale": 1.0,
                "point_color": args.arrow_color,
                "arrow_direction": args.default_arrow_direction,
                "arrow_length": None,
                "arrow_color": args.arrow_color,
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
    print(f"Saved annotation template: {output}")
    print("Edit each annotation's 'arrow_direction' and optional radii/length if needed before rendering.")


def render_one(args: argparse.Namespace) -> None:
    o3d = import_open3d()
    camera = load_view_json(args.camera, args.view)
    annotations = parse_annotations(args.annotations)
    width = args.width or int(camera.get("width", 1200))
    height = args.height or int(camera.get("height", 900))
    point_size = args.point_size or float(camera.get("point_size", 2.0))
    out_path = args.output or (DEFAULT_OUT / f"{args.input.stem}_{args.view}.png")

    points = load_xyz(args.input)
    pcd = make_pcd(o3d, points, args.color)
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(pcd)
    for geometry in build_annotation_geometries(o3d, points, annotations):
        vis.add_geometry(geometry)
    configure_render_option(vis, args.color, point_size, args.background)
    apply_camera(vis, o3d, camera)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.capture_screen_image(str(out_path), do_render=True)
    vis.destroy_window()
    print(f"Rendered {out_path}")


def render_both(args: argparse.Namespace) -> None:
    for view in ["current", "rotated_180"]:
        output = args.out_dir / f"{args.input.stem}_{view}.png"
        render_args = argparse.Namespace(**vars(args))
        render_args.view = view
        render_args.output = output
        render_one(render_args)


def list_colors(_: argparse.Namespace) -> None:
    print("Available colors:")
    for name, rgb in COLORS.items():
        rgb255 = tuple(round(channel * 255) for channel in rgb)
        print(f"  {name}: RGB {rgb} / {rgb255}")
    print("You can also pass a custom color as --color r,g,b, for example --color 1.0,0.72,0.0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pick one Open3D view and render current/180-degree rotated views.")
    sub = parser.add_subparsers(dest="command", required=True)

    pick = sub.add_parser("pick-view", help="Interactively pick and save current + 180-degree rotated camera views.")
    pick.add_argument("input", type=Path)
    pick.add_argument("--camera-out", type=Path, default=None)
    pick.add_argument("--color", type=parse_color, default=COLORS["orange"])
    pick.add_argument("--width", type=int, default=1200)
    pick.add_argument("--height", type=int, default=900)
    pick.add_argument("--point-size", type=float, default=2.0)
    pick.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick.set_defaults(func=pick_view)

    pick_points_cmd = sub.add_parser(
        "pick-points",
        help="Interactively pick points and save an annotation template for enlarged points and arrows.",
    )
    pick_points_cmd.add_argument("input", type=Path)
    pick_points_cmd.add_argument("--output", type=Path, default=None)
    pick_points_cmd.add_argument("--count", type=int, default=None)
    pick_points_cmd.add_argument("--color", type=parse_color, default=COLORS["orange"])
    pick_points_cmd.add_argument("--arrow-color", type=parse_color, default=COLORS["red"])
    pick_points_cmd.add_argument("--default-arrow-direction", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    pick_points_cmd.add_argument("--default-sphere-scale", type=float, default=1.8)
    pick_points_cmd.add_argument("--default-arrow-length-scale", type=float, default=0.08)
    pick_points_cmd.add_argument("--default-cylinder-radius-scale", type=float, default=0.004)
    pick_points_cmd.add_argument("--default-cone-radius-scale", type=float, default=0.008)
    pick_points_cmd.add_argument("--default-cone-height-scale", type=float, default=0.018)
    pick_points_cmd.add_argument("--base-radius-scale", type=float, default=0.006)
    pick_points_cmd.add_argument("--width", type=int, default=1200)
    pick_points_cmd.add_argument("--height", type=int, default=900)
    pick_points_cmd.add_argument("--point-size", type=float, default=2.0)
    pick_points_cmd.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    pick_points_cmd.set_defaults(func=pick_points)

    render = sub.add_parser("render", help="Render one xyz file with one saved view.")
    render.add_argument("input", type=Path)
    render.add_argument("--camera", type=Path, required=True)
    render.add_argument("--view", choices=["current", "rotated_180"], default="current")
    render.add_argument("-o", "--output", type=Path, default=None)
    render.add_argument("--annotations", type=Path, default=None)
    render.add_argument("--color", type=parse_color, default=COLORS["orange"])
    render.add_argument("--width", type=int, default=None)
    render.add_argument("--height", type=int, default=None)
    render.add_argument("--point-size", type=float, default=None)
    render.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    render.set_defaults(func=render_one)

    both = sub.add_parser("render-both", help="Render one xyz file with both saved views.")
    both.add_argument("input", type=Path)
    both.add_argument("--camera", type=Path, required=True)
    both.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    both.add_argument("--annotations", type=Path, default=None)
    both.add_argument("--color", type=parse_color, default=COLORS["orange"])
    both.add_argument("--width", type=int, default=None)
    both.add_argument("--height", type=int, default=None)
    both.add_argument("--point-size", type=float, default=None)
    both.add_argument("--background", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    both.set_defaults(func=render_both)

    colors = sub.add_parser("list-colors", help="Print available color choices.")
    colors.set_defaults(func=list_colors)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
