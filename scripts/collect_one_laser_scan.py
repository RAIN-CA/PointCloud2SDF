# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
Collect ONE LiDAR-like scan pointcloud using MultiMeshRayCaster,
and export a local BEV collision grid for a unit-cube robot computed
*from pointcloud only* (after ground filtering).

Run:
    ./isaaclab.sh -p scripts/collect_one_laser_scan.py --headless
    ./isaaclab.sh -p scripts/collect_one_laser_scan.py
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Collect one LiDAR-like scan and save NPZ with BEV grid labels.")
parser.add_argument("--seed", type=int, default=0)

# Scene fill: sample obstacles uniformly in a SQUARE field: x,y in [-radius, radius]
parser.add_argument("--num_obstacles", type=int, default=80)
parser.add_argument("--radius", type=float, default=25.0, help="Half-extent of square field: [-r, r] in XY.")
parser.add_argument("--min_size", type=float, default=0.6)
parser.add_argument("--max_size", type=float, default=2.2)
parser.add_argument("--min_gap", type=float, default=0.4)
parser.add_argument("--max_tries", type=int, default=800)

parser.add_argument("--sensor_height", type=float, default=1.2)
parser.add_argument("--max_distance", type=float, default=80.0)

# Gazebo-like scan geometry
parser.add_argument("--hmin_deg", type=float, default=-180.0)
parser.add_argument("--hmax_deg", type=float, default=180.0)
parser.add_argument("--hres_deg", type=float, default=0.4)
parser.add_argument("--channels", type=int, default=128)
parser.add_argument("--vmin_deg", type=float, default=-30.0)
parser.add_argument("--vmax_deg", type=float, default=30.0)

# Local BEV grid centered at robot/sensor
parser.add_argument("--bev_half_extent", type=float, default=12.0, help="Half size (m) of BEV square centered at robot.")
parser.add_argument("--bev_res", type=float, default=0.2, help="BEV grid resolution (m/cell).")
parser.add_argument("--safe_sat", type=float, default=2.0, help="Safety saturation distance (m) for risk map.")
parser.add_argument(
    "--robot_half", type=float, default=0.5, help="Half edge length of unit cube robot (default 0.5 for 1m cube)."
)

# Ground filtering knobs (match your dataset_npz.py style)
parser.add_argument("--ground_pctl", type=float, default=2.0)
parser.add_argument("--ground_margin", type=float, default=0.10)
parser.add_argument("--ground_min_keep", type=int, default=2000)
parser.add_argument("--z_min", type=float, default=-3.0)
parser.add_argument("--z_max", type=float, default=3.0)

parser.add_argument("--save_dir", type=str, default="data/pointclouds")
parser.add_argument("--tag", type=str, default="scan")
parser.add_argument("--debug_vis", action="store_true")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Imports requiring the app
# -----------------------------------------------------------------------------
import torch
import isaaclab.sim as sim_utils
import isaaclab.sim.utils.prims as prim_utils
from isaaclab.sim import SimulationContext
from isaaclab.sensors.ray_caster import patterns
from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.assets import RigidObject, RigidObjectCfg

WORLD_ROOT = "/World"
OBST_ROOT = "/World/Obstacles"
SENSOR_ROOT = "/World/Sensors"
GROUND_PRIM = "/World/defaultGroundPlane"
SENSOR_CARRIER_PRIM = "/World/Sensors/LaserBody"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _rand(a: float, b: float) -> float:
    return random.uniform(float(a), float(b))


def _xy_half_diag_box(sx: float, sy: float) -> float:
    return 0.5 * math.sqrt(sx * sx + sy * sy)


def _safe_xy_radius(shape: str, params: dict) -> float:
    """Conservative XY bounding radius for overlap checks / circle-approx SDF."""
    if shape in ("box", "mesh_box"):
        return _xy_half_diag_box(params["sx"], params["sy"])
    if shape in ("sphere", "cylinder", "capsule", "cone"):
        return float(params["r"])
    return float(params.get("r", params.get("sx", 1.0))) * 0.5


def _available_shapes() -> list[str]:
    shapes = ["mesh_box"]
    if hasattr(sim_utils, "SphereCfg"):
        shapes.append("sphere")
    if hasattr(sim_utils, "CylinderCfg"):
        shapes.append("cylinder")
    if hasattr(sim_utils, "CapsuleCfg"):
        shapes.append("capsule")
    if hasattr(sim_utils, "ConeCfg"):
        shapes.append("cone")
    return shapes


def _sample_shape_and_params(min_size: float, max_size: float) -> tuple[str, dict]:
    shapes = _available_shapes()

    weights = {s: 1.0 for s in shapes}
    if "mesh_box" in weights:
        weights["mesh_box"] = 2.0

    total = sum(weights.values())
    r = random.random() * total
    acc = 0.0
    shape = shapes[-1]
    for s in shapes:
        acc += weights[s]
        if r <= acc:
            shape = s
            break

    if shape in ("mesh_box", "box"):
        sx = _rand(min_size, max_size)
        sy = _rand(min_size, max_size)
        sz = _rand(min_size, max_size)
        return shape, {"sx": sx, "sy": sy, "sz": sz}

    if shape == "sphere":
        rad = 0.5 * _rand(min_size, max_size)
        return shape, {"r": rad}

    if shape == "cylinder":
        rad = 0.35 * _rand(min_size, max_size)
        h = _rand(min_size, max_size) * 1.2
        return shape, {"r": rad, "h": h}

    if shape == "capsule":
        rad = 0.30 * _rand(min_size, max_size)
        h = _rand(min_size, max_size) * 1.0
        return shape, {"r": rad, "h": h}

    if shape == "cone":
        rad = 0.40 * _rand(min_size, max_size)
        h = _rand(min_size, max_size) * 1.4
        return shape, {"r": rad, "h": h}

    sx = _rand(min_size, max_size)
    sy = _rand(min_size, max_size)
    sz = _rand(min_size, max_size)
    return "mesh_box", {"sx": sx, "sy": sy, "sz": sz}


# -----------------------------------------------------------------------------
# Ground filtering + Pointcloud-based BEV collision grid for unit cube
# -----------------------------------------------------------------------------
def filter_ground_points(
    pts_w: np.ndarray,               # (N,3)
    sensor_z: float,
    center_xy: tuple[float, float],
    bev_half_extent: float,
    z_min: float = -3.0,
    z_max: float = 3.0,
    pctl: float = 2.0,               # percentile for ground
    margin: float = 0.10,            # meters above ground percentile
    min_keep: int = 2000,
) -> np.ndarray:
    """
    Filter ground points using percentile in ROI, relative to sensor_z.
    """
    if pts_w.size == 0:
        return pts_w

    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    half = float(bev_half_extent)

    x = pts_w[:, 0].astype(np.float32) - np.float32(cx0)
    y = pts_w[:, 1].astype(np.float32) - np.float32(cy0)
    z = pts_w[:, 2].astype(np.float32)

    m_roi = (
        (x >= -half) & (x <= half) &
        (y >= -half) & (y <= half) &
        (z >= np.float32(z_min)) & (z <= np.float32(z_max))
    )
    pts_roi = pts_w[m_roi]
    if pts_roi.shape[0] < 200:
        return pts_w

    z_roi = pts_roi[:, 2].astype(np.float32)
    z_rel_roi = z_roi - np.float32(sensor_z)

    g = np.float32(np.percentile(z_rel_roi, float(pctl)))
    thr = g + np.float32(float(margin))

    z_rel_all = z - np.float32(sensor_z)
    keep = (z_rel_all >= thr)

    pts_f = pts_w[keep]
    if pts_f.shape[0] < int(min_keep):
        return pts_w
    return pts_f


def _distance_to_nearest_obstacle(occ_pts: np.ndarray, res: float) -> np.ndarray:
    """
    occ_pts: (H,W) uint8 {0,1}, 1=obstacle observed by pointcloud
    returns: dist_m (H,W) float32 distance in meters to nearest occ cell
    """
    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore

        free = (occ_pts == 0).astype(np.uint8)
        dist = distance_transform_edt(free).astype(np.float32) * np.float32(res)
        return dist
    except Exception:
        pass

    # fallback
    H, W = occ_pts.shape
    ys, xs = np.where(occ_pts > 0)
    if xs.size == 0:
        return np.full((H, W), 1e6, dtype=np.float32)

    gy = np.arange(H, dtype=np.float32)[:, None]
    gx = np.arange(W, dtype=np.float32)[None, :]

    dist2_min = np.full((H, W), 1e12, dtype=np.float32)
    chunk = 2048
    for i in range(0, xs.size, chunk):
        xs_c = xs[i:i + chunk].astype(np.float32)
        ys_c = ys[i:i + chunk].astype(np.float32)
        for x0, y0 in zip(xs_c, ys_c):
            d2 = (gx - x0) ** 2 + (gy - y0) ** 2
            dist2_min = np.minimum(dist2_min, d2)

    return np.sqrt(dist2_min).astype(np.float32) * np.float32(res)


def build_local_bev_from_points(
    points_w: np.ndarray,               # (N,3) AFTER ground filter
    center_xy: tuple[float, float],
    bev_half_extent: float,
    bev_res: float,
    robot_half: float,
    safe_sat: float,
) -> dict:
    """
    Build BEV maps *from pointcloud only*:
      - occ_pts: observed obstacle occupancy from points (cell hit => 1)
      - dist_m: distance to nearest occupied cell (meters)
      - clearance: dist_m - r_robot
      - occ: clearance <= 0  (unit cube collision in XY, circle approx)
      - risk: saturated [0,1]
    """
    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    half = float(bev_half_extent)
    res = float(bev_res)

    xs = np.arange(cx0 - half, cx0 + half + 1e-9, res, dtype=np.float32)
    ys = np.arange(cy0 - half, cy0 + half + 1e-9, res, dtype=np.float32)
    H, W = ys.size, xs.size

    if points_w.size == 0:
        occ_pts = np.zeros((H, W), dtype=np.uint8)
    else:
        x = points_w[:, 0].astype(np.float32) - np.float32(cx0)
        y = points_w[:, 1].astype(np.float32) - np.float32(cy0)

        m = (x >= -half) & (x <= half) & (y >= -half) & (y <= half)
        x = x[m]
        y = y[m]

        ix = np.floor((x + np.float32(half)) / np.float32(res)).astype(np.int64)
        iy = np.floor((y + np.float32(half)) / np.float32(res)).astype(np.int64)
        ix = np.clip(ix, 0, W - 1)
        iy = np.clip(iy, 0, H - 1)

        occ_pts = np.zeros((H, W), dtype=np.uint8)
        occ_pts[iy, ix] = 1

    dist_m = _distance_to_nearest_obstacle(occ_pts, res=res)

    r_robot = float(math.sqrt(robot_half * robot_half + robot_half * robot_half))
    clearance = dist_m - np.float32(r_robot)

    occ = (clearance <= 0.0).astype(np.uint8)

    d_safe = float(safe_sat)
    risk = np.clip((d_safe - clearance) / d_safe, 0.0, 1.0).astype(np.float32)
    clearance_sat = np.minimum(clearance, np.float32(d_safe)).astype(np.float32)

    return {
        "xs": xs,
        "ys": ys,
        "robot_radius_xy": np.float32(r_robot),
        "occ_pts": occ_pts,
        "dist_m": dist_m.astype(np.float32),
        "clearance": clearance.astype(np.float32),
        "clearance_sat": clearance_sat,
        "occ": occ,
        "risk": risk,
    }


# -----------------------------------------------------------------------------
# Scene design
# -----------------------------------------------------------------------------
def design_scene() -> tuple[list[str], list[dict], RigidObject]:
    """
    Create ground/light/obstacles and a physics sensor carrier.

    Obstacles are sampled UNIFORMLY in a SQUARE region: x,y in [-radius, radius]
    to "fill the field" (no circular/ring bias).
    """
    prim_utils.create_prim(OBST_ROOT, "Xform")
    prim_utils.create_prim(SENSOR_ROOT, "Xform")

    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func(GROUND_PRIM, cfg_ground)

    cfg_light = sim_utils.DistantLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/lightDistant", cfg_light, translation=(1.0, 0.0, 10.0))

    carrier_cfg = RigidObjectCfg(
        prim_path=SENSOR_CARRIER_PRIM,
        spawn=sim_utils.SphereCfg(
            radius=0.05,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    )
    carrier = RigidObject(carrier_cfg)

    random.seed(args_cli.seed)

    placed_xy: list[tuple[float, float, float]] = []
    obstacle_paths: list[str] = []
    obstacle_meta: list[dict] = []

    field = float(args_cli.radius)
    n_req = int(args_cli.num_obstacles)

    for i in range(n_req):
        shape, params = _sample_shape_and_params(args_cli.min_size, args_cli.max_size)
        bound_r = _safe_xy_radius(shape, params)

        ok = False
        x = y = 0.0
        for _ in range(int(args_cli.max_tries)):
            x = random.uniform(-field, field)
            y = random.uniform(-field, field)

            if math.sqrt(x * x + y * y) < (bound_r + float(args_cli.min_gap)):
                continue

            good = True
            for (px, py, pr) in placed_xy:
                if math.sqrt((x - px) ** 2 + (y - py) ** 2) < (bound_r + pr + float(args_cli.min_gap)):
                    good = False
                    break
            if not good:
                continue

            ok = True
            break

        if not ok:
            print(f"[WARN] Failed to place obstacle {i} after {args_cli.max_tries} tries. Skipping.")
            continue

        prim_path = f"{OBST_ROOT}/Obs_{i:03d}"
        color = (random.random(), random.random(), random.random())

        if shape == "mesh_box":
            sx, sy, sz = float(params["sx"]), float(params["sy"]), float(params["sz"])
            z = 0.5 * sz
            cfg = sim_utils.MeshCuboidCfg(
                size=(sx, sy, sz),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))

        elif shape == "sphere" and hasattr(sim_utils, "SphereCfg"):
            rad = float(params["r"])
            z = rad
            cfg = sim_utils.SphereCfg(
                radius=rad,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))

        elif shape == "cylinder" and hasattr(sim_utils, "CylinderCfg"):
            rad = float(params["r"])
            h = float(params["h"])
            z = 0.5 * h
            cfg = sim_utils.CylinderCfg(
                radius=rad,
                height=h,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))

        elif shape == "capsule" and hasattr(sim_utils, "CapsuleCfg"):
            rad = float(params["r"])
            h = float(params["h"])
            z = rad + 0.5 * h
            cfg = sim_utils.CapsuleCfg(
                radius=rad,
                height=h,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))

        elif shape == "cone" and hasattr(sim_utils, "ConeCfg"):
            rad = float(params["r"])
            h = float(params["h"])
            z = 0.5 * h
            cfg = sim_utils.ConeCfg(
                radius=rad,
                height=h,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))

        else:
            sx = float(params.get("sx", _rand(args_cli.min_size, args_cli.max_size)))
            sy = float(params.get("sy", _rand(args_cli.min_size, args_cli.max_size)))
            sz = float(params.get("sz", _rand(args_cli.min_size, args_cli.max_size)))
            z = 0.5 * sz
            cfg = sim_utils.MeshCuboidCfg(
                size=(sx, sy, sz),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            )
            cfg.func(prim_path, cfg, translation=(x, y, z))
            shape = "mesh_box"
            params = {"sx": sx, "sy": sy, "sz": sz}
            bound_r = _safe_xy_radius(shape, params)

        placed_xy.append((x, y, bound_r))
        obstacle_paths.append(prim_path)
        obstacle_meta.append(
            {
                "prim_path": prim_path,
                "shape": shape,
                "params": params,
                "pose": {"x": float(x), "y": float(y), "z": float(z)},
                "bound_r_xy": float(bound_r),
            }
        )

    print(f"[INFO] Spawned obstacles: {len(obstacle_paths)} / requested {args_cli.num_obstacles}")
    return obstacle_paths, obstacle_meta, carrier


def define_sensor(obstacle_paths: list[str]) -> MultiMeshRayCaster:
    if hasattr(patterns, "LidarPatternCfg"):
        pattern_cfg = patterns.LidarPatternCfg(
            channels=int(args_cli.channels),
            vertical_fov_range=(float(args_cli.vmin_deg), float(args_cli.vmax_deg)),
            horizontal_fov_range=(float(args_cli.hmin_deg), float(args_cli.hmax_deg)),
            horizontal_res=float(args_cli.hres_deg),
        )
    else:
        pattern_cfg = patterns.GridPatternCfg(resolution=0.1, size=(2.0, 2.0))

    targets: list[object] = [GROUND_PRIM]
    for p in obstacle_paths:
        targets.append(
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr=p,
                is_shared=True,
                merge_prim_meshes=True,
                track_mesh_transforms=False,
            )
        )

    print(f"[INFO] Raycast targets_count = {len(targets)} (ground + obstacles)")

    need = float(args_cli.bev_half_extent) * math.sqrt(2.0)
    if float(args_cli.max_distance) < need:
        print(
            f"[WARN] max_distance={args_cli.max_distance:.1f}m < bev_half_extent*sqrt(2)={need:.1f}m. "
            "Point cloud may not fully cover BEV square."
        )

    cfg = MultiMeshRayCasterCfg(
        prim_path=SENSOR_CARRIER_PRIM,
        mesh_prim_paths=targets,
        ray_alignment="world",
        pattern_cfg=pattern_cfg,
        update_period=0.0,
        max_distance=float(args_cli.max_distance),
        update_mesh_ids=False,  # your build workaround
        reference_meshes=True,
        debug_vis=(args_cli.debug_vis and (not args_cli.headless)),
    )
    return MultiMeshRayCaster(cfg=cfg)


def save_npz(ray: MultiMeshRayCaster, obstacle_meta: list[dict], out_path: Path) -> None:
    data = ray.data
    hits0 = data.ray_hits_w[0].detach().cpu().numpy()  # (N,3)
    pos0 = data.pos_w[0].detach().cpu().numpy()        # (3,)
    quat0 = data.quat_w[0].detach().cpu().numpy()      # (4,)

    finite = np.isfinite(hits0).all(axis=1)
    points = hits0[finite]

    print(f"[DBG] finite_hits = {int(finite.sum())} / {hits0.shape[0]}")
    if points.shape[0] > 0:
        print(f"[DBG] raw_points_z_range = [{points[:, 2].min():.3f}, {points[:, 2].max():.3f}]")

    # -----------------------------
    # NEW: ground filtering
    # -----------------------------
    points_fg = filter_ground_points(
        pts_w=points,
        sensor_z=float(pos0[2]),
        center_xy=(float(pos0[0]), float(pos0[1])),
        bev_half_extent=float(args_cli.bev_half_extent),
        z_min=float(args_cli.z_min),
        z_max=float(args_cli.z_max),
        pctl=float(args_cli.ground_pctl),
        margin=float(args_cli.ground_margin),
        min_keep=int(args_cli.ground_min_keep),
    )

    if points_fg.shape[0] > 0:
        print(f"[DBG] fg_points_z_range = [{points_fg[:, 2].min():.3f}, {points_fg[:, 2].max():.3f}]")
    print(f"[DBG] ground_filter kept {points_fg.shape[0]} / {points.shape[0]} points")

    # -----------------------------
    # NEW: BEV maps from pointcloud only
    # -----------------------------
    bev = build_local_bev_from_points(
        points_w=points_fg,
        center_xy=(float(pos0[0]), float(pos0[1])),
        bev_half_extent=float(args_cli.bev_half_extent),
        bev_res=float(args_cli.bev_res),
        robot_half=float(args_cli.robot_half),
        safe_sat=float(args_cli.safe_sat),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        # point cloud
        points=points,
        points_w=points,
        points_fg=points_fg,   # after ground filter
        ray_hits_w=hits0,
        finite_mask=finite,
        sensor_pos_w=pos0,
        sensor_quat_w=quat0,

        # meta (optional, kept for debugging/analysis)
        obstacle_meta=np.array(obstacle_meta, dtype=object),

        # local BEV grids (centered at robot/sensor)
        bev_xs=bev["xs"],
        bev_ys=bev["ys"],
        bev_res=np.array([args_cli.bev_res], dtype=np.float32),
        bev_half_extent=np.array([args_cli.bev_half_extent], dtype=np.float32),
        robot_radius_xy=np.array([bev["robot_radius_xy"]], dtype=np.float32),

        # pointcloud-derived maps
        occ_pts=bev["occ_pts"],            # observed obstacle occupancy from points
        dist_m=bev["dist_m"],              # distance to nearest observed obstacle cell
        clearance=bev["clearance"],        # C-space clearance for unit cube
        clearance_sat=bev["clearance_sat"],
        occ=bev["occ"],                    # unit-cube collision map
        risk=bev["risk"],

        meta=np.array(
            [
                f"seed={args_cli.seed}",
                f"num_obstacles={args_cli.num_obstacles}",
                f"field_square_half_extent(radius)={args_cli.radius}",
                f"min_size={args_cli.min_size}",
                f"max_size={args_cli.max_size}",
                f"min_gap={args_cli.min_gap}",
                f"max_distance={args_cli.max_distance}",
                f"hres_deg={args_cli.hres_deg}",
                f"channels={args_cli.channels}",
                f"vmin_deg={args_cli.vmin_deg}",
                f"vmax_deg={args_cli.vmax_deg}",
                f"sensor_height={args_cli.sensor_height}",
                f"bev_half_extent={args_cli.bev_half_extent}",
                f"bev_res={args_cli.bev_res}",
                f"robot_half={args_cli.robot_half}",
                f"safe_sat={args_cli.safe_sat}",
                f"ground_pctl={args_cli.ground_pctl}",
                f"ground_margin={args_cli.ground_margin}",
                f"z_min={args_cli.z_min}",
                f"z_max={args_cli.z_max}",
                f"shapes_available={_available_shapes()}",
                "labels=pointcloud_only(after_ground_filter): occ/risk/clearance derived from points",
                "NOTE: unobserved area treated as free (no UNKNOWN mask yet)",
            ],
            dtype=object,
        ),
    )

    print(f"[OK] Saved: {out_path}")
    print(f"[OK] Raw points: {points.shape[0]} | After ground filter: {points_fg.shape[0]}")
    print(f"[OK] BEV grid: HxW = {bev['occ'].shape}, res={args_cli.bev_res}, half_extent={args_cli.bev_half_extent}")


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([22.0, 0.0, 12.0], [0.0, 0.0, 0.5])

    obstacle_paths, obstacle_meta, carrier = design_scene()
    ray = define_sensor(obstacle_paths)

    sim.reset()
    ray.reset()

    # set carrier pose (torch)
    carrier_state = carrier.data.default_root_state.clone()
    carrier_state[:, :3] = torch.tensor(
        [[0.0, 0.0, float(args_cli.sensor_height)]],
        dtype=carrier_state.dtype,
        device=carrier_state.device,
    )
    carrier.write_root_pose_to_sim(carrier_state[:, :7])
    carrier.write_root_velocity_to_sim(carrier_state[:, 7:])
    carrier.reset()

    # Warm-up
    for _ in range(10):
        sim.step()
        carrier.update(sim.get_physics_dt())
        ray.update(dt=sim.get_physics_dt(), force_recompute=True)

    # One scan
    sim.step()
    carrier.update(sim.get_physics_dt())
    ray.update(dt=sim.get_physics_dt(), force_recompute=True)

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / args_cli.save_dir
    out_path = out_dir / f"{args_cli.tag}_seed{args_cli.seed}_obs{args_cli.num_obstacles}.npz"
    save_npz(ray, obstacle_meta, out_path)

    if not args_cli.headless:
        print("[INFO] Close the window to exit.")
        while simulation_app.is_running():
            sim.step()
            carrier.update(sim.get_physics_dt())
            ray.update(dt=sim.get_physics_dt())


if __name__ == "__main__":
    main()
    simulation_app.close()