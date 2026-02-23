# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""
collect_multi_laser_scan_dataset.py

- Loop over multiple randomized scenes.
- In each scene: sample many positions, and at each position sample multiple yaw angles.
- Save each sample as NPZ containing:
    points_w (raw) / points_fg (ground-filtered) / ray_hits_w / sensor pose
    obstacle_meta
    BEV grids from POINTCLOUD OBSERVATION:
        occ_pts : observed occupancy (cell has at least one point)
        dist_m  : distance-to-nearest observed occupied cell (meters), via exact EDT
        occ     : unit-cube collision map (dist_m <= robot_radius_xy)
        clearance, risk

Run:
  ./isaaclab.sh -p scripts/collect_multi_laser_scan_dataset.py --headless
  ./isaaclab.sh -p scripts/collect_multi_laser_scan_dataset.py
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Collect a multi-scene LiDAR+BEV dataset using MultiMeshRayCaster.")

parser.add_argument("--seed", type=int, default=0)

# Dataset / scenes
parser.add_argument("--num_scenes", type=int, default=10, help="Number of randomized scenes to generate.")
parser.add_argument("--out_root", type=str, default="/home/dion/ssd2/e2esdf", help="Dataset root folder.")
parser.add_argument("--dataset_name", type=str, default="dataset", help="Subfolder name under out_root.")

# Field / tiles
parser.add_argument("--radius", type=float, default=25.0, help="Half extent of square field [-r,r] in XY.")
parser.add_argument("--tile_size", type=float, default=5.0, help="Tile size (m) for block-based filling.")
parser.add_argument("--free_tile_ratio", type=float, default=0.25, help="Ratio of tiles reserved for placements.")
parser.add_argument("--obstacles_per_tile", type=int, default=4, help="Obstacle count per non-free tile.")
parser.add_argument("--tile_jitter", type=float, default=0.15, help="Within-tile jitter factor (0~0.5).")

# Obstacle shapes
parser.add_argument("--min_size", type=float, default=0.6)
parser.add_argument("--max_size", type=float, default=2.2)
parser.add_argument("--min_gap", type=float, default=0.4, help="Min XY gap between obstacle bounding circles.")
parser.add_argument("--max_tries", type=int, default=800)

# Sensor placement + sampling plan
parser.add_argument("--num_positions", type=int, default=20, help="Number of distinct positions per scene.")
parser.add_argument("--num_yaws", type=int, default=5, help="Yaw samples per position.")
parser.add_argument("--sensor_height", type=float, default=1.2)
parser.add_argument("--yaw_min_deg", type=float, default=-180.0)
parser.add_argument("--yaw_max_deg", type=float, default=180.0)
parser.add_argument("--placement_margin", type=float, default=0.5, help="Extra safety margin for placement (m).")

# Ray-caster
parser.add_argument("--max_distance", type=float, default=80.0)
parser.add_argument("--hmin_deg", type=float, default=-180.0)
parser.add_argument("--hmax_deg", type=float, default=180.0)
parser.add_argument("--hres_deg", type=float, default=0.4)
parser.add_argument("--channels", type=int, default=128)
parser.add_argument("--vmin_deg", type=float, default=-30.0)
parser.add_argument("--vmax_deg", type=float, default=30.0)
parser.add_argument(
    "--ray_alignment",
    type=str,
    default="yaw",
    choices=["base", "yaw", "world"],
    help="Controls whether rays follow full base pose, yaw-only, or fixed world frame.",
)

# BEV grids
parser.add_argument("--bev_half_extent", type=float, default=12.0, help="Half size (m) of BEV square.")
parser.add_argument("--bev_res", type=float, default=0.2, help="BEV resolution (m/cell).")
parser.add_argument("--safe_sat", type=float, default=2.0, help="Saturation distance (m) for risk map.")
parser.add_argument("--robot_half", type=float, default=0.5, help="Half edge of unit cube robot (m).")

# Ground filter (match your dataset_npz defaults)
parser.add_argument("--filter_ground", action="store_true", help="Enable ground filtering on pointcloud.")
parser.add_argument("--ground_use_sensor_z", action="store_true", help="Use (z - sensor_z) for ground percentile.")
parser.add_argument("--ground_pctl", type=float, default=2.0, help="Percentile for estimating ground.")
parser.add_argument("--ground_margin", type=float, default=0.05, help="Margin above ground percentile to keep.")
parser.add_argument("--ground_min_keep", type=int, default=2000, help="If kept points < this, fallback to raw.")

# Debug
parser.add_argument("--debug_vis", action="store_true")
parser.add_argument("--tag", type=str, default="multi")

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
GROUND_PRIM = "/World/defaultGroundPlane"
SENSOR_ROOT = "/World/Sensors"
OBSTACLES_ROOT = "/World/Obstacles"
SENSOR_CARRIER_PRIM = "/World/Sensors/LaserBody"


# -----------------------------------------------------------------------------
# Prim helpers
# -----------------------------------------------------------------------------
def safe_create_prim(path: str, prim_type: str) -> None:
    try:
        prim_utils.create_prim(path, prim_type)
    except Exception:
        pass


def safe_delete_prim(path: str) -> bool:
    for fn_name in ("delete_prim", "remove_prim", "destroy_prim"):
        fn = getattr(prim_utils, fn_name, None)
        if callable(fn):
            try:
                fn(path)
                return True
            except Exception:
                return False
    try:
        from omni.isaac.core.utils.prims import delete_prim as omni_delete_prim  # type: ignore

        omni_delete_prim(path)
        return True
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _rand(a: float, b: float) -> float:
    return random.uniform(float(a), float(b))


def _xy_half_diag_box(sx: float, sy: float) -> float:
    return 0.5 * math.sqrt(sx * sx + sy * sy)


def _safe_xy_radius(shape: str, params: dict) -> float:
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


def yaw_to_quat_xyzw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def robot_radius_xy(robot_half: float) -> float:
    return float(math.sqrt(robot_half * robot_half + robot_half * robot_half))


# -----------------------------------------------------------------------------
# Ground filter (same logic as dataset_npz)
# -----------------------------------------------------------------------------
def filter_ground_points(pts_w: np.ndarray, sensor_z: float) -> tuple[np.ndarray, dict]:
    """
    Percentile-based ground removal.

    - Use z_rel = z - sensor_z (recommended) if ground_use_sensor_z.
    - g = percentile(z_rel, pctl), keep z_rel >= g + margin.
    - If kept points < ground_min_keep, fallback to raw.
    """
    info = {
        "enabled": bool(args_cli.filter_ground),
        "kept": int(pts_w.shape[0]),
        "raw": int(pts_w.shape[0]),
        "g": None,
        "thr": None,
    }
    if (not args_cli.filter_ground) or pts_w.size == 0:
        return pts_w, info

    z = pts_w[:, 2].astype(np.float32)
    if bool(args_cli.ground_use_sensor_z):
        z_rel = z - np.float32(sensor_z)
    else:
        z_rel = z

    g = np.float32(np.percentile(z_rel, float(args_cli.ground_pctl)))
    thr = g + np.float32(float(args_cli.ground_margin))

    keep = (z_rel >= thr)
    pts_f = pts_w[keep]

    info["g"] = float(g)
    info["thr"] = float(thr)
    info["kept"] = int(pts_f.shape[0])

    if pts_f.shape[0] < int(args_cli.ground_min_keep):
        # fallback
        return pts_w, info
    return pts_f, info


# -----------------------------------------------------------------------------
# Exact EDT (Felzenszwalb & Huttenlocher) in pure numpy
# -----------------------------------------------------------------------------
def _edt_1d(f: np.ndarray) -> np.ndarray:
    """
    1D squared distance transform.
    f: float array where f[i]=0 for feature points, inf otherwise.
    returns: d[i] = min_j ( (i-j)^2 + f[j] )
    """
    n = f.shape[0]
    v = np.zeros(n, dtype=np.int32)
    z = np.zeros(n + 1, dtype=np.float32)
    d = np.zeros(n, dtype=np.float32)

    k = 0
    v[0] = 0
    z[0] = -1e20
    z[1] = 1e20

    def _sep(i: int, j: int) -> float:
        # separation location between parabolas i and j
        return ((f[j] + j * j) - (f[i] + i * i)) / (2.0 * (j - i))

    for q in range(1, n):
        s = _sep(v[k], q)
        while s <= z[k]:
            k -= 1
            s = _sep(v[k], q)
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = 1e20

    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        i = v[k]
        d[q] = (q - i) * (q - i) + f[i]

    return d


def edt_2d(binary_occ: np.ndarray) -> np.ndarray:
    """
    Exact Euclidean distance transform (squared distances) on 2D grid.
    binary_occ: uint8/bool, 1 means feature (occupied), 0 means background.
    Returns squared distance (in grid cell units^2) to nearest occupied cell.
    """
    assert binary_occ.ndim == 2
    H, W = binary_occ.shape
    inf = np.float32(1e10)

    # f = 0 at occupied cells else inf
    f = np.where(binary_occ.astype(bool), np.float32(0.0), inf).astype(np.float32)

    # transform along x for each row
    d1 = np.empty_like(f, dtype=np.float32)
    for y in range(H):
        d1[y, :] = _edt_1d(f[y, :])

    # transform along y for each col
    d2 = np.empty_like(d1, dtype=np.float32)
    for x in range(W):
        d2[:, x] = _edt_1d(d1[:, x])

    return d2  # squared distance in cells^2


# -----------------------------------------------------------------------------
# Build BEV from POINTCLOUD observation
# -----------------------------------------------------------------------------
def build_bev_from_points(
    points_w: np.ndarray,
    center_xy: tuple[float, float],
    bev_half_extent: float,
    bev_res: float,
    robot_half: float,
    safe_sat: float,
) -> dict:
    """
    Use points (already ground-filtered) to build BEV maps:
      - occ_pts: cell has >=1 point
      - dist_m: distance to nearest occ_pts cell (meters), exact EDT
      - occ: collision map for unit cube, using robot radius in XY (circumradius)
      - clearance: dist_m - robot_radius
      - risk: clip((safe_sat - dist_m)/safe_sat, 0..1)
    """
    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    half = float(bev_half_extent)
    res = float(bev_res)

    xs = np.arange(cx0 - half, cx0 + half + 1e-9, res, dtype=np.float32)  # (W,)
    ys = np.arange(cy0 - half, cy0 + half + 1e-9, res, dtype=np.float32)  # (H,)
    W = xs.shape[0]
    H = ys.shape[0]

    occ_pts = np.zeros((H, W), dtype=np.uint8)

    if points_w.size > 0:
        # keep points within BEV bounds (world coords)
        m = (
            (points_w[:, 0] >= (cx0 - half)) & (points_w[:, 0] <= (cx0 + half)) &
            (points_w[:, 1] >= (cy0 - half)) & (points_w[:, 1] <= (cy0 + half))
        )
        pts = points_w[m]
        if pts.size > 0:
            x0 = cx0 - half
            y0 = cy0 - half
            ix = np.floor((pts[:, 0] - x0) / res).astype(np.int64)
            iy = np.floor((pts[:, 1] - y0) / res).astype(np.int64)
            ix = np.clip(ix, 0, W - 1)
            iy = np.clip(iy, 0, H - 1)
            occ_pts[iy, ix] = 1

    # if no observed occupancy at all, make dist large
    if occ_pts.sum() == 0:
        dist_m = np.full((H, W), fill_value=np.float32(1e6), dtype=np.float32)
    else:
        dist2_cells = edt_2d(occ_pts.astype(bool))
        dist_m = (np.sqrt(dist2_cells) * np.float32(res)).astype(np.float32)

    r_robot = np.float32(robot_radius_xy(float(robot_half)))
    occ = (dist_m <= r_robot).astype(np.uint8)

    clearance = (dist_m - r_robot).astype(np.float32)

    d_safe = np.float32(float(safe_sat))
    risk = np.clip((d_safe - dist_m) / d_safe, 0.0, 1.0).astype(np.float32)

    # optional saturated clearance (debug)
    clearance_sat = np.minimum(clearance, d_safe).astype(np.float32)

    return {
        "xs": xs,
        "ys": ys,
        "robot_radius_xy": r_robot,
        "occ_pts": occ_pts,
        "dist_m": dist_m,
        "occ": occ,
        "clearance": clearance,
        "clearance_sat": clearance_sat,
        "risk": risk,
    }


# -----------------------------------------------------------------------------
# Tile logic
# -----------------------------------------------------------------------------
def make_tiles(radius: float, tile_size: float) -> list[tuple[float, float]]:
    r = float(radius)
    ts = float(tile_size)
    n = int(math.floor((2.0 * r) / ts))
    n = max(1, n)
    x0 = -r + 0.5 * ts
    y0 = -r + 0.5 * ts

    tiles = []
    for ix in range(n):
        for iy in range(n):
            tiles.append((x0 + ix * ts, y0 + iy * ts))
    return tiles


def split_free_tiles(
    tiles: list[tuple[float, float]], free_ratio: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    tiles = tiles.copy()
    random.shuffle(tiles)
    k = int(round(len(tiles) * float(free_ratio)))
    k = max(1, min(k, len(tiles) - 1))
    return tiles[:k], tiles[k:]


def try_place_obstacle_xy(
    placed_xy: list[tuple[float, float, float]],
    x: float,
    y: float,
    bound_r: float,
    min_gap: float,
) -> bool:
    for (px, py, pr) in placed_xy:
        if math.sqrt((x - px) ** 2 + (y - py) ** 2) < (bound_r + pr + float(min_gap)):
            return False
    return True


# -----------------------------------------------------------------------------
# World + scene
# -----------------------------------------------------------------------------
def create_base_world_once():
    safe_create_prim(SENSOR_ROOT, "Xform")
    safe_create_prim(OBSTACLES_ROOT, "Xform")

    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func(GROUND_PRIM, cfg_ground)

    cfg_light = sim_utils.DistantLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/lightDistant", cfg_light, translation=(1.0, 0.0, 10.0))


def create_sensor_carrier() -> RigidObject:
    carrier_cfg = RigidObjectCfg(
        prim_path=SENSOR_CARRIER_PRIM,
        spawn=sim_utils.SphereCfg(
            radius=0.05,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    )
    return RigidObject(carrier_cfg)


def clear_previous_scene(scene_id: int) -> None:
    prev_id = scene_id - 1
    if prev_id < 0:
        return
    prev_root = f"{OBSTACLES_ROOT}/Scene_{prev_id:04d}"
    ok = safe_delete_prim(prev_root)
    if ok:
        print(f"[CLEAN] deleted {prev_root}")


def design_scene_tiles(scene_id: int) -> tuple[str, list[str], list[dict], list[tuple[float, float]]]:
    clear_previous_scene(scene_id)

    obst_root = f"{OBSTACLES_ROOT}/Scene_{scene_id:04d}"
    safe_create_prim(obst_root, "Xform")

    tiles = make_tiles(args_cli.radius, args_cli.tile_size)
    free_tiles, occ_tiles = split_free_tiles(tiles, args_cli.free_tile_ratio)

    placed_xy: list[tuple[float, float, float]] = []
    obstacle_paths: list[str] = []
    obstacle_meta: list[dict] = []

    ts = float(args_cli.tile_size)
    jit = float(args_cli.tile_jitter)
    dx = (0.5 - jit) * ts
    dy = (0.5 - jit) * ts

    obs_idx = 0
    for (tcx, tcy) in occ_tiles:
        for _ in range(int(args_cli.obstacles_per_tile)):
            shape, params = _sample_shape_and_params(args_cli.min_size, args_cli.max_size)
            bound_r = _safe_xy_radius(shape, params)

            ok = False
            x = y = 0.0
            for _try in range(int(args_cli.max_tries)):
                x = random.uniform(tcx - dx, tcx + dx)
                y = random.uniform(tcy - dy, tcy + dy)
                if abs(x) > args_cli.radius or abs(y) > args_cli.radius:
                    continue
                if not try_place_obstacle_xy(placed_xy, x, y, bound_r, args_cli.min_gap):
                    continue
                ok = True
                break

            if not ok:
                continue

            prim_path = f"{obst_root}/Obs_{obs_idx:04d}"
            obs_idx += 1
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

    print(f"[SCENE {scene_id:04d}] tiles_total={len(tiles)} free_tiles={len(free_tiles)} occ_tiles={len(occ_tiles)}")
    print(f"[SCENE {scene_id:04d}] spawned obstacles: {len(obstacle_paths)} under {obst_root}")
    return obst_root, obstacle_paths, obstacle_meta, free_tiles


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

    need = float(args_cli.bev_half_extent) * math.sqrt(2.0)
    if float(args_cli.max_distance) < need:
        print(
            f"[WARN] max_distance={args_cli.max_distance:.1f}m < bev_half_extent*sqrt(2)={need:.1f}m. "
            "Point cloud may not cover BEV."
        )

    cfg = MultiMeshRayCasterCfg(
        prim_path=SENSOR_CARRIER_PRIM,
        mesh_prim_paths=targets,
        ray_alignment=str(args_cli.ray_alignment),
        pattern_cfg=pattern_cfg,
        update_period=0.0,
        max_distance=float(args_cli.max_distance),
        update_mesh_ids=False,
        reference_meshes=True,
        debug_vis=(args_cli.debug_vis and (not args_cli.headless)),
    )
    return MultiMeshRayCaster(cfg=cfg)


def sample_sensor_positions(
    free_tiles: list[tuple[float, float]],
    obstacle_meta: list[dict],
    n_pos: int,
) -> list[tuple[float, float]]:
    ts = float(args_cli.tile_size)
    jit = float(args_cli.tile_jitter)
    dx = (0.5 - jit) * ts
    dy = (0.5 - jit) * ts

    rr = robot_radius_xy(float(args_cli.robot_half)) + float(args_cli.placement_margin)

    circles = []
    for m in obstacle_meta:
        pose = m.get("pose", {})
        ox, oy = float(pose.get("x", 0.0)), float(pose.get("y", 0.0))
        r = float(m.get("bound_r_xy", m.get("params", {}).get("r", 0.5)))
        circles.append((ox, oy, r))

    free_tiles = free_tiles.copy()
    random.shuffle(free_tiles)

    picked: list[tuple[float, float]] = []
    for (tcx, tcy) in free_tiles:
        if len(picked) >= int(n_pos):
            break

        ok = False
        x = y = 0.0
        for _ in range(int(args_cli.max_tries)):
            x = random.uniform(tcx - dx, tcx + dx)
            y = random.uniform(tcy - dy, tcy + dy)
            if abs(x) > args_cli.radius or abs(y) > args_cli.radius:
                continue

            safe = True
            for (ox, oy, orad) in circles:
                if math.sqrt((x - ox) ** 2 + (y - oy) ** 2) <= (orad + rr):
                    safe = False
                    break
            if not safe:
                continue

            for (px, py) in picked:
                if math.sqrt((x - px) ** 2 + (y - py) ** 2) < (2.0 * rr):
                    safe = False
                    break
            if not safe:
                continue

            ok = True
            break

        if ok:
            picked.append((float(x), float(y)))

    if len(picked) < int(n_pos):
        print(
            f"[WARN] Only sampled {len(picked)} positions, requested {n_pos}. "
            "Try increasing --free_tile_ratio or reducing --obstacles_per_tile/--min_gap."
        )
    return picked


def save_npz(
    ray: MultiMeshRayCaster,
    obstacle_meta: list[dict],
    out_path: Path,
    meta_lines: list[str],
) -> None:
    d = ray.data
    hits0 = d.ray_hits_w[0].detach().cpu().numpy()  # (N,3)
    pos0 = d.pos_w[0].detach().cpu().numpy()        # (3,)
    quat0 = d.quat_w[0].detach().cpu().numpy()      # (4,)

    finite = np.isfinite(hits0).all(axis=1)
    points_raw = hits0[finite].astype(np.float32)

    # ground filter
    points_fg, gf_info = filter_ground_points(points_raw, sensor_z=float(pos0[2]))

    # build BEV from OBSERVATION (points_fg)
    bev = build_bev_from_points(
        points_w=points_fg.astype(np.float32),
        center_xy=(float(pos0[0]), float(pos0[1])),
        bev_half_extent=float(args_cli.bev_half_extent),
        bev_res=float(args_cli.bev_res),
        robot_half=float(args_cli.robot_half),
        safe_sat=float(args_cli.safe_sat),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        # pointcloud
        points=points_raw,          # keep compatibility
        points_w=points_raw,        # raw
        points_fg=points_fg,        # filtered
        ray_hits_w=hits0,
        finite_mask=finite,
        sensor_pos_w=pos0,
        sensor_quat_w=quat0,

        # meta
        obstacle_meta=np.array(obstacle_meta, dtype=object),

        # BEV meta
        bev_xs=bev["xs"],
        bev_ys=bev["ys"],
        bev_res=np.array([args_cli.bev_res], dtype=np.float32),
        bev_half_extent=np.array([args_cli.bev_half_extent], dtype=np.float32),
        robot_radius_xy=np.array([bev["robot_radius_xy"]], dtype=np.float32),

        # BEV maps from points
        occ_pts=bev["occ_pts"],            # observed occupancy (from points_fg)
        dist_m=bev["dist_m"],              # distance-to-nearest observed occ_pts cell (meters)
        occ=bev["occ"],                    # unit-cube collision map
        clearance=bev["clearance"],        # dist_m - robot_radius_xy
        clearance_sat=bev["clearance_sat"],
        risk=bev["risk"],

        # ground filter info
        ground_filter=np.array(
            [
                f"enabled={gf_info['enabled']}",
                f"raw={gf_info['raw']}",
                f"kept={gf_info['kept']}",
                f"g={gf_info['g']}",
                f"thr={gf_info['thr']}",
                f"use_sensor_z={bool(args_cli.ground_use_sensor_z)}",
                f"pctl={args_cli.ground_pctl}",
                f"margin={args_cli.ground_margin}",
                f"min_keep={args_cli.ground_min_keep}",
            ],
            dtype=object,
        ),

        meta=np.array(meta_lines, dtype=object),
    )

    print(
        f"[OK] saved: {out_path} | raw_pts={points_raw.shape[0]} fg_pts={points_fg.shape[0]} "
        f"| pos=({pos0[0]:.2f},{pos0[1]:.2f})"
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    out_root = Path(args_cli.out_root).expanduser().resolve()
    ds_dir = out_root / args_cli.dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] dataset_root = {ds_dir}")

    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([22.0, 0.0, 12.0], [0.0, 0.0, 0.5])

    # World primitives once
    create_base_world_once()
    carrier = create_sensor_carrier()

    yaw_min = math.radians(float(args_cli.yaw_min_deg))
    yaw_max = math.radians(float(args_cli.yaw_max_deg))

    global_sample_id = 0

    for scene_id in range(int(args_cli.num_scenes)):
        scene_seed = int(args_cli.seed) + scene_id * 10007
        random.seed(scene_seed)
        np.random.seed(scene_seed)

        # Clear raycaster caches across scenes (version-dependent)
        try:
            MultiMeshRayCaster.meshes.clear()
            MultiMeshRayCaster.mesh_views.clear()
        except Exception:
            pass

        scene_dir = ds_dir / f"scene_{scene_id:04d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        obst_root, obstacle_paths, obstacle_meta, free_tiles = design_scene_tiles(scene_id=scene_id)
        ray = define_sensor(obstacle_paths)

        # reset sim first, then reset carrier/ray
        sim.reset()
        carrier.reset()
        ray.reset()

        carrier_state = carrier.data.default_root_state.clone()

        # warm-up pose
        carrier_state[:, 0] = 0.0
        carrier_state[:, 1] = 0.0
        carrier_state[:, 2] = float(args_cli.sensor_height)
        carrier_state[:, 3:7] = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0]],
            device=carrier_state.device,
            dtype=carrier_state.dtype,
        )
        carrier_state[:, 7:] = 0.0
        carrier.write_root_pose_to_sim(carrier_state[:, :7])
        carrier.write_root_velocity_to_sim(carrier_state[:, 7:])
        carrier.reset()

        for _ in range(8):
            sim.step()
            carrier.update(sim.get_physics_dt())
            ray.update(dt=sim.get_physics_dt(), force_recompute=True)

        positions = sample_sensor_positions(free_tiles, obstacle_meta, int(args_cli.num_positions))
        if len(positions) == 0:
            print(f"[WARN] scene_{scene_id:04d}: no valid positions; skipping this scene.")
            continue

        scene_sample_id = 0
        for p_idx, (x, y) in enumerate(positions):
            for a_idx in range(int(args_cli.num_yaws)):
                yaw = random.uniform(yaw_min, yaw_max)
                qx, qy, qz, qw = yaw_to_quat_xyzw(yaw)

                carrier_state[:, 0] = float(x)
                carrier_state[:, 1] = float(y)
                carrier_state[:, 2] = float(args_cli.sensor_height)
                carrier_state[:, 3] = float(qx)
                carrier_state[:, 4] = float(qy)
                carrier_state[:, 5] = float(qz)
                carrier_state[:, 6] = float(qw)
                carrier_state[:, 7:] = 0.0

                carrier.write_root_pose_to_sim(carrier_state[:, :7])
                carrier.write_root_velocity_to_sim(carrier_state[:, 7:])
                carrier.reset()

                # settle
                for _ in range(6):
                    sim.step()
                    carrier.update(sim.get_physics_dt())
                    ray.update(dt=sim.get_physics_dt(), force_recompute=True)

                # one scan
                sim.step()
                carrier.update(sim.get_physics_dt())
                ray.update(dt=sim.get_physics_dt(), force_recompute=True)

                out_path = scene_dir / f"{args_cli.tag}_seed{args_cli.seed}_p{p_idx:03d}_a{a_idx:02d}.npz"
                meta_lines = [
                    f"global_seed={args_cli.seed}",
                    f"scene_id={scene_id}",
                    f"scene_seed={scene_seed}",
                    f"global_sample_id={global_sample_id}",
                    f"scene_sample_id={scene_sample_id}",
                    f"pos_xy=({x:.3f},{y:.3f})",
                    f"yaw_deg={math.degrees(yaw):.3f}",
                    f"ray_alignment={args_cli.ray_alignment}",
                    f"field_radius={args_cli.radius}",
                    f"tile_size={args_cli.tile_size}",
                    f"free_tile_ratio={args_cli.free_tile_ratio}",
                    f"obstacles_per_tile={args_cli.obstacles_per_tile}",
                    f"min_size={args_cli.min_size}",
                    f"max_size={args_cli.max_size}",
                    f"min_gap={args_cli.min_gap}",
                    f"bev_half_extent={args_cli.bev_half_extent}",
                    f"bev_res={args_cli.bev_res}",
                    f"robot_half={args_cli.robot_half}",
                    f"safe_sat={args_cli.safe_sat}",
                    f"max_distance={args_cli.max_distance}",
                    f"obstacle_root={obst_root}",
                    f"obstacle_count={len(obstacle_paths)}",
                    f"shapes_available={_available_shapes()}",
                    # ground filter flags
                    f"filter_ground={bool(args_cli.filter_ground)}",
                    f"ground_use_sensor_z={bool(args_cli.ground_use_sensor_z)}",
                    f"ground_pctl={args_cli.ground_pctl}",
                    f"ground_margin={args_cli.ground_margin}",
                    f"ground_min_keep={args_cli.ground_min_keep}",
                ]
                save_npz(ray, obstacle_meta, out_path, meta_lines)

                global_sample_id += 1
                scene_sample_id += 1

        print(f"[SCENE {scene_id:04d}] done: samples={scene_sample_id} saved to {scene_dir}")

    print(f"[DONE] total_samples={global_sample_id} saved under {ds_dir}")

    if not args_cli.headless:
        print("[INFO] Close the window to exit.")
        while simulation_app.is_running():
            sim.step()
            carrier.update(sim.get_physics_dt())


if __name__ == "__main__":
    main()
    simulation_app.close()