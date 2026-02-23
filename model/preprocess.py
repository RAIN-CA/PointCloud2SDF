# model/preprocess.py
from __future__ import annotations

from typing import Tuple
import numpy as np


def _voxel_downsample_centroid(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    voxel_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Voxel downsample by centroid (mean) within each voxel cell.
    Assumes x,y,z are 1D float32 arrays of same length.
    """
    vs = np.float32(max(1e-6, float(voxel_size)))

    ix = np.floor(x / vs).astype(np.int64)
    iy = np.floor(y / vs).astype(np.int64)
    iz = np.floor(z / vs).astype(np.int64)

    # Hash keys: mix 3 ints -> one int64 key
    # (use large primes; collision chance extremely low for our ranges)
    key = ix * np.int64(73856093) ^ iy * np.int64(19349663) ^ iz * np.int64(83492791)

    order = np.argsort(key, kind="mergesort")
    key_s = key[order]
    x_s = x[order]; y_s = y[order]; z_s = z[order]

    uniq, start_idx, counts = np.unique(key_s, return_index=True, return_counts=True)

    # centroid per voxel
    cx = np.add.reduceat(x_s, start_idx) / counts.astype(np.float32)
    cy = np.add.reduceat(y_s, start_idx) / counts.astype(np.float32)
    cz = np.add.reduceat(z_s, start_idx) / counts.astype(np.float32)

    return cx.astype(np.float32), cy.astype(np.float32), cz.astype(np.float32)


def points_to_pillar_inputs(
    points_w: np.ndarray,                       # (N,3)
    center_xy: Tuple[float, float],             # BEV center in world XY
    bev_half_extent: float,
    bev_res: float,
    z_min: float,
    z_max: float,
    grid_hw: Tuple[int, int],                   # (H,W)
    max_points_per_pillar: int = 64,
    # -----------------------------
    # cell-aware / voxel params
    # -----------------------------
    add_voxel: bool = True,
    voxel_k: int = 4,
    inside_thr: float = 0.5,
    # -----------------------------
    # context voxel + unit-cube tag
    # -----------------------------
    context_xy_cells: int = 3,
    cube_size_xy: float = 1.0,
    cube_size_z: float = 1.0,
    # -----------------------------
    # NEW: voxel downsample (denoise / blur)
    # -----------------------------
    voxelize: bool = True,
    voxel_size: float = 0.1,   # meters, e.g. 0.1*0.1*0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    See your previous docstring; changes:
      - after crop, optionally voxel-downsample with voxel_size (centroid) to denoise.
      - downstream feature dim stays the same (10/13).
    """
    assert points_w.ndim == 2 and points_w.shape[1] >= 3, f"points_w shape {points_w.shape}"
    H, W = int(grid_hw[0]), int(grid_hw[1])

    cx, cy = float(center_xy[0]), float(center_xy[1])
    half = float(bev_half_extent)
    res = float(bev_res)

    zmin = float(z_min)
    zmax = float(z_max)
    zrange = max(1e-6, (zmax - zmin))
    zc = 0.5 * (zmin + zmax)

    # local coordinates
    x = points_w[:, 0].astype(np.float32) - np.float32(cx)
    y = points_w[:, 1].astype(np.float32) - np.float32(cy)
    z = points_w[:, 2].astype(np.float32)

    # crop
    m = (
        (x >= -half) & (x <= half) &
        (y >= -half) & (y <= half) &
        (z >= np.float32(zmin)) & (z <= np.float32(zmax))
    )
    if not np.any(m):
        F = 13 if add_voxel else 10
        return np.zeros((0, F), dtype=np.float32), np.zeros((0, 2), dtype=np.int64)

    x = x[m]; y = y[m]; z = z[m]

    # -------- NEW: voxel downsample for denoise / blur
    if bool(voxelize) and x.size > 0:
        # use local coordinates; keep z absolute in local frame
        # to avoid huge integer indices, shift by half/zmin before voxelizing
        x_ds, y_ds, z_ds = _voxel_downsample_centroid(
            x + np.float32(half),
            y + np.float32(half),
            z - np.float32(zmin),
            voxel_size=float(voxel_size),
        )
        # shift back
        x = x_ds - np.float32(half)
        y = y_ds - np.float32(half)
        z = z_ds + np.float32(zmin)

    # grid indices
    ix = np.floor((x + half) / res).astype(np.int64)
    iy = np.floor((y + half) / res).astype(np.int64)
    ix = np.clip(ix, 0, W - 1)
    iy = np.clip(iy, 0, H - 1)

    # cell center
    cx_p = (-half + (ix.astype(np.float32) + 0.5) * np.float32(res))
    cy_p = (-half + (iy.astype(np.float32) + 0.5) * np.float32(res))
    dx = x - cx_p
    dy = y - cy_p
    r = np.sqrt(x * x + y * y)

    # normalized offsets
    half_cell = np.float32(0.5 * res)
    inv_half_cell = np.float32(1.0) / np.maximum(half_cell, np.float32(1e-6))
    dxn = dx * inv_half_cell
    dyn = dy * inv_half_cell

    half_z = np.float32(0.5 * zrange)
    inv_half_z = np.float32(1.0) / np.maximum(half_z, np.float32(1e-6))
    dzn = (z - np.float32(zc)) * inv_half_z

    # unit-cube tag (meter-based)
    cube_half_xy = np.float32(0.5 * float(cube_size_xy))
    cube_half_z = np.float32(0.5 * float(cube_size_z))
    inside_cube = (
        (np.abs(dx) <= cube_half_xy) &
        (np.abs(dy) <= cube_half_xy) &
        (np.abs(z - np.float32(zc)) <= cube_half_z)
    ).astype(np.float32)

    if add_voxel:
        K = max(1, int(voxel_k))

        cxy = int(context_xy_cells)
        if cxy < 1:
            cxy = 1
        if (cxy % 2) == 0:
            cxy += 1

        ctx_size_xy = np.float32(cxy * res)
        ctx_half_xy = np.float32(0.5) * ctx_size_xy

        Kxy = max(1, int(K * cxy))
        Kz = K

        ux = np.clip((dx + ctx_half_xy) / np.maximum(ctx_size_xy, np.float32(1e-6)), 0.0, 1.0)
        uy = np.clip((dy + ctx_half_xy) / np.maximum(ctx_size_xy, np.float32(1e-6)), 0.0, 1.0)
        uz = np.clip((z - np.float32(zmin)) / np.float32(zrange), 0.0, 1.0)

        vx_i = np.minimum((ux * Kxy).astype(np.int32), Kxy - 1)
        vy_i = np.minimum((uy * Kxy).astype(np.int32), Kxy - 1)
        vz_i = np.minimum((uz * Kz).astype(np.int32), Kz - 1)

        vx = vx_i.astype(np.float32) / np.float32(max(1, Kxy - 1))
        vy = vy_i.astype(np.float32) / np.float32(max(1, Kxy - 1))
        vz = vz_i.astype(np.float32) / np.float32(max(1, Kz - 1))

        feats = np.stack(
            [x, y, z, dx, dy, r, dxn, dyn, dzn, inside_cube, vx, vy, vz],
            axis=1
        ).astype(np.float32)
    else:
        feats = np.stack([x, y, z, dx, dy, r, dxn, dyn, dzn, inside_cube], axis=1).astype(np.float32)

    ij = np.stack([iy, ix], axis=1).astype(np.int64)

    # cap points per pillar
    if max_points_per_pillar is not None and max_points_per_pillar > 0:
        key = ij[:, 0] * W + ij[:, 1]
        order = np.argsort(key, kind="mergesort")
        feats = feats[order]
        ij = ij[order]
        key = key[order]

        keep_mask = np.zeros((feats.shape[0],), dtype=bool)
        cur = -1
        cnt = 0
        for i in range(feats.shape[0]):
            k = int(key[i])
            if k != cur:
                cur = k
                cnt = 0
            if cnt < max_points_per_pillar:
                keep_mask[i] = True
                cnt += 1

        feats = feats[keep_mask]
        ij = ij[keep_mask]

    return feats, ij