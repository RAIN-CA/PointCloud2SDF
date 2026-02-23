# model/dataset_npz.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from model.preprocess import points_to_pillar_inputs


@dataclass
class DatasetCfg:
    bev_half_extent: float = 6.0          # <<< 默认减半（原来 12.0）
    bev_res: float = 0.2
    z_min: float = -3.0
    z_max: float = 3.0
    max_points_per_pillar: int = 64
    target_key: str = "occ"
    split: str = "train"
    val_ratio: float = 0.0
    seed: int = 0

    add_voxel: bool = True
    voxel_k: int = 4
    inside_thr: float = 0.5

    context_xy_cells: int = 3
    cube_size_xy: float = 1.0
    cube_size_z: float = 1.0

    # NEW: voxel downsample (denoise)
    voxelize: bool = True
    voxel_size: float = 0.1

    @property
    def pillar_in_dim(self) -> int:
        return 13 if self.add_voxel else 10

    # ground filtering options
    filter_ground: bool = True
    ground_use_sensor_z: bool = True
    ground_pctl: float = 2.0
    ground_margin: float = 0.05
    ground_min_keep: int = 2000


class NpzBevDataset(Dataset):
    def __init__(self, data_root: str, cfg: DatasetCfg, file_list: Optional[Sequence[Path]] = None):
        self.data_root = Path(data_root).expanduser().resolve()
        self.cfg = cfg
        if file_list is not None:
            self.files = [Path(p) for p in file_list]
        else:
            self.files = sorted(self.data_root.rglob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz found under: {self.data_root}")

    def __len__(self) -> int:
        return len(self.files)

    def _get_npz(self, idx: int) -> Dict[str, Any]:
        path = self.files[idx]
        data = np.load(path, allow_pickle=True)
        out = {k: data[k] for k in data.files}
        out["_path"] = str(path)
        return out

    @staticmethod
    def _pick_points(d: Dict[str, Any]) -> np.ndarray:
        for k in ("points_w", "points", "xyz", "lidar_points"):
            if k in d:
                arr = np.asarray(d[k])
                if arr.ndim == 2 and arr.shape[1] >= 3:
                    return arr[:, :3]
        raise KeyError("Cannot find points array in npz. Expected one of: points_w/points/xyz/lidar_points")

    @staticmethod
    def _pick_center_xy(d: Dict[str, Any]) -> Tuple[float, float]:
        for k in ("center_xy", "center", "bev_center_xy"):
            if k in d:
                v = np.asarray(d[k]).reshape(-1)
                if v.size >= 2:
                    return float(v[0]), float(v[1])
        return (0.0, 0.0)

    @staticmethod
    def _pick_sensor_z(d: Dict[str, Any]) -> float:
        if "sensor_pos_w" in d:
            sp = np.asarray(d["sensor_pos_w"]).reshape(-1)
            if sp.size >= 3:
                return float(sp[2])
        return 0.0

    def _pick_target(self, d: Dict[str, Any]) -> np.ndarray:
        if self.cfg.target_key not in d:
            raise KeyError(f"Cannot find target_key='{self.cfg.target_key}' in npz keys={list(d.keys())}")
        t = np.asarray(d[self.cfg.target_key])
        if t.ndim == 3:
            if t.shape[0] == 1:
                t = t[0]
            elif t.shape[-1] == 1:
                t = t[..., 0]
        if t.ndim != 2:
            raise ValueError(f"Target must be 2D (H,W). Got shape={t.shape}")
        if t.dtype != np.int64:
            t = t.astype(np.int64)
        return t

    def _filter_ground_points(self, pts: np.ndarray, d: Dict[str, Any]) -> np.ndarray:
        if (not self.cfg.filter_ground) or pts.size == 0:
            return pts

        z = pts[:, 2].astype(np.float32)
        if self.cfg.ground_use_sensor_z:
            sensor_z = np.float32(self._pick_sensor_z(d))
            z_rel = z - sensor_z
        else:
            z_rel = z

        g = np.float32(np.percentile(z_rel, float(self.cfg.ground_pctl)))
        thr = g + np.float32(float(self.cfg.ground_margin))

        keep = (z_rel >= thr)
        pts_f = pts[keep]
        if pts_f.shape[0] < int(self.cfg.ground_min_keep):
            return pts
        return pts_f

    def _desired_hw(self) -> Tuple[int, int]:
        # size = 2*half/res + 1
        half = float(self.cfg.bev_half_extent)
        res = float(self.cfg.bev_res)
        size = int(round((2.0 * half) / res)) + 1
        return size, size

    def _center_crop_target(self, tgt: np.ndarray) -> np.ndarray:
        H, W = tgt.shape
        Hd, Wd = self._desired_hw()
        if (H, W) == (Hd, Wd):
            return tgt
        if H < Hd or W < Wd:
            # If target is smaller than desired, keep as-is (avoid padding surprises)
            return tgt

        y0 = (H - Hd) // 2
        x0 = (W - Wd) // 2
        return tgt[y0:y0 + Hd, x0:x0 + Wd]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        d = self._get_npz(idx)

        pts = self._pick_points(d)
        pts = self._filter_ground_points(pts, d)

        center_xy = self._pick_center_xy(d)

        tgt_full = self._pick_target(d)
        tgt = self._center_crop_target(tgt_full)
        H, W = int(tgt.shape[0]), int(tgt.shape[1])

        feats, ij = points_to_pillar_inputs(
            points_w=pts,
            center_xy=center_xy,
            bev_half_extent=self.cfg.bev_half_extent,
            bev_res=self.cfg.bev_res,
            z_min=self.cfg.z_min,
            z_max=self.cfg.z_max,
            grid_hw=(H, W),
            max_points_per_pillar=self.cfg.max_points_per_pillar,
            add_voxel=self.cfg.add_voxel,
            voxel_k=self.cfg.voxel_k,
            inside_thr=self.cfg.inside_thr,
            context_xy_cells=self.cfg.context_xy_cells,
            cube_size_xy=self.cfg.cube_size_xy,
            cube_size_z=self.cfg.cube_size_z,
            voxelize=self.cfg.voxelize,
            voxel_size=self.cfg.voxel_size,
        )

        return {
            "pillar_features": feats,
            "pillar_ij": ij,
            "grid_hw": np.array([H, W], dtype=np.int64),
            "target": tgt,
            "center_xy": np.array(center_xy, dtype=np.float32),
            "path": d.get("_path", ""),
        }


def collate_pillars(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    assert len(batch) > 0
    H, W = batch[0]["grid_hw"].tolist()

    pf_list = []
    pidx_list = []
    tgt_list = []

    for b, item in enumerate(batch):
        feats = item["pillar_features"]
        ij = item["pillar_ij"]
        tgt = item["target"]

        feats_t = torch.from_numpy(feats).float()
        ij_t = torch.from_numpy(ij).long()

        if ij_t.numel() > 0:
            bcol = torch.full((ij_t.shape[0], 1), b, dtype=torch.long)
            pidx = torch.cat([bcol, ij_t], dim=1)
            pidx_list.append(pidx)
            pf_list.append(feats_t)

        tgt_list.append(torch.from_numpy(tgt).long())

    if len(pf_list) == 0:
        F = int(batch[0]["pillar_features"].shape[1]) if batch[0]["pillar_features"].ndim == 2 else 13
        pillar_features = torch.zeros((0, F), dtype=torch.float32)
        pillar_indices = torch.zeros((0, 3), dtype=torch.long)
    else:
        pillar_features = torch.cat(pf_list, dim=0)
        pillar_indices = torch.cat(pidx_list, dim=0)

    target = torch.stack(tgt_list, dim=0)
    grid_hw = torch.tensor([H, W], dtype=torch.long)

    return {
        "pillar_features": pillar_features,
        "pillar_indices": pillar_indices,
        "grid_hw": grid_hw,
        "target": target,
    }