# scripts/train_bev_supervised.py
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from model.dataset_npz import DatasetCfg, NpzBevDataset, collate_pillars
from model.nets import PillarUNetBEV
from model.loss import bev_ce_loss
from model.utils import occ_metrics_from_logits

_SCENE_RE = re.compile(r"scene_(\d+)")


# ----------------------------
# small logger (stdout + file)
# ----------------------------
class TeeLogger:
    def __init__(self, log_path: Path | None):
        self.log_path = log_path
        self.f = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.f = open(log_path, "a", buffering=1, encoding="utf-8")

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None

    def log(self, msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self.f is not None:
            self.f.write(line + "\n")
            self.f.flush()


# ----------------------------
# scene split utils
# ----------------------------
def _scene_id_from_path(p: Path) -> int:
    for part in p.parts[::-1]:
        m = _SCENE_RE.fullmatch(part)
        if m:
            return int(m.group(1))
    m = _SCENE_RE.search(str(p))
    if not m:
        raise ValueError(f"Cannot parse scene id from path: {p}")
    return int(m.group(1))


def _collect_npz_files(data_root: Path) -> List[Path]:
    files = sorted(data_root.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz found under: {data_root}")
    return files


def _split_by_scene(
    files: Sequence[Path],
    train_scene_max: int,
    val_scene_min: int,
    val_scene_max: int,
) -> tuple[List[Path], List[Path]]:
    train, val = [], []
    for f in files:
        sid = _scene_id_from_path(f)
        if sid <= train_scene_max:
            train.append(f)
        elif val_scene_min <= sid <= val_scene_max:
            val.append(f)
    return train, val


def _unique_scenes(files: Sequence[Path]) -> List[int]:
    return sorted({_scene_id_from_path(p) for p in files})


def _try_make_dataset_with_files(data_root: str, cfg: DatasetCfg, file_list: List[Path]) -> NpzBevDataset:
    # NpzBevDataset supports file_list already, but keep compatibility
    for kw in ("file_list", "files", "paths", "npz_files", "npz_paths"):
        try:
            return NpzBevDataset(data_root, cfg, **{kw: file_list})
        except TypeError:
            pass

    ds = NpzBevDataset(data_root, cfg)
    for attr in ("files", "file_list", "paths", "npz_files", "npz_paths"):
        if hasattr(ds, attr):
            setattr(ds, attr, list(file_list))
            return ds
    for attr in ("_files", "_file_list", "_paths", "_npz_files", "_npz_paths"):
        if hasattr(ds, attr):
            setattr(ds, attr, list(file_list))
            return ds

    raise AttributeError(
        "Cannot inject file list into NpzBevDataset. "
        "Please add a `file_list` argument to NpzBevDataset.__init__ and store it."
    )


# ----------------------------
# loss helpers
# ----------------------------
def _parse_clamp(s: str) -> Tuple[float, float]:
    parts = [p for p in re.split(r"[,\s]+", s.strip()) if p]
    if len(parts) != 2:
        raise ValueError("auto_clamp must be like '1,50' or '1 50'")
    lo, hi = float(parts[0]), float(parts[1])
    if lo <= 0 or hi <= 0 or hi < lo:
        raise ValueError("auto_clamp must be positive and hi>=lo")
    return lo, hi


def _compute_auto_pos_weight(
    target: torch.Tensor,
    ignore_index: int,
    mode: str,
    clamp: Tuple[float, float],
) -> float:
    with torch.no_grad():
        valid = (target != ignore_index)
        denom = valid.sum().clamp_min(1)
        pos = ((target == 1) & valid).sum().clamp_min(1)
        neg = (denom - pos).clamp_min(1)
        ratio = (neg.float() / pos.float()).item()
        if mode == "sqrt_neg_over_pos":
            ratio = float(ratio) ** 0.5
        lo, hi = clamp
        return float(max(lo, min(hi, ratio)))


def _gt_pos_rate(target: torch.Tensor, ignore_index: int) -> float:
    with torch.no_grad():
        valid = (target != ignore_index)
        denom = valid.sum().clamp_min(1)
        pos = ((target == 1) & valid).sum()
        return float((pos.float() / denom.float()).item())


# ----------------------------
# prediction sanity stats
# ----------------------------
def _pred_pos_rate_from_logits(logits: torch.Tensor, ignore_index: int, target: torch.Tensor | None = None) -> float:
    """
    pred_pos_rate over valid cells (if target provided, use its ignore mask).
    logits: (B,2,H,W)
    """
    with torch.no_grad():
        pred = logits.argmax(dim=1)  # (B,H,W)
        if target is not None:
            valid = (target != ignore_index)
            denom = valid.sum().clamp_min(1)
            pos = ((pred == 1) & valid).sum()
        else:
            denom = pred.numel()
            pos = (pred == 1).sum()
        return float((pos.float() / denom.float()).item())


# ----------------------------
# BEV size sanity check
# ----------------------------
def _expected_hw_from_half_res(half: float, res: float) -> int:
    """
    For a symmetric grid centered at 0, common convention is:
      H = W = round(2*half/res) + 1
    """
    return int(round((2.0 * float(half)) / float(res))) + 1


def _sanity_check_target_hw(ds: NpzBevDataset, args, logger: TeeLogger):
    """
    Catch the #1 failure mode:
      - You set --bev_half_extent to a new value (e.g. 6.0),
        but the stored GT occ grid in NPZ is still generated with old half (e.g. 12.0).
    """
    try:
        sample = ds[0]
        tgt = sample["target"]
        H, W = int(tgt.shape[0]), int(tgt.shape[1])
    except Exception as e:
        logger.log(f"[WARN] Cannot sanity-check target HW: {e}")
        return

    exp = _expected_hw_from_half_res(args.bev_half_extent, args.bev_res)
    if (H != exp) or (W != exp):
        msg = (
            f"[FATAL] Target grid size mismatch!\n"
            f"  - target(H,W)=({H},{W}) from dataset\n"
            f"  - expected(H,W)=({exp},{exp}) from args: half={args.bev_half_extent}, res={args.bev_res}\n"
            f"Fix ONE of the following:\n"
            f"  (A) Re-generate NPZ labels (occ/bev_xs/bev_ys) using half={args.bev_half_extent}, res={args.bev_res}\n"
            f"  (B) Or center-crop target occ to the new size inside dataset __getitem__ (NOT recommended long term)\n"
        )
        raise RuntimeError(msg)

    logger.log(f"[SANITY] target grid matches args: H=W={exp} (half={args.bev_half_extent}, res={args.bev_res})")


# ----------------------------
# arg parsing
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser("Train BEV supervised model from NPZ dataset (scene-level split)")

    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="./runs/bev_occ")

    # checkpoints
    p.add_argument("--ckpt_root", type=str, default="/home/dion/ssd2/e2esdf")
    p.add_argument("--run_name", type=str, default="")

    # scene split
    p.add_argument("--train_scene_max", type=int, default=89)
    p.add_argument("--val_scene_min", type=int, default=90)
    p.add_argument("--val_scene_max", type=int, default=99)

    # train
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")

    # dataset/preprocess
    p.add_argument("--bev_half_extent", type=float, default=6.0)
    p.add_argument("--bev_res", type=float, default=0.2)
    p.add_argument("--z_min", type=float, default=-3.0)
    p.add_argument("--z_max", type=float, default=3.0)
    p.add_argument("--max_points_per_pillar", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)

    # preprocess feature switches
    p.add_argument("--add_voxel", action="store_true", help="Enable voxel features (F=13). If off => F=10")
    p.add_argument("--voxel_k", type=int, default=4)
    p.add_argument("--inside_thr", type=float, default=0.5)

    # context/cube tag
    p.add_argument("--context_xy_cells", type=int, default=3)
    p.add_argument("--cube_size_xy", type=float, default=1.0)
    p.add_argument("--cube_size_z", type=float, default=1.0)

    # model
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--pillar_feat_dim", type=int, default=64)
    p.add_argument("--pillar_in_dim", type=int, default=13, help="MUST match preprocess output feature dim (10 or 13)")

    # pos enc
    p.add_argument("--use_pos_enc", action="store_true")
    p.add_argument("--pos_dim", type=int, default=32)

    # niceties
    p.add_argument("--amp", action="store_true")
    p.add_argument("--save_every", type=int, default=1)

    # logging
    p.add_argument("--log_file", type=str, default="")
    p.add_argument("--print_every", type=int, default=50)

    # loss weight options
    p.add_argument("--loss_ignore_index", type=int, default=-1)
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--neg_weight", type=float, default=1.0)
    p.add_argument("--auto_weight", action="store_true")
    p.add_argument("--auto_mode", type=str, default="neg_over_pos", choices=["neg_over_pos", "sqrt_neg_over_pos"])
    p.add_argument("--auto_clamp", type=str, default="1,50")

    # loss knobs (must match loss.py bev_ce_loss signature)
    p.add_argument("--lambda_fp", type=float, default=0.2)
    p.add_argument("--fp_gamma", type=float, default=2.0)
    p.add_argument("--fp_margin", type=float, default=0.05)
    p.add_argument("--lambda_dice", type=float, default=0.1)

    # optional: FP warmup epochs (disable FP term at beginning)
    p.add_argument("--fp_warmup_epochs", type=int, default=0, help="If >0, set lambda_fp=0 for first N epochs")

    return p.parse_args()


# ----------------------------
# main
# ----------------------------
def main():
    args = parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_root = Path(args.ckpt_root).expanduser().resolve()
    run_name = args.run_name.strip() if args.run_name.strip() else out_dir.name
    ckpt_dir = ckpt_root / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_file).expanduser().resolve() if args.log_file.strip() else (out_dir / "train.log")
    logger = TeeLogger(log_path)

    try:
        torch.manual_seed(int(args.seed))

        expected_dim = 13 if bool(args.add_voxel) else 10
        if int(args.pillar_in_dim) != expected_dim:
            logger.log(
                f"[WARN] pillar_in_dim={int(args.pillar_in_dim)} but add_voxel={bool(args.add_voxel)} "
                f"implies expected_dim={expected_dim}. (You should set --pillar_in_dim {expected_dim})"
            )

        data_root = Path(args.data_root).expanduser().resolve()
        all_files = _collect_npz_files(data_root)

        train_files, val_files = _split_by_scene(
            all_files,
            train_scene_max=int(args.train_scene_max),
            val_scene_min=int(args.val_scene_min),
            val_scene_max=int(args.val_scene_max),
        )
        if not train_files:
            raise RuntimeError(f"Empty train split. Check --train_scene_max={args.train_scene_max}.")
        if not val_files:
            raise RuntimeError(f"Empty val split. Check --val_scene_min/max={args.val_scene_min}/{args.val_scene_max}.")

        train_scenes = _unique_scenes(train_files)
        val_scenes = _unique_scenes(val_files)
        overlap = sorted(set(train_scenes).intersection(val_scenes))

        logger.log(
            f"[SPLIT] train_files={len(train_files)} scenes={train_scenes[:3]}...{train_scenes[-3:]} "
            f"| val_files={len(val_files)} scenes={val_scenes[:3]}...{val_scenes[-3:]}"
        )
        logger.log(f"[SPLIT] overlap_scenes={overlap} (should be [])")

        # dataset cfg
        train_cfg = DatasetCfg(
            bev_half_extent=float(args.bev_half_extent),
            bev_res=float(args.bev_res),
            z_min=float(args.z_min),
            z_max=float(args.z_max),
            max_points_per_pillar=int(args.max_points_per_pillar),
            target_key="occ",
            split="train",
            val_ratio=0.0,
            seed=int(args.seed),
            add_voxel=bool(args.add_voxel),
            voxel_k=int(args.voxel_k),
            inside_thr=float(args.inside_thr),
            context_xy_cells=int(args.context_xy_cells),
            cube_size_xy=float(args.cube_size_xy),
            cube_size_z=float(args.cube_size_z),
        )
        val_cfg = DatasetCfg(
            bev_half_extent=float(args.bev_half_extent),
            bev_res=float(args.bev_res),
            z_min=float(args.z_min),
            z_max=float(args.z_max),
            max_points_per_pillar=int(args.max_points_per_pillar),
            target_key="occ",
            split="val",
            val_ratio=0.0,
            seed=int(args.seed),
            add_voxel=bool(args.add_voxel),
            voxel_k=int(args.voxel_k),
            inside_thr=float(args.inside_thr),
            context_xy_cells=int(args.context_xy_cells),
            cube_size_xy=float(args.cube_size_xy),
            cube_size_z=float(args.cube_size_z),
        )

        ds_train = _try_make_dataset_with_files(str(data_root), train_cfg, train_files)
        ds_val = _try_make_dataset_with_files(str(data_root), val_cfg, val_files)

        # CRITICAL: catch half/res mismatch vs stored GT occ size
        _sanity_check_target_hw(ds_train, args, logger)

        dl_train = DataLoader(
            ds_train,
            batch_size=int(args.batch_size),
            shuffle=True,
            num_workers=int(args.num_workers),
            pin_memory=True,
            collate_fn=collate_pillars,
            drop_last=True,
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=max(1, int(args.num_workers) // 2),
            pin_memory=True,
            collate_fn=collate_pillars,
            drop_last=False,
        )

        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        model = PillarUNetBEV(
            num_classes=2,
            pillar_feat_dim=int(args.pillar_feat_dim),
            base_ch=int(args.base_ch),
            pillar_in_dim=int(args.pillar_in_dim),
            use_pos_enc=bool(args.use_pos_enc),
            pos_dim=int(args.pos_dim),
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)

        use_amp = bool(args.amp) and (device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        auto_clamp = _parse_clamp(args.auto_clamp)

        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

        logger.log(f"[INFO] out_dir={out_dir}")
        logger.log(f"[INFO] ckpt_dir={ckpt_dir}")
        logger.log(f"[INFO] train={len(ds_train)} val={len(ds_val)} | device={device.type} | amp={use_amp}")
        logger.log(
            f"[INFO] half={args.bev_half_extent} res={args.bev_res} z=[{args.z_min},{args.z_max}] "
            f"| add_voxel={bool(args.add_voxel)} voxel_k={int(args.voxel_k)} inside_thr={float(args.inside_thr)} "
            f"| ctx_xy_cells={int(args.context_xy_cells)} cube_xy={float(args.cube_size_xy)} cube_z={float(args.cube_size_z)} "
            f"| pos_enc={bool(args.use_pos_enc)} pos_dim={int(args.pos_dim)} "
            f"| pillar_in_dim={int(args.pillar_in_dim)} pillar_feat_dim={int(args.pillar_feat_dim)} base_ch={int(args.base_ch)}"
        )
        logger.log(
            f"[LOSS] ignore={args.loss_ignore_index} auto_weight={bool(args.auto_weight)} "
            f"| fixed_w0={args.neg_weight:.3f} fixed_w1={args.pos_weight:.3f} "
            f"| auto_mode={args.auto_mode} auto_clamp={auto_clamp} "
            f"| lambda_fp={float(args.lambda_fp):.3f} fp_gamma={float(args.fp_gamma):.2f} fp_margin={float(args.fp_margin):.3f} "
            f"| lambda_dice={float(args.lambda_dice):.3f} fp_warmup_epochs={int(args.fp_warmup_epochs)}"
        )

        best = {"epoch": 0, "val_loss": float("inf"), "acc": 0.0, "iou_occ": 0.0, "path": ""}

        for epoch in range(1, int(args.epochs) + 1):
            t0 = time.time()

            # FP warmup: disable FP term in early epochs if requested
            if int(args.fp_warmup_epochs) > 0 and epoch <= int(args.fp_warmup_epochs):
                lambda_fp_epoch = 0.0
            else:
                lambda_fp_epoch = float(args.lambda_fp)

            # -------- train
            model.train()
            loss_sum = 0.0
            n_it = len(dl_train)

            for it, batch in enumerate(dl_train, start=1):
                pillar_features = batch["pillar_features"].to(device, non_blocking=True)
                pillar_indices = batch["pillar_indices"].to(device, non_blocking=True)
                grid_hw = batch["grid_hw"].tolist()
                target = batch["target"].to(device, non_blocking=True)
                B = target.shape[0]

                if args.auto_weight:
                    pw = _compute_auto_pos_weight(
                        target=target,
                        ignore_index=int(args.loss_ignore_index),
                        mode=str(args.auto_mode),
                        clamp=auto_clamp,
                    )
                    class_w = torch.tensor([float(args.neg_weight), float(pw)], device=device, dtype=torch.float32)
                else:
                    class_w = torch.tensor([float(args.neg_weight), float(args.pos_weight)], device=device, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(pillar_features, pillar_indices, (grid_hw[0], grid_hw[1]), batch_size=B)
                    if logits.shape[-2:] != target.shape[-2:]:
                        logits = torch.nn.functional.interpolate(
                            logits, size=target.shape[-2:], mode="bilinear", align_corners=False
                        )

                    # Expect loss.py: bev_ce_loss(..., return_parts=True) -> (loss, parts)
                    loss_out = bev_ce_loss(
                        logits,
                        target,
                        ignore_index=int(args.loss_ignore_index),
                        weight=class_w,
                        lambda_fp=lambda_fp_epoch,
                        fp_gamma=float(args.fp_gamma),
                        fp_margin=float(args.fp_margin),
                        lambda_dice=float(args.lambda_dice),
                        return_parts=True,
                    )
                    if isinstance(loss_out, tuple):
                        loss, parts = loss_out
                    else:
                        loss, parts = loss_out, None

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                loss_sum += float(loss.item())

                if int(args.print_every) > 0 and (it % int(args.print_every) == 0):
                    pr_gt = _gt_pos_rate(target, int(args.loss_ignore_index))
                    pr_pred = _pred_pos_rate_from_logits(logits, int(args.loss_ignore_index), target=target)

                    if parts is not None:
                        logger.log(
                            f"[TRAIN] e={epoch:03d} it={it:05d}/{n_it:05d} "
                            f"loss={float(loss.item()):.4f} "
                            f"ce={float(parts.get('ce', 0.0)):.4f} fp={float(parts.get('fp', 0.0)):.4f} dice={float(parts.get('dice', 0.0)):.4f} "
                            f"p_occ_mean={float(parts.get('p_occ_mean', 0.0)):.3f} p_occ_free_mean={float(parts.get('p_occ_free_mean', 0.0)):.3f} "
                            f"gt_pos_rate={pr_gt:.4f} pred_pos_rate={pr_pred:.4f} "
                            f"w=[{float(class_w[0]):.2f},{float(class_w[1]):.2f}] "
                            f"lambda_fp={lambda_fp_epoch:.3f}"
                        )
                    else:
                        logger.log(
                            f"[TRAIN] e={epoch:03d} it={it:05d}/{n_it:05d} "
                            f"loss={float(loss.item()):.4f} gt_pos_rate={pr_gt:.4f} pred_pos_rate={pr_pred:.4f} "
                            f"w=[{float(class_w[0]):.2f},{float(class_w[1]):.2f}] "
                            f"lambda_fp={lambda_fp_epoch:.3f}"
                        )

            train_loss = loss_sum / max(1, len(dl_train))

            # -------- val
            model.eval()
            vloss_sum = 0.0
            m_acc = 0.0
            m_iou = 0.0
            n_batches = 0

            class_w_val = torch.tensor([float(args.neg_weight), float(args.pos_weight)], device=device, dtype=torch.float32)

            with torch.no_grad():
                for batch in dl_val:
                    pillar_features = batch["pillar_features"].to(device, non_blocking=True)
                    pillar_indices = batch["pillar_indices"].to(device, non_blocking=True)
                    grid_hw = batch["grid_hw"].tolist()
                    target = batch["target"].to(device, non_blocking=True)
                    B = target.shape[0]

                    logits = model(pillar_features, pillar_indices, (grid_hw[0], grid_hw[1]), batch_size=B)
                    if logits.shape[-2:] != target.shape[-2:]:
                        logits = torch.nn.functional.interpolate(
                            logits, size=target.shape[-2:], mode="bilinear", align_corners=False
                        )

                    loss = bev_ce_loss(
                        logits,
                        target,
                        ignore_index=int(args.loss_ignore_index),
                        weight=class_w_val,
                        lambda_fp=float(args.lambda_fp),  # val uses full lambda_fp
                        fp_gamma=float(args.fp_gamma),
                        fp_margin=float(args.fp_margin),
                        lambda_dice=float(args.lambda_dice),
                        return_parts=False,
                    )
                    vloss_sum += float(loss.item())

                    mets = occ_metrics_from_logits(logits, target, ignore_index=int(args.loss_ignore_index))
                    m_acc += float(mets["acc"])
                    m_iou += float(mets["iou_occ"])
                    n_batches += 1

            val_loss = vloss_sum / max(1, n_batches)
            val_acc = m_acc / max(1, n_batches)
            val_iou = m_iou / max(1, n_batches)

            dt = time.time() - t0

            # -------- save epoch ckpt
            if (epoch % int(args.save_every)) == 0:
                ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
                ckpt = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "args": vars(args),
                    "train_scenes": train_scenes,
                    "val_scenes": val_scenes,
                    "metrics": {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_iou_occ": val_iou,
                    },
                }
                torch.save(ckpt, ckpt_path)

            # -------- best checkpoint update
            improved = (val_loss < best["val_loss"] - 1e-6) or (
                abs(val_loss - best["val_loss"]) <= 1e-6 and val_iou > best["iou_occ"]
            )
            if improved:
                best_ckpt_path = ckpt_dir / "best.pt"
                ckpt = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "args": vars(args),
                    "train_scenes": train_scenes,
                    "val_scenes": val_scenes,
                    "metrics": {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_iou_occ": val_iou,
                    },
                }
                torch.save(ckpt, best_ckpt_path)
                best.update(
                    {"epoch": epoch, "val_loss": val_loss, "acc": val_acc, "iou_occ": val_iou, "path": str(best_ckpt_path)}
                )

            logger.log(
                f"[E{epoch:03d}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
                f"acc={val_acc:.4f} iou_occ={val_iou:.4f} "
                f"| best(e={best['epoch']:03d} val_loss={best['val_loss']:.4f} iou={best['iou_occ']:.4f}) "
                f"| time={dt:.1f}s"
            )

        logger.log(
            f"[DONE] best_epoch={best['epoch']} best_val_loss={best['val_loss']:.6f} best_iou={best['iou_occ']:.6f}"
        )
        logger.log(f"[DONE] best_ckpt={best['path']}")

    finally:
        logger.close()


if __name__ == "__main__":
    main()