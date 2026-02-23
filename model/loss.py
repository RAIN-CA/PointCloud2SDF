# model/loss.py
from __future__ import annotations

import torch
import torch.nn.functional as F


def _soft_dice_loss_occ(
    p_occ: torch.Tensor,          # (B,H,W) in [0,1]
    target: torch.Tensor,         # (B,H,W) long {0,1} or ignore
    ignore_index: int = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Soft Dice loss for OCC class only.
    Helps prevent collapse to all-free and encourages overlap quality.
    """
    if target.dtype != torch.long:
        target = target.long()

    valid = (target != ignore_index)
    t_occ = ((target == 1) & valid).float()

    p = p_occ[valid]
    t = t_occ[valid]

    if p.numel() == 0:
        return p_occ.new_tensor(0.0)

    inter = (p * t).sum()
    denom = p.sum() + t.sum()
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice


def bev_occ_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -1,
    weight: torch.Tensor | None = None,
    # -------------------------
    # FP suppression term
    # -------------------------
    lambda_fp: float = 0.2,   # <<< tuned down (was 2.0)
    fp_gamma: float = 2.0,
    fp_margin: float = 0.05,  # <<< add tolerance (was 0.0)
    # -------------------------
    # Dice for occ
    # -------------------------
    lambda_dice: float = 0.1, # <<< enable a bit (was 0.0)
) -> torch.Tensor:
    """
    total = CE + lambda_fp * FP_suppression + lambda_dice * Dice(occ)

    FP_suppression penalizes predicting OCC in GT-free cells:
      fp = mean( relu(p_occ - fp_margin) ** fp_gamma ) over (target==0 & valid)

    Notes:
      - Smaller lambda_fp + margin prevents early training collapse to all-free.
      - Dice term helps recover/maintain OCC predictions and improves blob-like overlap.
    """
    if target.dtype != torch.long:
        target = target.long()

    # --- CE term ---
    ce = F.cross_entropy(logits, target, ignore_index=ignore_index, weight=weight)

    # --- prob occ ---
    probs = torch.softmax(logits, dim=1)              # (B,2,H,W)
    p_occ = probs[:, 1]                               # (B,H,W)

    valid = (target != ignore_index)
    free = (target == 0) & valid

    # --- FP suppression: GT-free regions should not predict occ ---
    if free.any():
        p = p_occ[free]
        m = float(fp_margin)
        if m > 0.0:
            p = torch.relu(p - m)
        g = float(fp_gamma)
        fp_loss = (p ** g).mean()
    else:
        fp_loss = p_occ.new_tensor(0.0)

    # --- Dice for occ ---
    if float(lambda_dice) > 0.0:
        dice = _soft_dice_loss_occ(p_occ, target, ignore_index=ignore_index)
    else:
        dice = p_occ.new_tensor(0.0)

    total = ce + float(lambda_fp) * fp_loss + float(lambda_dice) * dice
    return total


# -------------------------
# Backward-compatible name
# -------------------------
def bev_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -1,
    weight: torch.Tensor | None = None,
    # allow overriding from train
    lambda_fp: float = 0.2,
    fp_gamma: float = 2.0,
    fp_margin: float = 0.05,
    lambda_dice: float = 0.1,
    # optional: return components for logging
    return_parts: bool = False,
):
    """
    Backward-compatible API.
    Now supports overriding loss hyperparams from train script.

    If return_parts=True, returns (total, dict(parts)).
    """
    if target.dtype != torch.long:
        target = target.long()

    # --- CE term ---
    ce = F.cross_entropy(logits, target, ignore_index=ignore_index, weight=weight)

    probs = torch.softmax(logits, dim=1)
    p_occ = probs[:, 1]

    valid = (target != ignore_index)
    free = (target == 0) & valid

    if free.any():
        p = p_occ[free]
        m = float(fp_margin)
        if m > 0.0:
            p = torch.relu(p - m)
        g = float(fp_gamma)
        fp_loss = (p ** g).mean()
    else:
        fp_loss = p_occ.new_tensor(0.0)

    dice = _soft_dice_loss_occ(p_occ, target, ignore_index=ignore_index) if float(lambda_dice) > 0.0 else p_occ.new_tensor(0.0)

    total = ce + float(lambda_fp) * fp_loss + float(lambda_dice) * dice

    if not return_parts:
        return total

    parts = {
        "ce": ce.detach(),
        "fp": fp_loss.detach(),
        "dice": dice.detach(),
        "p_occ_free_mean": (p_occ[free].mean().detach() if free.any() else p_occ.new_tensor(0.0)),
        "p_occ_mean": p_occ[valid].mean().detach(),
    }
    return total, parts