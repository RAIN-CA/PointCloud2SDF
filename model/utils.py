# model/utils.py
from __future__ import annotations

from typing import Dict
import torch


@torch.no_grad()
def occ_metrics_from_logits(
    logits: torch.Tensor,           # (B,2,H,W)
    target: torch.Tensor,           # (B,H,W)
    ignore_index: int = -1,
) -> Dict[str, float]:
    """
    Returns:
      acc: overall accuracy on valid pixels
      iou_occ: IoU of class=1 (occupied) on valid pixels
    """
    if target.dtype != torch.long:
        target = target.long()

    pred = logits.argmax(dim=1)  # (B,H,W)

    valid = (target != ignore_index)
    valid_cnt = valid.sum().clamp_min(1)

    correct = ((pred == target) & valid).sum()
    acc = (correct.float() / valid_cnt.float()).item()

    # IoU for occupied (class=1)
    pred_occ = (pred == 1) & valid
    tgt_occ = (target == 1) & valid

    inter = (pred_occ & tgt_occ).sum().float()
    union = (pred_occ | tgt_occ).sum().float().clamp_min(1.0)

    iou_occ = (inter / union).item()

    return {"acc": float(acc), "iou_occ": float(iou_occ)}