# model/nets.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Tuple[int, ...], out_dim: int, bn: bool = True):
        super().__init__()
        dims = [int(in_dim)] + [int(x) for x in hidden] + [int(out_dim)]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=not bn))
            if i < len(dims) - 2:
                if bn:
                    layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def scatter_max_to_bev(
    point_feat: torch.Tensor,  # (P,C)
    pillar_idx: torch.Tensor,  # (P,3) [b,iy,ix]
    grid_hw: Tuple[int, int],
    batch_size: int,
) -> torch.Tensor:
    H, W = int(grid_hw[0]), int(grid_hw[1])
    C = int(point_feat.shape[1])

    if point_feat.numel() == 0:
        return torch.zeros((batch_size, C, H, W), device=point_feat.device, dtype=point_feat.dtype)

    b = pillar_idx[:, 0].long()
    iy = pillar_idx[:, 1].long()
    ix = pillar_idx[:, 2].long()

    iy = torch.clamp(iy, 0, H - 1)
    ix = torch.clamp(ix, 0, W - 1)

    lin = b * (H * W) + iy * W + ix

    fill = torch.finfo(point_feat.dtype).min
    out = torch.full((batch_size * H * W, C), fill, device=point_feat.device, dtype=point_feat.dtype)
    out.scatter_reduce_(0, lin[:, None].expand(-1, C), point_feat, reduce="amax", include_self=True)

    out = out.view(batch_size, H, W, C).permute(0, 3, 1, 2).contiguous()
    out = torch.nan_to_num(out, neginf=0.0, posinf=0.0)
    out = torch.clamp(out, min=0.0)
    return out


class PillarEncoder(nn.Module):
    def __init__(self, in_dim: int = 13, out_dim: int = 64):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.mlp = MLP(self.in_dim, hidden=(64, 64), out_dim=self.out_dim, bn=True)

    def forward(
        self,
        pillar_features: torch.Tensor,  # (P,F)
        pillar_indices: torch.Tensor,   # (P,3) [b,iy,ix]
        grid_hw: Tuple[int, int],
        batch_size: int,
    ) -> torch.Tensor:
        H, W = int(grid_hw[0]), int(grid_hw[1])

        if pillar_features.numel() == 0:
            return torch.zeros((batch_size, self.out_dim, H, W), device=pillar_features.device, dtype=pillar_features.dtype)

        if pillar_features.shape[1] != self.in_dim:
            raise ValueError(
                f"[PillarEncoder] input feature dim mismatch: got F={pillar_features.shape[1]}, expected in_dim={self.in_dim}"
            )

        pf = self.mlp(pillar_features)
        bev = scatter_max_to_bev(pf, pillar_indices, grid_hw, batch_size)
        return bev


class SinCosPosEnc2D(nn.Module):
    """
    VLM/Transformer style 2D sin/cos absolute position encoding.
    Output: (1, pos_dim, H, W). pos_dim must be divisible by 4.
    """
    def __init__(self, pos_dim: int = 32):
        super().__init__()
        pos_dim = int(pos_dim)
        if pos_dim % 4 != 0:
            raise ValueError("pos_dim must be divisible by 4.")
        self.pos_dim = pos_dim
        self.num_bands = pos_dim // 4
        # log-spaced frequency (Transformer-ish)
        freq = torch.linspace(0, 1, self.num_bands)
        self.register_buffer("inv_freq", 1.0 / (10000 ** freq), persistent=False)

    def forward(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, steps=W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)

        inv = self.inv_freq.to(device=device, dtype=dtype)[:, None, None]  # (bands,1,1)

        x = xx[None, :, :] * inv
        y = yy[None, :, :] * inv

        pe = torch.cat([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)], dim=0)  # (pos_dim,H,W)
        return pe.unsqueeze(0)  # (1,pos_dim,H,W)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        if diffY != 0 or diffX != 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class PillarUNetBEV(nn.Module):
    """
    points -> PillarEncoder -> (concat pos enc) -> UNet -> logits
    """

    def __init__(
        self,
        num_classes: int = 2,
        pillar_feat_dim: int = 64,
        base_ch: int = 64,
        pillar_in_dim: int = 13,     # MUST match preprocess feature dim
        use_pos_enc: bool = True,
        pos_dim: int = 32,           # must be divisible by 4
    ):
        super().__init__()
        self.pillar = PillarEncoder(in_dim=int(pillar_in_dim), out_dim=int(pillar_feat_dim))

        self.use_pos_enc = bool(use_pos_enc)
        self.pos_dim = int(pos_dim)
        self.pos_enc = SinCosPosEnc2D(pos_dim=self.pos_dim) if self.use_pos_enc else None

        inc_in_ch = int(pillar_feat_dim) + (self.pos_dim if self.use_pos_enc else 0)

        self.inc = ConvBlock(inc_in_ch, int(base_ch))
        self.down1 = Down(int(base_ch), int(base_ch) * 2)
        self.down2 = Down(int(base_ch) * 2, int(base_ch) * 4)
        self.down3 = Down(int(base_ch) * 4, int(base_ch) * 8)

        self.up1 = Up(int(base_ch) * 8, int(base_ch) * 4)
        self.up2 = Up(int(base_ch) * 4, int(base_ch) * 2)
        self.up3 = Up(int(base_ch) * 2, int(base_ch))

        self.outc = nn.Conv2d(int(base_ch), int(num_classes), kernel_size=1)

    def forward(
        self,
        pillar_features: torch.Tensor,
        pillar_indices: torch.Tensor,
        grid_hw: Tuple[int, int],
        batch_size: int,
    ) -> torch.Tensor:
        H, W = int(grid_hw[0]), int(grid_hw[1])

        x0 = self.pillar(pillar_features, pillar_indices, (H, W), batch_size)  # (B,C,H,W)

        if self.use_pos_enc:
            pe = self.pos_enc(H, W, device=x0.device, dtype=x0.dtype)          # (1,pos_dim,H,W)
            pe = pe.expand(x0.shape[0], -1, -1, -1).contiguous()               # (B,pos_dim,H,W)
            x0 = torch.cat([x0, pe], dim=1)                                    # (B,C+pos_dim,H,W)

        x1 = self.inc(x0)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        logits = self.outc(x)
        return logits