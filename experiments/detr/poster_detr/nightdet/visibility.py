"""Stage 7: per-box visibility from simulated brightness and contrast, and the distillation masks M_l.

v = 1 - (1 - v_b) * (1 - v_c)
    v_b = smoothstep(b_lo, b_hi, mean luma inside the box)
    v_c = smoothstep(c_lo, c_hi, max(|mean_in - mean_ring|, std_in))
A box is invisible only when it is both dark and low contrast (a dark car against a lit wall is still visible).
Boxes with v < ignore_below are dropped from the detection targets and their anchors are excluded from the
negative (background) classification loss, so the student is not taught to call them background or to guess.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _smoothstep(lo, hi, x):
    t = ((x - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _integral(x: torch.Tensor) -> torch.Tensor:
    """(B,H,W) -> (B,H+1,W+1) summed-area table."""
    return F.pad(x.cumsum(1).cumsum(2), (1, 0, 1, 0))


def _box_sum(S, b, x1, y1, x2, y2):
    return S[b, y2, x2] - S[b, y1, x2] - S[b, y2, x1] + S[b, y1, x1]


def box_visibility(img: torch.Tensor, batch_idx: torch.Tensor, xywhn: torch.Tensor, cfg: dict) -> torch.Tensor:
    """img (B,3,H,W) RGB in [0,1] (sRGB, what the student sees); boxes normalised xywh. Returns v (N,) in [0,1]."""
    if xywhn.numel() == 0:
        return xywhn.new_zeros(0)
    B, _, H, W = img.shape
    y = (0.2126 * img[:, 0] + 0.7152 * img[:, 1] + 0.0722 * img[:, 2]).float()
    S, S2 = _integral(y), _integral(y * y)
    b = batch_idx.long()
    cx, cy, bw, bh = xywhn[:, 0] * W, xywhn[:, 1] * H, xywhn[:, 2] * W, xywhn[:, 3] * H

    def clamp_box(grow):
        x1 = (cx - bw * (0.5 + grow)).floor().clamp(0, W - 1).long()
        x2 = (cx + bw * (0.5 + grow)).ceil().clamp(1, W).long()
        y1 = (cy - bh * (0.5 + grow)).floor().clamp(0, H - 1).long()
        y2 = (cy + bh * (0.5 + grow)).ceil().clamp(1, H).long()
        x2 = torch.maximum(x2, x1 + 1)
        y2 = torch.maximum(y2, y1 + 1)
        return x1, y1, x2, y2

    x1, y1, x2, y2 = clamp_box(0.0)
    a_in = ((x2 - x1) * (y2 - y1)).float()
    s_in = _box_sum(S, b, x1, y1, x2, y2)
    m_in = s_in / a_in
    std_in = (_box_sum(S2, b, x1, y1, x2, y2) / a_in - m_in ** 2).clamp(min=0).sqrt()
    X1, Y1, X2, Y2 = clamp_box(float(cfg["ring"]))
    a_out = ((X2 - X1) * (Y2 - Y1)).float()
    s_ring = _box_sum(S, b, X1, Y1, X2, Y2) - s_in
    m_ring = s_ring / (a_out - a_in).clamp(min=1)
    contrast = torch.maximum((m_in - m_ring).abs(), std_in)
    vb = _smoothstep(float(cfg["b_lo"]), float(cfg["b_hi"]), m_in)
    vc = _smoothstep(float(cfg["c_lo"]), float(cfg["c_hi"]), contrast)
    return 1 - (1 - vb) * (1 - vc)


def box_in_sim(flag: torch.Tensor, batch_idx: torch.Tensor, xywhn: torch.Tensor) -> torch.Tensor:
    """True for boxes whose centre lies on simulated pixels (mosaics can mix simulated and real tiles)."""
    if xywhn.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=flag.device)
    B, _, H, W = flag.shape
    xi = (xywhn[:, 0] * W).long().clamp(0, W - 1)
    yi = (xywhn[:, 1] * H).long().clamp(0, H - 1)
    return flag[batch_idx.long(), 0, yi, xi] > 0.5


def level_masks(shapes, img_hw, flag, batch_idx, xywhn, weights, bg_weight: float):
    """Distillation masks M_l for each feature map shape (B,C,h,w).

    M = bg_weight on simulated background, max(box weight) inside boxes, 0 on pixels that were not simulated
    (real night images or untouched day images use L_det only).
    """
    H, W = img_hw
    out = []
    for (B, _, h, w) in shapes:
        sim = F.adaptive_avg_pool2d(flag.float(), (h, w))[:, 0]                       # (B,h,w) fraction simulated
        m = torch.full((B, h, w), float(bg_weight), device=flag.device)
        if xywhn.numel():
            ys = (torch.arange(h, device=flag.device).float() + 0.5) / h
            xs = (torch.arange(w, device=flag.device).float() + 0.5) / w
            x1 = (xywhn[:, 0] - xywhn[:, 2] / 2)[:, None, None]
            x2 = (xywhn[:, 0] + xywhn[:, 2] / 2)[:, None, None]
            y1 = (xywhn[:, 1] - xywhn[:, 3] / 2)[:, None, None]
            y2 = (xywhn[:, 1] + xywhn[:, 3] / 2)[:, None, None]
            # a cell is "in" a box if its centre is inside, or the box is smaller than a cell and covers it
            cx_in = (xs[None, None, :] >= x1 - 0.5 / w) & (xs[None, None, :] <= x2 + 0.5 / w)
            cy_in = (ys[None, :, None] >= y1 - 0.5 / h) & (ys[None, :, None] <= y2 + 0.5 / h)
            inside = (cx_in & cy_in).float() * weights[:, None, None].float()            # (N,h,w)
            any_box = (cx_in & cy_in).expand_as(inside)
            per_img = torch.zeros(B, h, w, device=flag.device)
            box_any = torch.zeros(B, h, w, dtype=torch.bool, device=flag.device)
            for b in batch_idx.long().unique().tolist():
                sel = batch_idx.long() == b
                per_img[b] = inside[sel].amax(0)
                box_any[b] = any_box[sel].any(0)
            m = torch.where(box_any, per_img, m)
        out.append(m * sim)
    return out
