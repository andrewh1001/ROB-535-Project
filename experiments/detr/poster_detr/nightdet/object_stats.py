"""Object-level realism check: how do labeled objects look in real BDD night vs simulated (and darkened) night?

Global image statistics (realism.py) already match; this compares what the detector actually has to see: per box,
  luma      mean sRGB luma inside the box
  contrast  |box luma - surround ring luma|   (ring = box grown by 50% of its size, box itself excluded)
  texture   std of luma inside the box (edges / detail left to detect)
  lit       fraction of box pixels brighter than 0.9 (lights, glare on the object)
  black     fraction of box pixels darker than 0.03 (detail crushed to black)
Reported per class as medians, plus the 1-D Wasserstein distance of the per-box contrast distribution (lower = closer).
Boxes smaller than --min-px on either side are skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import p
from .data import decode_depth, depth_path, images_by, read_yolo_labels
from .night_sim import simulate_night
from .photometric import darken

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
FEATS = ["luma", "contrast", "texture", "lit", "black"]


def _luma(im: np.ndarray) -> np.ndarray:
    f = im.astype(np.float32) / 255
    return f[..., 0] * 0.0722 + f[..., 1] * 0.7152 + f[..., 2] * 0.2126


def box_features(im: np.ndarray, cls: np.ndarray, boxes: np.ndarray, min_px: int = 8) -> list[tuple[int, dict]]:
    y = _luma(im)
    H, W = y.shape
    out = []
    for c, (x1, y1, x2, y2) in zip(cls, boxes):
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < min_px or bh < min_px:
            continue
        inner = y[y1:y2, x1:x2]
        gx, gy = int(0.5 * bw), int(0.5 * bh)
        X1, Y1, X2, Y2 = max(0, x1 - gx), max(0, y1 - gy), min(W, x2 + gx), min(H, y2 + gy)
        outer = y[Y1:Y2, X1:X2]
        n_ring = outer.size - inner.size
        ring_mean = (outer.sum() - inner.sum()) / n_ring if n_ring > 0 else inner.mean()
        m = float(inner.mean())
        out.append((int(c), {"luma": m, "contrast": abs(m - float(ring_mean)), "texture": float(inner.std()),
                             "lit": float((inner > 0.9).mean()), "black": float((inner < 0.03).mean())}))
    return out


def _w1(a, b) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    qs = np.linspace(0, 1, 101)
    return float(np.abs(np.quantile(a, qs) - np.quantile(b, qs)).mean())


def object_stats(cfg: dict, n: int = 300, width: int = 640, seed: int = 0, min_px: int = 8,
                 out_dir: Path | None = None) -> dict:
    rng = np.random.default_rng(seed)
    bdd, dd = p(cfg, "bdd_yolo"), p(cfg, "depth_cache")
    dmin, dmax = float(cfg["depth"]["d_min"]), float(cfg["depth"]["d_max"])
    days = [f for f in images_by(bdd, "train", "daytime") if depth_path(dd, f).exists()]
    nights = images_by(bdd, "train", "night")
    if not days or not nights:
        raise FileNotFoundError("need train day images with depth maps and train night images")
    sets = {"real_night": [], "sim": [], "darken": [], "day": []}

    def load(f):
        im = cv2.imread(f)
        if im is None:
            return None, None, None
        h = int(round(im.shape[0] * width / im.shape[1]))
        im = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
        cls, bx = read_yolo_labels(f, width, h)
        return im, cls, bx

    for f in (nights[i] for i in rng.choice(len(nights), min(n, len(nights)), replace=False)):
        im, cls, bx = load(f)
        if im is not None:
            sets["real_night"] += box_features(im, cls, bx, min_px)
    for f in (days[i] for i in rng.choice(len(days), min(n, len(days)), replace=False)):
        im, cls, bx = load(f)
        if im is None:
            continue
        depth = decode_depth(cv2.imread(str(depth_path(dd, f)), cv2.IMREAD_UNCHANGED), dmin, dmax)
        sets["day"] += box_features(im, cls, bx, min_px)
        sets["sim"] += box_features(simulate_night(im, depth, cfg["sim"], rng, cls, bx), cls, bx, min_px)
        sets["darken"] += box_features(darken(im, cfg["darken"], rng), cls, bx, min_px)

    res = {}
    groups = [("ALL", None)] + [(name, k) for k, name in enumerate(CLASSES)]
    for gname, k in groups:
        row = {}
        for s, items in sets.items():
            vals = [d for c, d in items if k is None or c == k]
            row[s] = {"n": len(vals), **{ft: float(np.median([d[ft] for d in vals])) if vals else float("nan")
                                         for ft in FEATS}}
            row[s]["_contrast"] = [d["contrast"] for d in vals]
        for s in ("sim", "darken", "day"):
            row[s]["contrast_w1_to_real"] = _w1(row[s]["_contrast"], row["real_night"]["_contrast"])
        for s in row:
            row[s].pop("_contrast")
        res[gname] = row

    out = out_dir or (p(cfg, "runs") / "realism")
    out.mkdir(parents=True, exist_ok=True)
    (out / "object_stats.json").write_text(json.dumps(res, indent=2))
    print(f"[objstats] {n} real night + {n} day->sim/darken images, boxes >= {min_px}px; medians per box "
          f"(luma/contrast/texture in sRGB 0..1, lit/black = pixel fractions). Saved {out / 'object_stats.json'}")
    hdr = f"{'class':14s} {'set':10s} {'n':>6s} " + " ".join(f"{f:>8s}" for f in FEATS) + f" {'cW1':>7s}"
    print(hdr)
    for gname, row in res.items():
        if row["real_night"]["n"] < 20:
            continue
        for s in ("real_night", "sim", "darken", "day"):
            r = row[s]
            w = f"{r['contrast_w1_to_real']:7.4f}" if "contrast_w1_to_real" in r else " " * 7
            print(f"{gname if s == 'real_night' else '':14s} {s:10s} {r['n']:6d} "
                  + " ".join(f"{r[f]:8.4f}" for f in FEATS) + f" {w}")
    return res
