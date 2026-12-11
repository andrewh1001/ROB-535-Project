"""Stage 4 realism check: visual dump + simple image statistics of simulated vs darkened vs real night images.

Writes to <runs>/realism/:
  pairs_XX.jpg   day | depth | darkened | simulated (2 draws) | light map, with boxes on the simulated image
  real_night.jpg a contact sheet of real BDD night training images for side-by-side viewing
  hist.png       luma histograms of real night vs simulated vs darkened
  stats.json     per-set mean / percentiles of luma, saturated fraction, dark-region noise, colour cast, and
                 the 1-D Wasserstein distance of each set's luma histogram to real night (lower is closer)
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


def _stats(imgs: list[np.ndarray]) -> dict:
    lum, sat, noise, cast = [], [], [], []
    for im in imgs:
        f = im.astype(np.float32) / 255
        y = f[..., 0] * 0.0722 + f[..., 1] * 0.7152 + f[..., 2] * 0.2126
        lum.append(y.ravel()[::7])
        sat.append(float((y > 0.98).mean()))
        dark = y < 0.15
        hp = y - cv2.GaussianBlur(y, (0, 0), 2.0)
        noise.append(float(hp[dark].std()) if dark.any() else 0.0)
        cast.append(float((f[..., 0] - f[..., 2]).mean()))     # blue - red
    allv = np.concatenate(lum)
    return {"n": len(imgs), "luma_mean": float(allv.mean()), "luma_p10": float(np.percentile(allv, 10)),
            "luma_p50": float(np.percentile(allv, 50)), "luma_p90": float(np.percentile(allv, 90)),
            "luma_p99": float(np.percentile(allv, 99)), "saturated_frac": float(np.mean(sat)),
            "dark_noise_std": float(np.mean(noise)), "blue_minus_red": float(np.mean(cast)), "_luma": allv}


def _w1(a: np.ndarray, b: np.ndarray) -> float:
    qs = np.linspace(0, 1, 201)
    return float(np.abs(np.quantile(a, qs) - np.quantile(b, qs)).mean())


def _draw(im, cls, boxes):
    out = im.copy()
    for c, (x1, y1, x2, y2) in zip(cls, boxes):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    return out


def _label(im, text):
    out = im.copy()
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def realism_dump(cfg: dict, n: int = 12, width: int = 640, seed: int = 0, out_dir: Path | None = None) -> Path:
    rng = np.random.default_rng(seed)
    out = out_dir or (p(cfg, "runs") / "realism")
    out.mkdir(parents=True, exist_ok=True)
    bdd, dd = p(cfg, "bdd_yolo"), p(cfg, "depth_cache")
    days = [f for f in images_by(bdd, "train", "daytime") if depth_path(dd, f).exists()]
    if not days:
        raise FileNotFoundError(f"no day images with a depth map in {dd}: run `python run.py depth` first")
    nights = images_by(bdd, "train", "night")
    pick = [days[i] for i in rng.choice(len(days), min(n, len(days)), replace=False)]
    real = [nights[i] for i in rng.choice(len(nights), min(max(n, 24), len(nights)), replace=False)] if nights else []
    dmin, dmax = float(cfg["depth"]["d_min"]), float(cfg["depth"]["d_max"])
    sims, darks, rows = [], [], []
    for k, f in enumerate(pick):
        im = cv2.imread(f)
        if im is None:
            continue
        h = int(round(im.shape[0] * width / im.shape[1]))
        im = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
        cls, bx = read_yolo_labels(f, width, h)
        depth = decode_depth(cv2.imread(str(depth_path(dd, f)), cv2.IMREAD_UNCHANGED), dmin, dmax)
        s1, lay = simulate_night(im, depth, cfg["sim"], rng, cls, bx, return_layers=True)
        s2 = simulate_night(im, depth, cfg["sim"], rng, cls, bx)
        dk = darken(im, cfg["darken"], rng)
        sims += [s1, s2]
        darks.append(dk)
        dvis = cv2.applyColorMap((255 * (1 - np.log(lay["depth"] / dmin) / np.log(dmax / dmin))).clip(0, 255).astype(np.uint8),
                                 cv2.COLORMAP_MAGMA)
        L = lay["L"]
        lvis = (np.clip((L / max(np.percentile(L, 99), 1e-6)), 0, 1) ** 0.5 * 255).astype(np.uint8)
        top = np.hstack([_label(im, "day"), _label(dvis, "depth (bright = near)"), _label(dk, "darkened")])
        bot = np.hstack([_label(_draw(s1, cls, bx), f"sim A (gain {lay['gain']:.1f}, {lay['n_lamps']} lamps)"),
                         _label(s2, "sim B"), _label(lvis, "light map L")])
        rows.append(np.vstack([top, bot]))
        cv2.imwrite(str(out / f"pairs_{k:02d}.jpg"), rows[-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    reals = []
    for f in real:
        im = cv2.imread(f)
        if im is not None:
            reals.append(cv2.resize(im, (width, int(round(im.shape[0] * width / im.shape[1]))), interpolation=cv2.INTER_AREA))
    if reals:
        cols = 4
        tiles = reals[: (len(reals) // cols) * cols or len(reals)]
        sheet = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
                 for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out / "real_night.jpg"), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 85])
    sets = {"simulated": _stats(sims), "darkened": _stats(darks)}
    if reals:
        sets["real_night"] = _stats(reals)
        for k in ("simulated", "darkened"):
            sets[k]["luma_w1_to_real"] = _w1(sets[k]["_luma"], sets["real_night"]["_luma"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, st in sets.items():
            ax.hist(st["_luma"], bins=64, range=(0, 1), histtype="step", density=True, label=k, linewidth=1.5)
        ax.set_yscale("log")
        ax.set_xlabel("pixel luma (sRGB)")
        ax.set_ylabel("density (log)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "hist.png", dpi=120)
        plt.close(fig)
    except Exception as e:  # matplotlib is optional
        print(f"[realism] no histogram plot: {e}")
    clean = {k: {kk: vv for kk, vv in v.items() if kk != "_luma"} for k, v in sets.items()}
    (out / "stats.json").write_text(json.dumps(clean, indent=2))
    print(f"[realism] wrote {len(rows)} pair sheets to {out}")
    for k, v in clean.items():
        print(f"   {k:<11} " + "  ".join(f"{kk}={vv:.3f}" for kk, vv in v.items() if kk != "n"))
    return out
