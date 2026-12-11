"""Shared colour helpers and stage 2: global photometric darkening (no depth)."""
from __future__ import annotations

import numpy as np

_SRGB2LIN = np.array([(c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                      for c in np.arange(256) / 255.0], np.float32)
_N_LIN = 4096
_x = np.linspace(0, 1, _N_LIN)
_LIN2SRGB = np.clip(np.where(_x <= 0.0031308, 12.92 * _x, 1.055 * _x ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255
                    ).astype(np.uint8)


def to_linear(img_u8: np.ndarray) -> np.ndarray:
    """uint8 sRGB (any channel order) -> float32 linear light."""
    return _SRGB2LIN[img_u8]


def to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    """float linear light -> uint8 sRGB via a 4096-entry LUT."""
    idx = (np.clip(lin, 0.0, 1.0) * (_N_LIN - 1) + 0.5).astype(np.int32)
    return _LIN2SRGB[idx]


def U(rng: np.random.Generator, r) -> float:
    """Sample uniformly from [lo, hi] (or return a scalar unchanged)."""
    if isinstance(r, (list, tuple)):
        return float(rng.uniform(r[0], r[1]))
    return float(r)


def add_sensor_noise(lin: np.ndarray, a: float, b: float, rng: np.random.Generator, chroma: float = 0.5) -> np.ndarray:
    """Poisson-Gaussian noise in linear light: variance = a*I + b. chroma mixes per-channel vs shared noise."""
    sd = np.sqrt(a * np.clip(lin, 0, None) + b).astype(np.float32)
    h, w, c = lin.shape
    n_shared = rng.standard_normal((h, w, 1), dtype=np.float32)
    n_chan = rng.standard_normal((h, w, c), dtype=np.float32)
    n = np.sqrt(1 - chroma) * n_shared + np.sqrt(chroma) * n_chan
    return lin + sd * n


def darken(img_bgr: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Simple global darkening: exposure gain, blue shift, gamma and sensor noise. Ignores scene depth."""
    lin = to_linear(img_bgr) * U(rng, cfg["gain"])
    t = U(rng, cfg["blue_tint"])
    lin[..., 0] *= 1 + t          # BGR: boost blue
    lin[..., 2] *= 1 - 0.5 * t    # cut red
    lin = add_sensor_noise(lin, U(rng, cfg["noise_a"]), U(rng, cfg["noise_b"]), rng)
    out = to_srgb_u8(lin)
    g = U(rng, cfg["gamma"])
    if abs(g - 1) > 1e-3:
        lut = (np.clip((np.arange(256) / 255.0) ** g, 0, 1) * 255 + 0.5).astype(np.uint8)
        out = lut[out]
    return out
