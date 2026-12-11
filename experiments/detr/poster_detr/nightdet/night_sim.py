"""Stage 4, version 2: the depth-aware night simulator with switches for testing fixes.

This is a copy of night_sim.py (the Great Lakes version of 30 Nov, with distractor_n and shadow_floor)
with on/off switches added. With none of the new settings in the
config, it produces exactly the same images as night_sim.py (same random draws, same pixels), so it
can replace it without changing any existing result.

New settings (all go in the `sim` section of the config, all optional)

  Remove a part of the current simulator (ablations, default true = keep it)
    use_ambient, use_headlights, use_street, use_lamp_heads, use_vehicle_lights,
    use_traffic_lights, use_motion_blur, use_glow, use_noise, use_distractors

  Fixes (default off). The number is the rank in the "Sim night parameters" table.
    1  fix_vehicle_lights   most vehicles lit, head/tail chosen by position, no lights on side-on boxes,
                            soft light spill on the road under each lamp, brake lights
    2  fix_camera           noise that grows with the exposure gain like a real sensor, dashcam style
                            smoothing, crushed blacks and a JPEG round trip
    3  fix_missing_lights   reflections of lights on wet roads, lit windows and signs
    5  normal_mix           (existing key) 0.6 now, try 0.8 to 1.0
    6  min_gain             lowest exposure gain, 1.0 now (can only brighten), try 0.3
    7  fix_shading          flattens daytime shading and caps sun glints before relighting
    8  fix_rims             no surface-direction lighting across depth edges (also try light_res: 1.0)
    9  fix_lamps            street lamps only where the lamp head is seen against the sky, with a pole
    10 fix_glow_blur        starburst streaks on bright lights, blur that grows from the image centre
    11 fix_sky              daytime sky replaced by a dark night sky
    12 fix_bonnet           own bonnet and dashboard blacked out

Each fix has a few tuning settings with defaults below (FIX_DEFAULTS); override any of them in the config.
Images are BGR uint8 (Ultralytics/OpenCV order). Colours in the config are RGB and are flipped here.
"""
from __future__ import annotations

import cv2
import numpy as np

from .data import TRAFFIC_LIGHT_ID, VEHICLE_IDS
from .photometric import U, add_sensor_noise, to_linear, to_srgb_u8

# tuning values for the fixes; any of them can be overridden in the `sim` config section
FIX_DEFAULTS = {
    # 1 vehicle lights
    "vl_p_lit": 0.9,               # share of vehicles with lights on
    "vl_side_view_ar": 2.1,        # box width / height above this = seen from the side, no lights drawn
    "vl_oncoming_x": 0.42,         # box centre left of this fraction of the width = oncoming (white)
    "vl_near_h": 0.2,              # box taller than this fraction of the image = car just ahead / parked: tail lights
    "vl_dir_noise": 0.1,           # chance the head/tail choice is flipped anyway
    "vl_spill": 0.08,              # strength of the soft light patch on the road under the lamps
    "vl_p_brake": 0.3,             # chance tail lights are brake lights (2.5x brighter)
    # 2 camera
    "cam_noise_ref_gain": 3.0,     # gain at which the noise equals the current (calibrated) level
    "cam_denoise": [0.4, 0.8],     # how much of a 1 px blur is mixed in (dashcam noise reduction)
    "cam_black": [0.01, 0.04],     # sRGB level crushed to black
    "cam_jpeg_quality": [60, 85],
    # 3 missing light sources
    "ml_p_wet": 0.3,               # chance the road is wet (reflections under lights)
    "ml_reflect_len": 60.0,        # reflection streak length, px at 1280 width
    "ml_reflect_gain": 0.5,
    "ml_n_windows": [0, 8],        # lit windows / signs per image
    "ml_window_gain": [0.1, 0.5],
    # 7 shading
    "sh_flatten": 0.7,             # 0 = keep daytime shading, 1 = remove it fully
    "sh_sigma": 25.0,              # size of the shading estimate, px at 1280 width
    "sh_cap": 0.6,                 # linear-light cap that removes sun glints and white sky
    # 8 rims
    "rim_edge": 0.08,              # change of log depth per light-map pixel treated as a depth edge
    # 9 lamps
    "lamp_sky_depth": 100.0,       # lamp head must sit in front of something at least this far (sky)
    "lamp_tries": 25,
    # 10 glow and blur
    "gb_star_rays": [4, 8],
    "gb_star_strength": [0.05, 0.2],
    # 11 sky
    "sky_depth": 150.0,            # depth (m) treated as sky
    "sky_level": [0.0005, 0.004],  # linear radiance of the night sky before exposure (urban glow)
    # 12 bonnet
    "bonnet_max_frac": 0.3,        # search the bottom 30 % of the frame for the bonnet
    "bonnet_min_frac": 0.03,       # ignore a "bonnet" thinner than 3 % of the height
    "bonnet_level": 0.05,
}


def _opt(cfg, key):
    return cfg.get(key, FIX_DEFAULTS[key])


def _rgb2bgr(c) -> np.ndarray:
    return np.asarray(c, np.float32)[::-1].copy()


def _surface_cos(X, Y, Z):
    """Per-pixel unit normals from the back-projected point cloud (smoothed depth)."""
    dXx, dXy = np.gradient(X, axis=1), np.gradient(X, axis=0)
    dYx, dYy = np.gradient(Y, axis=1), np.gradient(Y, axis=0)
    dZx, dZy = np.gradient(Z, axis=1), np.gradient(Z, axis=0)
    n = np.stack([dYx * dZy - dZx * dYy, dZx * dXy - dXx * dZy, dXx * dYy - dYx * dXy], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    # orient normals towards the camera
    view = -np.stack([X, Y, Z], -1)
    flip = (n * view).sum(-1, keepdims=True) < 0
    return np.where(flip, -n, n)


def _lambert(normals, dx, dy, dz, r):
    """cos(angle between surface normal and direction surface->lamp)."""
    if normals is None:
        return 1.0
    lx, ly, lz = -dx / r, -dy / r, -dz / r
    return np.clip(normals[..., 0] * lx + normals[..., 1] * ly + normals[..., 2] * lz, 0.0, 1.0)


def _motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    k = max(3, int(np.ceil(length)) | 1)
    ker = np.zeros((k, k), np.float32)
    c = k // 2
    dx, dy = np.cos(np.deg2rad(angle_deg)) * length / 2, np.sin(np.deg2rad(angle_deg)) * length / 2
    cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return ker / max(ker.sum(), 1e-6)


def _radial_blur(img, cx, cy, amount, steps=6):
    """Zoom blur about (cx, cy): zero at the centre, growing towards the edges (forward motion)."""
    H, W = img.shape[:2]
    acc = img.copy()
    for k in range(1, steps):
        z = 1.0 + amount * k / (steps - 1)
        M = np.array([[z, 0, (1 - z) * cx], [0, z, (1 - z) * cy]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / steps


def _starburst(hi, n_rays, length, angle0):
    """Thin streaks through bright points (diffraction / windscreen scratches)."""
    k = max(5, int(length) | 1)
    acc = np.zeros_like(hi)
    for j in range(n_rays):
        a = np.deg2rad(angle0 + 180.0 * j / n_rays)
        ker = np.zeros((k, k), np.float32)
        c = k // 2
        dx, dy = np.cos(a) * c, np.sin(a) * c
        cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
        prof = np.exp(-np.abs(np.arange(k) - c) / (0.35 * c + 1e-6))
        ker *= np.maximum(prof[None, :], prof[:, None])
        acc += cv2.filter2D(hi, -1, ker / max(ker.sum(), 1e-6))
    return acc / n_rays


def _blob(E, cx, cy, sx, sy, col):
    """Add a soft elliptical Gaussian patch of colour col to E (in place)."""
    H, W = E.shape[:2]
    x0, x1 = int(max(0, cx - 3 * sx)), int(min(W, cx + 3 * sx + 1))
    y0, y1 = int(max(0, cy - 3 * sy)), int(min(H, cy + 3 * sy + 1))
    if x1 <= x0 or y1 <= y0:
        return
    xx = (np.arange(x0, x1, dtype=np.float32) - cx) / max(sx, 1e-3)
    yy = (np.arange(y0, y1, dtype=np.float32) - cy) / max(sy, 1e-3)
    g = np.exp(-0.5 * (yy[:, None] ** 2 + xx[None, :] ** 2))
    E[y0:y1, x0:x1] += g[..., None] * col


def _bonnet_row(depth_full, max_frac, min_frac):
    """First image row of the bonnet, or None. Over the road the row-median depth falls smoothly towards
    the bottom of the frame. The bonnet edge shows up as a sudden drop in depth, with nearly constant
    depth below it (monocular depth does not see the bonnet as being under a metre away)."""
    H = depth_full.shape[0]
    top = int(H * (1 - max_frac))
    prof = np.median(depth_full[top:], axis=1)
    ratio = prof[:-1] / np.maximum(prof[1:], 1e-3)
    drops = np.where(ratio > 1.25)[0]
    if not len(drops):
        return None
    i = int(drops[-1]) + 1
    below = prof[i:]
    if len(below) < min_frac * H or below.max() / max(below.min(), 1e-3) > 1.4:
        return None
    return top + i

def _srgb2lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _relight_objects(out, cls, boxes, cfg, rng):
    """Object-aware exposure: in real BDD night, labeled objects are visible (annotators only box what they can see,
    and objects are usually lit by street lights, other cars or their own lamps), while a purely geometric sim leaves
    many of them crushed to black. With prob obj_relight_p per box, brighten a feathered region around the box so its
    mean luma reaches a target drawn from obj_target_luma (sign_target_luma for retroreflective traffic signs).
    Never darkens. Traffic lights are left alone (already emissive)."""
    p = float(cfg.get("obj_relight_p", 0.0))
    if p <= 0 or boxes is None or not len(boxes):
        return out
    H, W = out.shape[:2]
    sign_id = int(cfg.get("sign_class_id", 9))
    gmax = float(cfg.get("obj_max_gain", 40.0))
    boost = np.zeros((H, W), np.float32)
    for c, (x1, y1, x2, y2) in zip(cls, boxes):
        if int(c) == TRAFFIC_LIGHT_ID or rng.random() >= p:
            continue
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        patch = out[y1:y2, x1:x2]
        cur = float((patch[..., 0] * 0.0722 + patch[..., 1] * 0.7152 + patch[..., 2] * 0.2126).mean())
        rngkey = "sign_target_luma" if int(c) == sign_id else "obj_target_luma"
        tgt = _srgb2lin(U(rng, cfg.get(rngkey, [0.08, 0.3])))
        g = float(np.clip(tgt / max(cur, 1e-5), 1.0, gmax))
        if g <= 1.0:
            continue
        gx, gy = max(2, int(0.25 * bw)), max(2, int(0.25 * bh))
        X1, Y1, X2, Y2 = max(0, x1 - gx), max(0, y1 - gy), min(W, x2 + gx), min(H, y2 + gy)
        m = np.zeros((Y2 - Y1, X2 - X1), np.float32)
        m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.12 * min(bw, bh)))
        np.maximum(boost[Y1:Y2, X1:X2], (g - 1.0) * m, out=boost[Y1:Y2, X1:X2])
    if boost.any():
        out = out * (1.0 + boost)[..., None]
    return out

def simulate_night(img_bgr: np.ndarray, depth_m: np.ndarray, cfg: dict, rng: np.random.Generator,
                   cls: np.ndarray | None = None, boxes: np.ndarray | None = None,
                   return_layers: bool = False):
    """Turn a day image into a night image. Same arguments and outputs as night_sim.simulate_night."""
    H, W = img_bgr.shape[:2]
    s = W / 1280.0                                   # pixel-size parameters are given at 1280 width
    lin = to_linear(img_bgr)
    on = lambda k: bool(cfg.get(k, True))            # noqa: E731  ablation switches, default on
    fix = lambda k: bool(cfg.get(k, False))          # noqa: E731  fixes, default off

    # 7: flatten daytime shading (sun / shadow) and cap glints before relighting. No random draws.
    if fix("fix_shading"):
        Y = lin[..., 0] * 0.0722 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.2126
        sig = max(1.0, float(_opt(cfg, "sh_sigma")) * s)
        shade_est = cv2.GaussianBlur(Y, (0, 0), sig) / max(float(Y.mean()), 1e-4)
        k = float(_opt(cfg, "sh_flatten"))
        lin = lin / np.clip(shade_est, 0.25, 4.0)[..., None] ** k
        lin = np.minimum(lin, float(_opt(cfg, "sh_cap")))

    # ---- geometry at reduced resolution (lighting is smooth) ------------------------------------------------
    lr = float(cfg.get("light_res", 0.5))
    h, w = max(16, int(round(H * lr))), max(16, int(round(W * lr)))
    logd = cv2.resize(np.log(np.clip(depth_m.astype(np.float32), 0.3, 1000.0)), (w, h), interpolation=cv2.INTER_AREA)
    Z = np.exp(cv2.GaussianBlur(logd, (0, 0), 1.0))
    f = float(cfg["focal_frac"]) * w
    cx, cy = w / 2.0, float(cfg["horizon_frac"]) * h
    xs = ((np.arange(w, dtype=np.float32) + 0.5 - cx) / f)[None, :]
    ys = ((np.arange(h, dtype=np.float32) + 0.5 - cy) / f)[:, None]
    X, Y = xs * Z, ys * Z                            # camera coords: x right, y down, z forward
    normals = _surface_cos(X, Y, Z) if cfg.get("use_normals", True) else None
    k_norm = float(cfg.get("normal_mix", 0.6))       # 0 = ignore orientation, 1 = full Lambert

    edge = None
    if fix("fix_rims") and normals is not None:      # 8: no orientation lighting across depth jumps
        lz = np.log(Z)
        g = np.maximum(np.abs(np.gradient(lz, axis=1)), np.abs(np.gradient(lz, axis=0)))
        edge = cv2.dilate((g > float(_opt(cfg, "rim_edge")) * (0.5 / lr)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def shade(dx, dy, dz):
        r2 = dx * dx + dy * dy + dz * dz
        r = np.sqrt(r2)
        cos = _lambert(normals, dx, dy, dz, r)
        if edge is not None:
            cos = np.where(edge, 0.3, cos)           # neutral value instead of a bright rim
        return r2, r, (1 - k_norm) + k_norm * cos

    cam_h = float(cfg["cam_height"])
    L = np.zeros((h, w, 3), np.float32)

    # ambient (moon / sky glow), uniform
    t = rng.random()
    tint = (1 - t) * _rgb2bgr(cfg["ambient_tint"][0]) + t * _rgb2bgr(cfg["ambient_tint"][1])
    L += U(rng, cfg["ambient"]) * tint * (1.0 if on("use_ambient") else 0.0)

    # ego headlights: two lamps 0.65 m above road, +-0.7 m from centre, ~1.8 m ahead of the camera (bumper),
    # so the bonnet and anything behind the bumper get no headlight
    high = rng.random() < float(cfg.get("p_high_beam", 0.0))
    P = U(rng, cfg["headlight_power"])
    pitch = float(cfg["headlight_pitch"]) + (2.0 if high else 0.0)
    s_az, s_el = float(cfg["headlight_sigma_az"]), float(cfg["headlight_sigma_el"]) * (1.6 if high else 1.0)
    head = np.zeros((h, w), np.float32)
    for lx in (-0.7, 0.7):
        dx, dy, dz = X - lx, Y - (cam_h - 0.65), Z - 1.8
        r2, r, cosf = shade(dx, dy, dz)
        az = np.degrees(np.arctan2(dx, dz))
        el = np.degrees(np.arctan2(-dy, np.sqrt(dx * dx + dz * dz)))
        beam = np.exp(-0.5 * (az / s_az) ** 2) * np.exp(-0.5 * ((el - pitch) / s_el) ** 2)
        if not high:  # low-beam cut-off: little light above the beam centre
            beam *= 1.0 / (1.0 + np.exp(np.clip((el - (pitch + float(cfg["headlight_cutoff"]))) / 0.4, -60.0, 60.0)))
        head += np.where(dz > 0.2, P * beam * cosf / (r2 + 1.0), 0.0)
    if not on("use_headlights"):
        head[:] = 0.0
    L += head[..., None] * _rgb2bgr(cfg["headlight_color"])

    # full-resolution depth, needed by the lamp, sky and bonnet fixes (no random draws)
    Ff, Cx, Cy = float(cfg["focal_frac"]) * W, W / 2.0, float(cfg["horizon_frac"]) * H
    depth_full = None
    if fix("fix_lamps") or fix("fix_sky") or fix("fix_bonnet"):
        depth_full = cv2.resize(Z, (W, H), interpolation=cv2.INTER_LINEAR)

    # street lamps at random 3-D positions with a downward cos^m cone
    street = np.zeros((h, w, 3), np.float32)
    lamps = []
    n0, n1 = cfg["n_street"]
    for _ in range(int(rng.integers(n0, n1 + 1))):
        side = rng.choice([-1.0, 1.0])
        Xs = side * U(rng, cfg["street_lateral"])
        Ys = cam_h - U(rng, cfg["street_height"])     # negative = above camera
        Zs = U(rng, cfg["street_dist"])
        if fix("fix_lamps"):                           # 9: re-draw until the head is seen against the sky
            ok = False
            for _try in range(int(_opt(cfg, "lamp_tries"))):
                u, v = Cx + Ff * Xs / Zs, Cy + Ff * Ys / Zs
                if 0 <= u < W and 0 <= v < H and depth_full[int(v), int(u)] >= float(_opt(cfg, "lamp_sky_depth")):
                    ok = True
                    break
                side = rng.choice([-1.0, 1.0])
                Xs = side * U(rng, cfg["street_lateral"])
                Ys = cam_h - U(rng, cfg["street_height"])
                Zs = U(rng, cfg["street_dist"])
            if not ok:
                continue
        Ps = U(rng, cfg["street_power"])
        col = _rgb2bgr(cfg["street_colors"][int(rng.integers(len(cfg["street_colors"])))])
        dx, dy, dz = X - Xs, Y - Ys, Z - Zs
        r2, r, cosf = shade(dx, dy, dz)
        cone = np.clip(dy / r, 0.0, 1.0) ** float(cfg["street_exponent"])
        street += (Ps * cone * cosf / (r2 + 1.0))[..., None] * col
        lamps.append((Xs, Ys, Zs, Ps, col))
    if not on("use_street"):
        street[:] = 0.0
    L += street

    L_full = cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)
    out = lin * L_full

    # 11: dark night sky instead of the relit daytime sky
    if fix("fix_sky"):
        sky = (depth_full >= float(_opt(cfg, "sky_depth"))).astype(np.float32)
        sky[int(Cy + 0.1 * H):] = 0.0
        sky = cv2.GaussianBlur(sky, (0, 0), max(1.0, 3.0 * s))[..., None]
        grad = np.linspace(0.6, 1.0, H, dtype=np.float32)[:, None, None]   # a little brighter near the horizon
        sky_rad = U(rng, _opt(cfg, "sky_level")) * tint * grad
        out = out * (1 - sky) + sky * sky_rad

    # 12: own bonnet / dashboard is black at night. Monocular depth does not see the bonnet as near; instead
    #     the depth drops suddenly where the bonnet starts and stays nearly flat below it. Conservative: when
    #     no clear edge is found the image is left alone (on the sample this found 2 of the ~6 visible bonnets).
    if fix("fix_bonnet"):
        raw = cv2.resize(depth_m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)  # unblurred: keeps the sharp edge
        v0 = _bonnet_row(raw, float(_opt(cfg, "bonnet_max_frac")), float(_opt(cfg, "bonnet_min_frac")))
        if v0 is not None:
            near = np.zeros((H, W), np.float32)
            near[v0:] = 1.0
            near = cv2.GaussianBlur(near, (0, 0), max(1.0, 2.0 * s))[..., None]
            out = out * (1 - near * (1 - float(_opt(cfg, "bonnet_level"))))

    # ---- emissive sources ----------------------------------------------------------------------------------
    E = np.zeros_like(out)
    ge = U(rng, cfg["emissive_gain"])
    for (Xs, Ys, Zs, Ps, col) in lamps:            # visible lamp heads
        if Zs <= 0.5:
            continue
        u, v = Cx + Ff * Xs / Zs, Cy + Ff * Ys / Zs
        if not (0 <= u < W and 0 <= v < H):
            continue
        if depth_full is None:
            depth_full = cv2.resize(Z, (W, H), interpolation=cv2.INTER_LINEAR)
        if depth_full[int(v), int(u)] < 0.7 * Zs:  # occluded by something nearer
            continue
        rad = max(1.0, 0.12 * Ff / Zs)
        if fix("fix_lamps"):                         # 9: dark pole from the head down to the road
            vg = min(H - 1, Cy + Ff * cam_h / Zs)
            pw = max(1, int(round(0.15 * Ff / Zs)))
            pole = np.zeros((H, W), np.uint8)
            cv2.line(pole, (int(u), int(v)), (int(u), int(vg)), 1, pw)
            vis = (pole > 0) & (depth_full >= 0.85 * Zs)
            out[vis] *= 0.05
        if on("use_lamp_heads"):
            cv2.circle(E, (int(u), int(v)), int(np.ceil(rad)), tuple(float(c) * ge for c in col), -1, cv2.LINE_AA)
    if boxes is not None and len(boxes):
        for c, (x1, y1, x2, y2) in zip(cls, boxes):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                continue
            if int(c) == TRAFFIC_LIGHT_ID and cfg.get("traffic_light_emissive", True):
                if not on("use_traffic_lights"):
                    continue
                a, b, cc, d = int(y1), int(y2) + 1, int(x1), int(x2) + 1
                patch = lin[a:b, cc:d]
                lum = patch.mean(-1, keepdims=True)
                lit = np.clip((lum - 0.15) / 0.35, 0, 1)    # only the lit lamp, not the housing
                E[a:b, cc:d] = np.maximum(E[a:b, cc:d], patch * lit * ge)
            elif int(c) in VEHICLE_IDS and fix("fix_vehicle_lights"):
                # 1: lights decided by geometry instead of coin flips
                lit_v = rng.random() < float(_opt(cfg, "vl_p_lit"))
                flip = rng.random() < float(_opt(cfg, "vl_dir_noise"))
                brake = rng.random() < float(_opt(cfg, "vl_p_brake"))
                jitter = U(rng, [0.5, 1.5])
                if not lit_v or not on("use_vehicle_lights") or bw / max(bh, 1e-3) > float(_opt(cfg, "vl_side_view_ar")):
                    continue
                oncoming = (0.5 * (x1 + x2) < float(_opt(cfg, "vl_oncoming_x")) * W) != flip
                if bh > float(_opt(cfg, "vl_near_h")) * H:  # big near box: nearly always a rear view
                    oncoming = False
                col = np.array([0.9, 0.95, 1.0], np.float32) if oncoming else np.array([0.03, 0.03, 1.0], np.float32)
                inten = ge * (3.0 if oncoming else (2.5 if brake else 1.0)) * jitter
                rad = max(1.0, (0.045 if oncoming else 0.035) * bw)
                yy = y2 - (0.3 if oncoming else 0.4) * bh
                pts = [(x1 + 0.5 * bw, yy)] if int(c) == 6 else [(x1 + 0.17 * bw, yy), (x2 - 0.17 * bw, yy)]
                for (px, py) in pts:
                    cv2.circle(E, (int(px), int(py)), int(np.ceil(rad)), tuple(float(v) * inten for v in col), -1,
                               cv2.LINE_AA)
                sp = float(_opt(cfg, "vl_spill"))
                if sp > 0:                           # light thrown onto the road below / in front of the lamps
                    _blob(E, 0.5 * (x1 + x2), y2 + 0.05 * bh, 0.45 * bw, 0.12 * bh + 1, col * inten * sp * 0.1)
            elif int(c) in VEHICLE_IDS and rng.random() < float(cfg["vehicle_lights_p"]):
                oncoming = rng.random() < float(cfg["vehicle_head_p"])
                col = np.array([0.9, 0.95, 1.0], np.float32) if oncoming else np.array([0.03, 0.03, 1.0], np.float32)
                inten = ge * (3.0 if oncoming else 1.0) * U(rng, [0.5, 1.5])
                if not on("use_vehicle_lights"):
                    continue
                rad = max(1.0, (0.045 if oncoming else 0.035) * bw)
                yy = y2 - (0.3 if oncoming else 0.4) * bh
                pts = [(x1 + 0.5 * bw, yy)] if int(c) == 6 else [(x1 + 0.17 * bw, yy), (x2 - 0.17 * bw, yy)]
                for (px, py) in pts:
                    cv2.circle(E, (int(px), int(py)), int(np.ceil(rad)), tuple(float(v) * inten for v in col), -1,
                               cv2.LINE_AA)

    # unlabeled bright distractors (distant lamps, reflections, signs): breaks the "bright blob = labeled object"
    # shortcut that vehicle lights alone would teach. Placed outside every labeled box.
    d0, d1 = cfg.get("distractor_n", [0, 0])
    nd = int(rng.integers(int(d0), int(d1) + 1))
    if nd:
        bx = np.asarray(boxes, np.float32).reshape(-1, 4) if boxes is not None and len(boxes) else np.zeros((0, 4), np.float32)
        cols = [np.array(c, np.float32) for c in ([1.0, 0.95, 0.9], [0.4, 0.7, 1.0], [0.05, 0.05, 1.0], [0.6, 0.9, 1.0])]  # BGR
        placed, tries = 0, 0
        while placed < nd and tries < 20 * nd:
            tries += 1
            u = rng.uniform(0, W); v = rng.uniform(0.25 * H, 0.75 * H)
            if len(bx) and np.any((u >= bx[:, 0] - 3) & (u <= bx[:, 2] + 3) & (v >= bx[:, 1] - 3) & (v <= bx[:, 3] + 3)):
                continue
            rad = max(1.0, rng.uniform(1.0, 6.0) * s)
            col = cols[int(rng.integers(len(cols)))] * ge * float(rng.uniform(0.5, 3.0))
            if on("use_distractors"):
                cv2.circle(E, (int(u), int(v)), int(np.ceil(rad)), tuple(float(c) for c in col), -1, cv2.LINE_AA)
            placed += 1
    # 3: missing light sources (lit windows and signs, reflections on a wet road)
    if fix("fix_missing_lights"):
        if depth_full is None:
            depth_full = cv2.resize(Z, (W, H), interpolation=cv2.INTER_LINEAR)
        n_win = int(rng.integers(int(_opt(cfg, "ml_n_windows")[0]), int(_opt(cfg, "ml_n_windows")[1]) + 1))
        warm = [np.array([0.45, 0.75, 1.0], np.float32), np.array([0.8, 0.9, 1.0], np.float32),
                np.array([0.2, 0.35, 1.0], np.float32), np.array([1.0, 0.85, 0.6], np.float32)]
        for _ in range(n_win):
            u, v = rng.uniform(0, W), rng.uniform(0.05 * H, Cy)
            d = float(depth_full[int(v), int(u)])
            if not (15.0 <= d < float(_opt(cfg, "sky_depth"))):   # only on buildings, not sky or near objects
                continue
            if boxes is not None and len(boxes) and np.any((boxes[:, 0] <= u) & (u <= boxes[:, 2]) &
                                                          (boxes[:, 1] <= v) & (v <= boxes[:, 3])):
                continue                                          # never on a labelled object
            ww, hh = max(2, int(rng.uniform(0.4, 1.2) * Ff / d)), max(2, int(rng.uniform(0.4, 1.0) * Ff / d))
            g = U(rng, _opt(cfg, "ml_window_gain")) * ge
            colw = warm[int(rng.integers(len(warm)))]
            cv2.rectangle(E, (int(u), int(v)), (int(u) + ww, int(v) + hh), tuple(float(x) * g for x in colw), -1)
        if rng.random() < float(_opt(cfg, "ml_p_wet")):
            L_ref = max(5, int(float(_opt(cfg, "ml_reflect_len")) * s))
            ker = np.zeros((2 * L_ref + 1, 1), np.float32)
            off = np.arange(L_ref + 1)[::-1]                     # rows below the light
            ker[: L_ref + 1, 0] = np.exp(-off / (0.4 * L_ref)) * (off >= L_ref // 6)   # streak starts a little below
            ker /= ker.sum()
            refl = cv2.filter2D(E, -1, ker, borderType=cv2.BORDER_CONSTANT)
            refl = cv2.GaussianBlur(refl, (0, 0), sigmaX=max(1.0, 1.5 * s), sigmaY=0.5)   # rough surface: soft edges
            road = np.zeros((H, 1, 1), np.float32)
            road[int(Cy):] = 1.0
            E = E + refl * road * float(_opt(cfg, "ml_reflect_gain"))

    out = out + E

    # ---- optics and sensor ---------------------------------------------------------------------------------
    if rng.random() < float(cfg["motion_blur_p"]):
        blen, bang = U(rng, cfg["motion_blur_len"]) * s, rng.uniform(-12, 12)
        if on("use_motion_blur"):
            if fix("fix_glow_blur"):                 # 10: blur radiating from the vanishing point
                out = _radial_blur(out, Cx, Cy, amount=2.0 * blen / W)
            else:
                out = cv2.filter2D(out, -1, _motion_kernel(blen, bang))
    lum = out[..., 0] * 0.0722 + out[..., 1] * 0.7152 + out[..., 2] * 0.2126   # BGR
    gain = float(np.clip(U(rng, cfg["exposure_target"]) / max(float(np.clip(lum, 0, 1).mean()), 1e-5),
                         float(cfg.get("min_gain", 1.0)), float(cfg["max_gain"])))   # 6: min_gain
    out *= gain
    out = _relight_objects(out, cls, boxes, cfg, rng)   # object-aware exposure (obj_relight_p, 1 Dec)
    hi = np.clip(out - float(cfg["glow_threshold"]), 0, None)
    if hi.max() > 0:
        sig = U(rng, cfg["glow_sigma"]) * s
        st = U(rng, cfg["glow_strength"])
        if on("use_glow"):
            # bloom is smooth: blur at quarter resolution and upsample (much cheaper than full-res large-sigma blurs)
            q = cv2.resize(hi, (max(8, W // 4), max(8, H // 4)), interpolation=cv2.INTER_AREA)
            bloom = st * cv2.GaussianBlur(q, (0, 0), max(sig / 4, 0.5)) + 0.5 * st * cv2.GaussianBlur(q, (0, 0), 3 * sig / 4)
            out = out + cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
            if fix("fix_glow_blur"):                 # 10: starburst streaks around bright lights
                n_rays = int(rng.integers(int(_opt(cfg, "gb_star_rays")[0]), int(_opt(cfg, "gb_star_rays")[1]) + 1))
                star = _starburst(q, n_rays, max(5.0, 12.0 * sig / 4), rng.uniform(0, 180))
                out = out + U(rng, _opt(cfg, "gb_star_strength")) * 8.0 * cv2.resize(star, (W, H), interpolation=cv2.INTER_LINEAR)
    sf = cfg.get("shadow_floor", 0.0)              # veiling glare / black level: real cameras lift shadows
    if (isinstance(sf, (list, tuple)) and max(sf) > 0) or (not isinstance(sf, (list, tuple)) and float(sf) > 0):
        out = out + U(rng, sf)
    if fix("fix_camera"):
        # 2: sensor noise grows with gain (shot noise ~ g, read noise ~ g^2), then dashcam processing
        rel = gain / float(_opt(cfg, "cam_noise_ref_gain"))
        a_eff, b_eff = U(rng, cfg["noise_a"]) * 0.3 * rel, U(rng, cfg["noise_b"]) * 0.3 * rel * rel
        if on("use_noise"):
            out = add_sensor_noise(out, a_eff, b_eff, rng, float(cfg.get("chroma_noise", 0.5)))
        dn = U(rng, _opt(cfg, "cam_denoise"))
        out = (1 - dn) * out + dn * cv2.GaussianBlur(out, (0, 0), max(0.6, 1.0 * s * 2))
        blk = U(rng, _opt(cfg, "cam_black"))
        q_jpeg = int(round(U(rng, _opt(cfg, "cam_jpeg_quality"))))
        srgb = to_srgb_u8(out).astype(np.float32) / 255.0
        srgb = np.clip((srgb - blk) / (1 - blk), 0, 1)
        night = (srgb * 255 + 0.5).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", night, [cv2.IMWRITE_JPEG_QUALITY, q_jpeg])
        night = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        gscale = float(np.clip(gain / 10.0, 0.3, 4.0))  # more analogue gain -> more visible noise
        a_n, b_n = U(rng, cfg["noise_a"]) * gscale, U(rng, cfg["noise_b"]) * gscale
        if on("use_noise"):
            out = add_sensor_noise(out, a_n, b_n, rng, float(cfg.get("chroma_noise", 0.5)))
        night = to_srgb_u8(out)
    if return_layers:
        return night, {"L": L_full, "headlights": cv2.resize(head, (W, H)), "street": cv2.resize(street, (W, H)),
                       "emissive": E, "gain": gain, "depth": cv2.resize(Z, (W, H)), "n_lamps": len(lamps)}
    return night
