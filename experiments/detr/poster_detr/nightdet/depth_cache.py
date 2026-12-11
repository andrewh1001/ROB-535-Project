"""Stage 3: Depth Anything V2 (Small) depth cache over the day training images.

Writes one uint8 log-depth PNG per image to paths.depth_cache/<stem>.png (0 = missing, 1..255 = d_min..d_max
metres on a log scale, ~2.4% per step). Resumable: images whose PNG already exists are skipped, and each PNG is
written to a temp name and renamed, so an interrupted run never leaves a half-written file.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import p
from .data import depth_path, encode_depth, images_by, read_list


class _Imgs(Dataset):
    def __init__(self, files, h, w, mean, std):
        self.files, self.h, self.w = files, h, w
        self.mean = np.asarray(mean, np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = cv2.imread(self.files[i], cv2.IMREAD_COLOR)
        if im is None:
            return torch.zeros(3, self.h, self.w), i, False
        im = cv2.cvtColor(cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        im = (im.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(im.transpose(2, 0, 1).copy()), i, True


def load_depth_model(model_id: str, device: str, fp16: bool):
    import transformers
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    try:
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    except (KeyError, ValueError) as e:
        if "depth_anything" in str(e):
            raise RuntimeError(f"transformers {transformers.__version__} is too old for Depth Anything V2: "
                               "run  pip install -U \"transformers>=4.45\"") from e
        raise
    if fp16 and device.startswith("cuda"):
        model = model.half()
    mean = getattr(proc, "image_mean", [0.485, 0.456, 0.406])
    std = getattr(proc, "image_std", [0.229, 0.224, 0.225])
    return model, mean, std


def relative_to_metric(disp: np.ndarray, near: float, far: float) -> np.ndarray:
    """Relative inverse depth -> metres: the 2nd/98th disparity percentiles map to far/near."""
    lo, hi = np.percentile(disp, 2), np.percentile(disp, 98)
    t = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1)
    inv = 1.0 / far + t * (1.0 / near - 1.0 / far)
    return 1.0 / inv


def select_images(cfg: dict) -> list[str]:
    sub = cfg["depth"]["subset"]
    bdd = p(cfg, "bdd_yolo")
    if sub == "train_day":
        return images_by(bdd, "train", "daytime")
    if sub == "train_all":
        return images_by(bdd, "train")
    return read_list(Path(sub))


def build_depth_cache(cfg: dict, limit: int | None = None, device: str | None = None) -> dict:
    dc = cfg["depth"]
    out_dir = p(cfg, "depth_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = select_images(cfg)
    if limit:
        files = files[:limit]
    todo = [f for f in files if not depth_path(out_dir, f).exists()]
    print(f"[depth] {len(files)} images, {len(files) - len(todo)} already cached, {len(todo)} to do -> {out_dir}")
    if not todo:
        return {"total": len(files), "done": 0}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std = load_depth_model(dc["model_id"], device, bool(dc["fp16"]))
    dtype = next(model.parameters()).dtype
    ds = _Imgs(todo, int(dc["input_h"]), int(dc["input_w"]), mean, std)
    dl = DataLoader(ds, batch_size=int(dc["batch"]), num_workers=int(dc["workers"]), pin_memory=device != "cpu")
    sw, sh = int(dc["save_w"]), int(dc["save_h"])
    n, bad, t0 = 0, [], time.time()
    from tqdm import tqdm   # installed with transformers/ultralytics
    bar = tqdm(total=len(todo), unit="img", desc="depth", dynamic_ncols=True, smoothing=0.05)
    with torch.inference_mode():
        for x, idx, ok in dl:
            pred = model(pixel_values=x.to(device, dtype)).predicted_depth           # (B, h, w)
            pred = torch.nn.functional.interpolate(pred[:, None].float(), size=(sh, sw), mode="bilinear",
                                                   align_corners=False)[:, 0].cpu().numpy()
            for k in range(len(idx)):
                f = todo[int(idx[k])]
                if not bool(ok[k]):
                    bad.append(f)
                    continue
                d = pred[k]
                if dc["kind"] == "relative":
                    d = relative_to_metric(d, float(dc["rel_near"]), float(dc["rel_far"]))
                code = encode_depth(d, float(dc["d_min"]), float(dc["d_max"]))
                dst = depth_path(out_dir, f)
                tmp = dst.with_name(dst.stem + ".tmp.png")
                cv2.imwrite(str(tmp), code)
                os.replace(tmp, dst)
                n += 1
            bar.update(len(idx))
            if bad:
                bar.set_postfix(unreadable=len(bad))
    bar.close()
    info = {"model_id": dc["model_id"], "kind": dc["kind"], "d_min": dc["d_min"], "d_max": dc["d_max"],
            "save_wh": [sw, sh], "n_written": n, "unreadable": bad}
    (out_dir / "depth_cache_info.json").write_text(json.dumps(info, indent=2))
    print(f"[depth] wrote {n} maps in {(time.time() - t0) / 60:.1f} min; {len(bad)} unreadable images")
    return info
