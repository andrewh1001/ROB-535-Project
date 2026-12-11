"""Helpers around the bdd_yolo outputs (lists/, data_nightXXX.yaml, meta.csv). Nothing here re-converts data."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
           "traffic light", "traffic sign"]
VEHICLE_IDS = {2, 3, 4, 6}          # car, truck, bus, motorcycle get simulated tail/head lights
TRAFFIC_LIGHT_ID = 8


def budget_tag(budget) -> str:
    """Night-label budget in percent (0, 10, 100) -> 'night010'."""
    return f"night{int(round(float(budget))):03d}"


def data_yaml(bdd_yolo: Path, budget) -> Path:
    return Path(bdd_yolo) / f"data_{budget_tag(budget)}.yaml"


def read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def norm_key(path: str) -> str:
    """Case/slash-insensitive key so Windows paths from meta.csv match paths Ultralytics hands back."""
    return str(path).replace("\\", "/").lower()


@lru_cache(maxsize=4)
def read_meta(meta_csv: str) -> list[dict]:
    with open(meta_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tod_lookup(bdd_yolo: Path) -> dict[str, str]:
    """image path key -> 'daytime' | 'night'  (from meta.csv)."""
    return {norm_key(r["image_path"]): r["timeOfDay"] for r in read_meta(str(Path(bdd_yolo) / "meta.csv"))}


def images_by(bdd_yolo: Path, split: str, tod: str | None = None) -> list[str]:
    return [r["image_path"] for r in read_meta(str(Path(bdd_yolo) / "meta.csv"))
            if r["split"] == split and (tod is None or r["timeOfDay"] == tod)]


def make_train_yaml(bdd_yolo: Path, budget, val_list: str, out: Path) -> Path:
    """Copy data_nightXXX.yaml, optionally pointing val at val_day/val_night. Written into the run folder."""
    src = data_yaml(bdd_yolo, budget)
    d = yaml.safe_load(src.read_text())
    d["path"] = str(bdd_yolo)
    d["val"] = f"lists/{val_list}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


def label_path(img_path: str) -> Path:
    """Ultralytics rule: last /images/ -> /labels/, extension -> .txt."""
    s = str(img_path).replace("\\", "/")
    i = s.rfind("/images/")
    s = s[:i] + "/labels/" + s[i + len("/images/"):]
    return Path(s).with_suffix(".txt")


def read_yolo_labels(img_path: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """-> cls (N,), boxes xyxy pixels (N,4)."""
    lp = label_path(img_path)
    if not lp.exists():
        return np.zeros(0, int), np.zeros((0, 4), np.float32)
    rows = [ln.split() for ln in lp.read_text().splitlines() if ln.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4), np.float32)
    a = np.array(rows, np.float32)
    cls = a[:, 0].astype(int)
    xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return cls, np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


# ---- depth cache encoding: uint8 log-depth PNG (0 = missing) -------------------------------------------------------

def depth_path(depth_dir: Path, img_path: str) -> Path:
    return Path(depth_dir) / (Path(str(img_path).replace("\\", "/")).stem + ".png")


def encode_depth(d: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    d = np.clip(d, d_min, d_max)
    code = 1 + np.round(254 * (np.log(d) - np.log(d_min)) / (np.log(d_max) - np.log(d_min)))
    return code.astype(np.uint8)


def decode_depth(code: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    c = code.astype(np.float32)
    d = np.exp(np.log(d_min) + (c - 1) / 254 * (np.log(d_max) - np.log(d_min)))
    d[code == 0] = d_max
    return d
