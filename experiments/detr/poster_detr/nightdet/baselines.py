"""Stage 1 launchers for the transformer baselines: RF-DETR Nano and D-FINE-S.

Both train on the COCO export that bdd100k_to_yolo.py --coco already wrote (bdd_yolo/coco/...), so they see the
same images, splits, budgets and boxes as YOLO. YOLO26-S baselines go through the YOLO runner (method 'baseline').
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

from .config import p
from .data import budget_tag


def run_name(model: str, budget, seed: int) -> str:
    return f"{model}_{budget_tag(budget)}_s{seed}"


# ------------------------------------------------------------------------------------------------ RF-DETR Nano
def rfdetr_model_name(night: str = "none") -> str:
    return "rfdetr_nano" if night in (None, "", "none") else f"rfdetr_nano_{night}"


def rfdetr_dirs(cfg, budget, seed, night: str = "none"):
    ds = p(cfg, "bdd_yolo") / "coco" / f"rfdetr_{budget_tag(budget)}"
    out = p(cfg, "runs") / "rfdetr" / run_name(rfdetr_model_name(night), budget, seed)
    return ds, out


def install_rfdetr_night(cfg: dict, night: str) -> None:
    """Turn day TRAIN images into darkened / simulated night images inside RF-DETR's data loader (same calibrated
    darken / sim settings and p_night as the YOLO runs). Val/test images are never touched: only images whose stem is
    a train-split daytime image are eligible. Patched on the class, so forked DataLoader workers inherit it."""
    import cv2
    import numpy as np
    from PIL import Image
    from rfdetr.datasets import coco as rcoco

    from .data import decode_depth, depth_path, images_by
    from .night_sim import simulate_night
    from .photometric import darken

    day = {Path(str(x).replace("\\", "/")).stem for x in images_by(p(cfg, "bdd_yolo"), "train", "daytime")}
    pn, ddir = float(cfg["aug"]["p_night"]), p(cfg, "depth_cache")
    dmin, dmax = float(cfg["depth"]["d_min"]), float(cfg["depth"]["d_max"])
    off = int(cfg["rfdetr"].get("class_offset", 1))
    orig = getattr(rcoco.CocoDetection, "_nightdet_orig", None) or rcoco.CocoDetection._decode_image
    stats = {"night": 0, "seen": 0, "no_depth": 0}

    def _decode_image(self, image_id):
        img, (xs, ys) = orig(self, image_id)
        fn = self.coco.loadImgs(image_id)[0]["file_name"]
        stem = Path(str(fn).replace("\\", "/")).stem
        stats["seen"] += 1
        if stem not in day or np.random.random() >= pn:
            return img, (xs, ys)
        rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if night == "darken":
            out = darken(bgr, cfg["darken"], rng)
        else:
            code = cv2.imread(str(depth_path(ddir, fn)), cv2.IMREAD_UNCHANGED)
            if code is None:
                stats["no_depth"] += 1
                return img, (xs, ys)
            anns = self.coco.loadAnns(self.coco.getAnnIds(image_id))
            cls = np.array([int(a["category_id"]) - off for a in anns], int)
            b = np.array([a["bbox"] for a in anns], np.float32).reshape(-1, 4)
            xyxy = np.stack([b[:, 0] * xs, b[:, 1] * ys, (b[:, 0] + b[:, 2]) * xs, (b[:, 1] + b[:, 3]) * ys], 1)
            out = simulate_night(bgr, decode_depth(code, dmin, dmax), cfg["sim"], rng, cls, xyxy)
        stats["night"] += 1
        n = stats["seen"]
        if n in (200, 5000) :
            print(f"[rfdetr-{night}] worker made {stats['night']}/{n} night images, missing depth {stats['no_depth']}")
        return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)), (xs, ys)

    rcoco.CocoDetection._nightdet_orig = orig
    rcoco.CocoDetection._decode_image = _decode_image
    print(f"[rfdetr] night augmentation '{night}' on {len(day)} train day images, p_night={pn}")


def rfdetr_best(out: Path) -> Path | None:
    for n in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        if (out / n).exists():
            return out / n
    return None


def train_rfdetr(cfg: dict, budget, seed: int, device: str | None = None, night: str = "none") -> Path:
    from rfdetr import RFDETRNano

    rc = cfg["rfdetr"]
    ds, out = rfdetr_dirs(cfg, budget, seed, night)
    if not (ds / "train" / "_annotations.coco.json").exists():
        raise FileNotFoundError(f"{ds} missing: re-run bdd100k_to_yolo.py with --coco")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print(f"[rfdetr] {out.name} already done")
        return out
    kw = dict(dataset_dir=str(ds), output_dir=str(out), epochs=int(rc["epochs"]), batch_size=int(rc["batch_size"]),
              grad_accum_steps=int(rc["grad_accum_steps"]), num_workers=int(rc["num_workers"]), seed=int(seed))
    for extra in ("lr", "early_stopping", "checkpoint_interval"):
        if extra in rc:
            kw[extra] = rc[extra]
    last = next((out / n for n in ("last.ckpt", "checkpoint.pth") if (out / n).exists()), None)
    if last is not None:
        kw["resume"] = str(last)
        print(f"[rfdetr] resuming from {last}")
    if device:
        kw["device"] = device
    mk = {"resolution": int(rc["resolution"])}
    if rc.get("pretrain_weights"):           # local copy of the COCO checkpoint, if the auto-download is blocked
        mk["pretrain_weights"] = str(rc["pretrain_weights"])
    if str(rc.get("assignment", "auto")) == "scipy":
        import torch_linear_assignment.assignment as tla
        tla._cuda_uses_triton = lambda cost: False
        print("[rfdetr] Hungarian matching: SciPy on CPU (rfdetr.assignment=scipy)")
    if night not in (None, "", "none"):
        install_rfdetr_night(cfg, night)
    model = RFDETRNano(**mk)
    model.train(**kw)
    best = rfdetr_best(out)
    (out / "DONE.json").write_text(json.dumps({"best": str(best) if best else None, "budget": budget, "seed": seed,
                                                "night": night}))
    return out


# ------------------------------------------------------------------------------------------------ D-FINE-S
def dfine_dirs(cfg, budget, seed):
    out = p(cfg, "runs") / "dfine" / run_name("dfine_s", budget, seed)
    return p(cfg, "dfine_repo"), out


def write_dfine_configs(cfg: dict, budget, seed: int, out: Path) -> Path:
    """Copy the generated dataset yml into the repo and write a matching D-FINE-S model config."""
    repo, _ = dfine_dirs(cfg, budget, seed)
    dc = cfg["dfine"]
    tag = budget_tag(budget)
    src = p(cfg, "bdd_yolo") / "coco" / f"dfine_{tag}.yml"
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: re-run bdd100k_to_yolo.py with --coco")
    ds_cfg = repo / "configs" / "dataset" / f"bdd_{tag}.yml"
    ds_cfg.write_text(src.read_text())
    base = yaml.safe_load((repo / "configs/dfine/custom/dfine_hgnetv2_s_custom.yml").read_text())
    E = int(dc["epochs"])
    stop = max(1, E - max(1, E // 10))               # turn strong aug off for the last ~10% (repo: 200 of 220)
    base["__include__"] = [f"../../dataset/bdd_{tag}.yml" if "custom_detection" in inc else inc
                           for inc in base["__include__"]]
    base["output_dir"] = str(out).replace("\\", "/")
    base["epochs"] = E
    base.setdefault("train_dataloader", {})
    base["train_dataloader"]["total_batch_size"] = int(dc["total_batch_size"])
    base["train_dataloader"].setdefault("dataset", {}).setdefault("transforms", {}).setdefault("policy", {})["epoch"] = stop
    base["train_dataloader"].setdefault("collate_fn", {})["stop_epoch"] = stop
    base["train_dataloader"]["num_workers"] = int(dc.get("num_workers", 16))
    base.setdefault("val_dataloader", {})["total_batch_size"] = int(dc["val_batch_size"])
    mcfg = repo / "configs" / "dfine" / "custom" / f"dfine_hgnetv2_s_bdd_{tag}.yml"
    mcfg.write_text("# generated by nightdet.baselines\n" + yaml.safe_dump(base, sort_keys=False))
    return mcfg


def dfine_best(out: Path) -> Path | None:
    for n in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
        if (out / n).exists():
            return out / n
    return None


def dfine_epochs_done(out: Path) -> int:
    log = out / "log.txt"
    if not log.exists():
        return 0
    return sum(1 for ln in log.read_text().splitlines() if ln.strip().startswith("{"))


def train_dfine(cfg: dict, budget, seed: int, device: str | None = None) -> Path:
    repo, out = dfine_dirs(cfg, budget, seed)
    if not (repo / "train.py").exists():
        raise FileNotFoundError(f"D-FINE repo not found at {repo}: git clone https://github.com/Peterande/D-FINE")
    out.mkdir(parents=True, exist_ok=True)
    E = int(cfg["dfine"]["epochs"])
    if (out / "DONE.json").exists() or dfine_epochs_done(out) >= E:
        print(f"[dfine] {out.name} already done")
        (out / "DONE.json").write_text(json.dumps({"best": str(dfine_best(out)), "budget": budget, "seed": seed}))
        return out
    mcfg = write_dfine_configs(cfg, budget, seed, out)
    cmd = [sys.executable, "train.py", "-c", str(mcfg), f"--seed={seed}"]
    if cfg["dfine"].get("use_amp", True):
        cmd.append("--use-amp")
    if device:
        cmd += ["-d", device]
    if (out / "last.pth").exists():
        cmd += ["-r", str(out / "last.pth")]
    else:
        w = Path(str(cfg["paths"].get("dfine_weights", "")))
        if w.is_file():
            cmd += ["-t", str(w)]
        else:
            print(f"[dfine] WARNING: Objects365 weights {w} not found, training from the ImageNet backbone only")
    print("[dfine] " + " ".join(cmd))
    subprocess.run(cmd, cwd=repo, check=True)
    (out / "DONE.json").write_text(json.dumps({"best": str(dfine_best(out)), "budget": budget, "seed": seed}))
    return out


def dfine_model_config(cfg: dict, budget) -> Path:
    repo = p(cfg, "dfine_repo")
    return repo / "configs" / "dfine" / "custom" / f"dfine_hgnetv2_s_bdd_{budget_tag(budget)}.yml"


def parse_run(name: str) -> dict:
    m = re.match(r"(?P<method>.+)_night(?P<budget>\d{3})_s(?P<seed>\d+)$", name)
    return {"method": m["method"], "budget": int(m["budget"]), "seed": int(m["seed"])} if m else {}
