"""Custom Ultralytics trainer for stages 2, 4, 6 and 7."""
from __future__ import annotations

import json
from copy import copy, deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

import ultralytics.data.build as ul_build
from ultralytics.data.augment import RandomHSV
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.distill_model import FeatureHook
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model

from .data import decode_depth, depth_path, norm_key
from .losses import NightLoss
from .night_sim import simulate_night
from .photometric import darken
from .visibility import box_in_sim, box_visibility


class PairedHSV(RandomHSV):
    """Same random HSV gains on the day and the night triplet of a 7-channel image."""

    def apply_image(self, labels, params=None):
        img = labels["img"]
        if img.shape[-1] == 3:
            return super().apply_image(labels, params) if params is not None else super().apply_image(labels)
        if not (self.hgain or self.sgain or self.vgain):
            return labels
        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain]
        x = np.arange(0, 256, dtype=r.dtype)
        lut = np.stack(((x + r[0] * 180) % 180, np.clip(x * (r[1] + 1), 0, 255), np.clip(x * (r[2] + 1), 0, 255)),
                       -1).astype(np.uint8)
        lut[0, 1] = 0
        lut = lut.reshape(1, 256, 3)
        for a in (0, 3):
            part = np.ascontiguousarray(img[..., a:a + 3])
            hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
            img[..., a:a + 3] = cv2.cvtColor(cv2.LUT(hsv, lut), cv2.COLOR_HSV2BGR)
        labels["img"] = img
        return labels

    def __call__(self, labels):
        return self.apply_image(labels)


class NightDataset(YOLODataset):
    """YOLODataset that emits day/night pairs as 7-channel images (see module docstring)."""

    _pending_ncfg: dict = {}

    def __init__(self, *args, **kwargs):
        self.ncfg = dict(type(self)._pending_ncfg)
        self.day_keys = set(self.ncfg.get("day_keys", ()))
        self._caching = False
        self.extra_idx = set()
        super().__init__(*args, **kwargs)

    def get_labels(self):
        """Fixed-subset modes (ncfg 'fixed', training only; methods sim_add, baseline_sub, baseline_ho, sim_ho)."""
        labels = super().get_labels()
        nc = self.ncfg
        if not nc.get("fixed") or not self.augment:
            return labels
        seed = int(nc.get("add_seed", 0))
        day = [k for k, lb in enumerate(labels) if norm_key(lb["im_file"]) in self.day_keys]
        rest = [k for k, lb in enumerate(labels) if norm_key(lb["im_file"]) not in self.day_keys]
        nk = float(nc.get("night_keep", 1.0))
        if nk < 1:
            rest = sorted(np.random.default_rng(seed + 1).choice(rest, int(round(nk * len(rest))), replace=False))
        ph = float(nc.get("p_holdout", 0.0))
        held = set(np.random.default_rng(seed + 2).choice(day, int(round(ph * len(day))), replace=False)) if ph > 0 else set()
        real_day = [k for k in day if k not in held]
        pa = float(nc.get("p_add", 0.0))
        add = sorted(np.random.default_rng(seed).choice(real_day, int(round(pa * len(real_day))), replace=False)) \
            if pa > 0 else []
        sim_src = (sorted(held) if nc.get("holdout_use") == "sim" else []) + list(add)
        real = sorted(real_day + list(rest))
        out = [labels[k] for k in real] + [deepcopy(labels[k]) for k in sim_src]
        self.im_files = [lb["im_file"] for lb in out]
        self.extra_idx = set(range(len(real), len(out)))
        LOGGER.info(f"{self.prefix}fixed subsets: real day {len(real_day)}/{len(day)}, real night "
                    f"{len(rest)} (night_keep {nk:g}), held-out day {len(held)} -> "
                    f"{'sim only' if nc.get('holdout_use') == 'sim' else 'unused'}, +{len(add)} sim copies; "
                    f"{len(real)} real + {len(sim_src)} simulated = {len(out)} training images")
        return out

    def cache_images(self):
        self._caching = True
        try:
            super().cache_images()
        finally:
            self._caching = False

    def load_image(self, i, *args, **kwargs):
        im, hw0, hw = super().load_image(i, *args, **kwargs)
        if self._caching or not self.augment:
            return im, hw0, hw
        return self._make_pair(i, im), hw0, hw

    def _make_pair(self, i, im):
        nc = self.ncfg
        rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        night, flag = im, 0
        if nc.get("fixed"):
            make_night = i in self.extra_idx
        else:
            make_night = norm_key(self.im_files[i]) in self.day_keys and rng.random() < float(nc["p_night"])
        if make_night:
            if nc["mode"] == "darken":
                night, flag = darken(im, nc["darken"], rng), 255
            elif nc["mode"] == "sim":
                dp = depth_path(Path(nc["depth_dir"]), self.im_files[i])
                code = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
                if code is not None:
                    depth = decode_depth(code, nc["d_min"], nc["d_max"])
                    h, w = im.shape[:2]
                    lab = self.labels[i]
                    cls = lab["cls"].reshape(-1).astype(int)
                    b = lab["bboxes"].reshape(-1, 4).astype(np.float32)
                    if lab.get("normalized", True):
                        b = b * np.array([w, h, w, h], np.float32)
                    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) if len(b) else b
                    night, flag = simulate_night(im, depth, nc["sim"], rng, cls, xyxy), 255
                else:
                    self._warn_missing_depth(dp)
        f = np.full(im.shape[:2] + (1,), flag, np.uint8)
        return np.concatenate([im, night, f], -1)

    def _warn_missing_depth(self, dp):
        n = getattr(self, "_n_missing", 0) + 1
        self._n_missing = n
        if n <= 3 or n in (10, 100, 1000):
            LOGGER.warning(f"no depth map {dp} (missing so far: {n}); that image is used as a plain day image")

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if self.augment:
            for k, tr in enumerate(t.transforms):
                if isinstance(tr, RandomHSV) and not isinstance(tr, PairedHSV):
                    t.transforms[k] = PairedHSV(hgain=tr.hgain, sgain=tr.sgain, vgain=tr.vgain)
        return t


class NightTrainer(DetectionTrainer):
    """DetectionTrainer + night augmentation, day-teacher FPN distillation and visibility-aware targets."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, ncfg: dict | None = None):
        self.ncfg = ncfg or {"mode": "none"}
        self.teacher = None
        self._sfeats, self._tfeats, self._hooks = {}, {}, []
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train" or self.ncfg.get("mode", "none") == "none":
            return super().build_dataset(img_path, mode, batch)
        NightDataset._pending_ncfg = self.ncfg
        orig = ul_build.YOLODataset
        ul_build.YOLODataset = NightDataset
        try:
            return super().build_dataset(img_path, mode, batch)
        finally:
            ul_build.YOLODataset = orig

    def _setup_train(self):
        super()._setup_train()
        m = unwrap_model(self.model)
        if getattr(m.model[-1], "one2one_cv2", None) is None:
            raise NotImplementedError("NightTrainer expects an end-to-end YOLO26 head")
        layers = list(m.model[-1].f)
        for h in self._hooks:
            h.remove()
        self._hooks = []
        kd = bool(self.ncfg.get("kd"))
        if kd:
            for li, l in enumerate(layers):
                self._hooks.append(m.model[l].register_forward_hook(FeatureHook(self._sfeats, li)))
            t, _ = load_checkpoint(self.ncfg["teacher"], device=self.device)
            t = t.float().to(self.device).eval()
            for prm in t.parameters():
                prm.requires_grad_(False)
            tl = list(t.model[-1].f)
            for li, l in enumerate(tl):
                t.model[l].register_forward_hook(FeatureHook(self._tfeats, li))
            self.teacher = t
            with torch.no_grad():
                x = torch.zeros(1, 3, 64, 64, device=self.device)
                self._tfeats.clear()
                t(x)
                tch = [self._tfeats[i].shape[1] for i in range(len(tl))]
                sch = [m.model[l].cv2.conv.out_channels if hasattr(m.model[l], "cv2") else None for l in layers]
            LOGGER.info(f"distillation: teacher {self.ncfg['teacher']} FPN channels {tch}, lambda={self.ncfg['lam']}")
            if any(s is not None and s != c for s, c in zip(sch, tch)):
                raise ValueError(f"teacher FPN channels {tch} != student {sch}; use the same YOLO26 size")
        old = getattr(m, "criterion", None)
        crit = NightLoss(m, self._sfeats, float(self.ncfg.get("lam", 0.0)) if kd else 0.0,
                         float(self.ncfg.get("bg_weight", 0.1)))
        if old is not None and hasattr(old, "updates"):
            crit.updates, crit.o2m, crit.o2o = old.updates, old.o2m, old.o2o
        m.criterion = crit
        if RANK in {-1, 0}:
            nc = {k: v for k, v in self.ncfg.items() if k not in ("day_keys", "night_keys")}
            nc["n_day_keys"] = len(self.ncfg.get("day_keys", ()))
            (Path(self.save_dir) / "night_cfg.json").write_text(json.dumps(nc, indent=2, default=str))

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        img = batch["img"]
        if img.shape[1] != 7:
            return batch
        day = img[:, [2, 1, 0]].contiguous()
        night = img[:, [5, 4, 3]].contiguous()
        flag = (img[:, 6:7] > 0.5).float()
        batch["img"] = night
        bidx, bb = batch["batch_idx"], batch["bboxes"]
        n = bb.shape[0]
        w = torch.ones(n, device=bb.device)
        ign = torch.zeros(n, dtype=torch.bool, device=bb.device)
        if self.ncfg.get("vis") and n:
            insim = box_in_sim(flag, bidx, bb)
            v = box_visibility(night, bidx, bb, self.ncfg["visibility"])
            w = torch.where(insim, v, torch.ones_like(v))
            ign = w < float(self.ncfg["visibility"]["ignore_below"])
            self._vis_stats = (int(insim.sum()), int(ign.sum()))
        keep = ~ign
        info = {"ign_bboxes": bb[ign], "ign_batch_idx": bidx[ign], "ign_weights": w[ign], "weights": w[keep]}
        if ign.any():
            batch["ign_bboxes"], batch["ign_batch_idx"] = bb[ign], bidx[ign]
            batch["bboxes"], batch["cls"], batch["batch_idx"] = bb[keep], batch["cls"][keep], bidx[keep]
        if self.teacher is not None and flag.any():
            self._tfeats.clear()
            with torch.no_grad():
                self.teacher(day)
            info.update(teacher=[self._tfeats[i].detach() for i in sorted(self._tfeats)], flag=flag,
                        img_hw=tuple(night.shape[2:]))
            batch["_kd"] = info
        return batch

    def plot_training_samples(self, batch, ni):
        b = {k: v for k, v in batch.items() if not k.startswith("_") and not k.startswith("ign_")}
        super().plot_training_samples(b, ni)


def run_training(overrides: dict, ncfg: dict, resume: str | None = None):
    """Train (or resume) one YOLO run. Returns the trainer."""
    if resume:
        overrides = {"resume": resume, **({"workers": overrides["workers"]} if "workers" in overrides else {})}
    tr = NightTrainer(overrides=copy(overrides), ncfg=ncfg)
    tr.train()
    return tr
