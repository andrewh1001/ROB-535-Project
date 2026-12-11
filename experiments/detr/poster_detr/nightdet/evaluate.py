"""Stage 9: evaluation.

For one run (YOLO, RF-DETR or D-FINE) this computes, with pycocotools on original-resolution boxes:
  night  : AP50-95, AP50, AP75, AP_small/medium/large, per-class AP     (BDD100K official val, night)
  day    : the same on the day test images (to check day AP does not drop)
  bright : night AP50-95 per image-brightness bin (mean sRGB luma)
  glare  : false positives at conf >= glare_fp_conf whose box lies mostly on saturated glare (headlights, lamps)
  fps    : per-image latency at batch 1 (forward only and end-to-end on a decoded image)
Predictions are cached per set (eval/preds_<set>.json), so re-running only recomputes metrics.
"""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import p
from .data import CLASSES, norm_key, read_list, read_yolo_labels

SETS = ["night", "day", "bright", "glare", "fps"]


# ------------------------------------------------------------------------------------------------ ground truth
def build_gt(images: list[str]) -> dict:
    """COCO GT from YOLO labels (same boxes as the bdd_yolo COCO export). Category id = YOLO class + 1."""
    imgs, anns = [], []
    for i, f in enumerate(images, 1):
        with Image.open(f) as im:
            w, h = im.size
        imgs.append({"id": i, "file_name": f, "width": w, "height": h})
        cls, bx = read_yolo_labels(f, w, h)
        for c, (x1, y1, x2, y2) in zip(cls, bx):
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c) + 1,
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0})
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(CLASSES)]
    return {"images": imgs, "annotations": anns, "categories": cats}


def cached_gt(cfg: dict, name: str) -> dict:
    cache = p(cfg, "runs") / "_eval_cache" / f"gt_{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    lst = {"night": "test_night", "day": "test_day", "all": "test"}[name]
    gt = build_gt(read_list(p(cfg, "bdd_yolo") / "lists" / f"{lst}.txt"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(gt))
    return gt


def _coco(gt: dict):
    from pycocotools.coco import COCO
    c = COCO()
    c.dataset = gt
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def coco_metrics(gt: dict, dets: list[dict], img_ids=None, cat_ids=None, per_class=True) -> dict:
    from pycocotools.cocoeval import COCOeval
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    if not dets:
        return {k: 0.0 for k in keys}
    cg = _coco(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        cd = cg.loadRes([d for d in dets if img_ids is None or d["image_id"] in set(img_ids)] or dets[:1])
        E = COCOeval(cg, cd, "bbox")
        if img_ids is not None:
            E.params.imgIds = sorted(img_ids)
        if cat_ids is not None:
            E.params.catIds = sorted(cat_ids)
        E.evaluate()
        E.accumulate()
        E.summarize()
    out = {k: float(v) * 100 for k, v in zip(keys, E.stats[:6])}
    if per_class:
        prec = E.eval["precision"]  # T,R,K,A,M
        for k, cid in enumerate(E.params.catIds):
            pk = prec[:, :, k, 0, -1]
            name = next(c["name"] for c in gt["categories"] if c["id"] == cid)
            out[f"AP_{name.replace(' ', '_')}"] = float(pk[pk > -1].mean() * 100) if (pk > -1).any() else float("nan")
    return out


# ------------------------------------------------------------------------------------------------ predictors
class YoloPredictor:
    family = "yolo"

    def __init__(self, weights: Path, cfg: dict, device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        e = cfg["eval"]
        self.kw = dict(imgsz=int(e["imgsz"]), conf=float(e["conf"]), max_det=int(e["max_det"]),
                       batch=int(e["batch"]), verbose=False,
                       device=device if device is not None else cfg["train"]["device"])
        self.kw["half"] = str(self.kw["device"]) != "cpu"
        self.speed = []

    def predict(self, images: list[str]):
        chunk = max(1, int(self.kw["batch"]))
        for i in range(0, len(images), chunk):
            for r in self.model.predict(source=images[i:i + chunk], stream=True, **self.kw):
                self.speed.append(r.speed)
                b = r.boxes
                yield r.path, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int) + 1

    def predict_array(self, im_bgr):
        return self.model.predict(source=im_bgr, **{**self.kw, "batch": 1})

    def forward_latency(self, cfg, runs):
        net = self.model.model
        dev = torch.device("cuda:0" if torch.cuda.is_available() and str(self.kw["device"]) != "cpu" else "cpu")
        net = net.to(dev).eval()
        half = dev.type == "cuda"
        if half:
            net = net.half()
        s = int(cfg["eval"]["fps_imgsz"])
        x = torch.zeros(1, 3, int(np.ceil(s * 720 / 1280 / 32) * 32), s, device=dev, dtype=torch.half if half else torch.float)
        return _time(lambda: net(x), runs, dev)


class RFDETRPredictor:
    family = "rfdetr"

    def __init__(self, ckpt: Path, cfg: dict, device=None, class_offset=1):
        from rfdetr import RFDETRNano
        kw = {"pretrain_weights": str(ckpt), "resolution": int(cfg["rfdetr"]["resolution"])}
        if device is not None:
            kw["device"] = device
        self.model = RFDETRNano(**kw)
        self.conf = float(cfg["eval"]["conf"])
        self.class_offset = class_offset

    def predict(self, images: list[str]):
        for f in images:
            im = Image.open(f).convert("RGB")
            d = self.model.predict(im, threshold=self.conf)
            yield f, np.asarray(d.xyxy), np.asarray(d.confidence), np.asarray(d.class_id).astype(int) + self.class_offset

    def predict_array(self, im_bgr):
        return self.model.predict(Image.fromarray(im_bgr[..., ::-1]), threshold=self.conf)

    forward_latency = None


class DFinePredictor:
    family = "dfine"

    def __init__(self, ckpt: Path, model_cfg: Path, repo: Path, cfg: dict, device=None):
        import sys
        import torchvision.transforms as T
        sys.path.insert(0, str(repo))
        from src.core import YAMLConfig  # noqa: E402  (D-FINE repo)
        c = YAMLConfig(str(model_cfg), resume=str(ckpt))
        if "HGNetv2" in c.yaml_cfg:
            c.yaml_cfg["HGNetv2"]["pretrained"] = False
        ck = torch.load(str(ckpt), map_location="cpu")
        state = ck["ema"]["module"] if "ema" in ck else ck["model"]
        c.model.load_state_dict(state)
        self.dev = torch.device(device if device not in (None, 0, "0") else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model = c.model.deploy().to(self.dev).eval()
        self.post = c.postprocessor.deploy()
        self.tf = T.Compose([T.Resize((640, 640)), T.ToTensor()])
        self.conf = float(cfg["eval"]["conf"])

    @torch.no_grad()
    def _run(self, im: Image.Image):
        w, h = im.size
        x = self.tf(im)[None].to(self.dev)
        labels, boxes, scores = self.post(self.model(x), torch.tensor([[w, h]], device=self.dev))
        k = scores[0] >= self.conf
        return boxes[0][k].cpu().numpy(), scores[0][k].cpu().numpy(), labels[0][k].cpu().numpy().astype(int)

    def predict(self, images):
        for f in images:
            b, s, l = self._run(Image.open(f).convert("RGB"))
            yield f, b, s, l          # remap_mscoco_category False -> labels are the category ids (1..10)

    def predict_array(self, im_bgr):
        return self._run(Image.fromarray(im_bgr[..., ::-1]))

    def forward_latency(self, cfg, runs):
        x = torch.zeros(1, 3, 640, 640, device=self.dev)
        with torch.no_grad():
            return _time(lambda: self.model(x), runs, self.dev)


def _time(fn, runs, dev):
    with torch.no_grad():
        for _ in range(min(20, runs)):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / runs * 1000
    return {"forward_ms": ms, "forward_fps": 1000 / ms}


def run_predictions(pred, gt: dict) -> list[dict]:
    ids = {norm_key(im["file_name"]): im["id"] for im in gt["images"]}
    files = [im["file_name"] for im in gt["images"]]
    dets = []
    for path, xyxy, conf, cat in pred.predict(files):
        iid = ids.get(norm_key(path))
        if iid is None:
            continue
        for (x1, y1, x2, y2), s, c in zip(xyxy, conf, cat):
            dets.append({"image_id": iid, "category_id": int(c), "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "score": float(s)})
    return dets


# ------------------------------------------------------------------------------------------------ extra metrics
def image_brightness(cfg: dict, gt: dict, name: str) -> dict[int, float]:
    cache = p(cfg, "runs") / "_eval_cache" / f"brightness_{name}.json"
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    out = {}
    for im in gt["images"]:
        a = cv2.imread(im["file_name"], cv2.IMREAD_REDUCED_COLOR_4)
        if a is None:
            continue
        out[im["id"]] = float((a[..., 0] * 0.0722 + a[..., 1] * 0.7152 + a[..., 2] * 0.2126).mean() / 255)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def ap_by_brightness(cfg, gt, dets, name) -> dict:
    br = image_brightness(cfg, gt, name)
    edges = cfg["eval"]["brightness_bins"]
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        ids = [i for i, v in br.items() if lo <= v < hi]
        key = f"bright_{lo:.2f}-{min(hi, 1):.2f}"
        out[key + "_n"] = len(ids)
        has_gt = {a["image_id"] for a in gt["annotations"]} & set(ids)
        out[key + "_AP"] = coco_metrics(gt, dets, img_ids=ids, per_class=False)["AP"] if has_gt else float("nan")
    return out


def _iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def glare_mask(im_bgr: np.ndarray, e: dict) -> np.ndarray:
    H, W = im_bgr.shape[:2]
    s = W / 1280
    y = (im_bgr[..., 0] * 0.0722 + im_bgr[..., 1] * 0.7152 + im_bgr[..., 2] * 0.2126) / 255
    y = cv2.blur(y.astype(np.float32), (5, 5))
    m = (y > float(e["glare_luma"])).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= float(e["glare_min_area"]) * s * s
    m = keep[lab]
    k = max(1, int(round(float(e["glare_dilate"]) * s)))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0


def glare_false_positives(cfg, gt, dets) -> dict:
    e = cfg["eval"]
    thr = float(e["glare_fp_conf"])
    by_img_d, by_img_g = {}, {}
    for d in dets:
        if d["score"] >= thr:
            by_img_d.setdefault(d["image_id"], []).append(d)
    for a in gt["annotations"]:
        by_img_g.setdefault(a["image_id"], []).append(a)
    n_fp = n_gfp = n_det = 0
    glare_frac = []
    for im in gt["images"]:
        ds = sorted(by_img_d.get(im["id"], []), key=lambda d: -d["score"])
        if not ds:
            continue
        img = cv2.imread(im["file_name"])
        if img is None:
            continue
        g = glare_mask(img, e)
        glare_frac.append(float(g.mean()))
        gts = by_img_g.get(im["id"], [])
        gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in gts]
                      ).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in gts])
        used = np.zeros(len(gts), bool)
        for d in ds:
            n_det += 1
            b = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]]])
            tp = False
            if len(gts):
                iou = _iou(b, gb)[0]
                iou[(gc != d["category_id"]) | used] = 0
                j = int(iou.argmax())
                if iou[j] >= 0.5:
                    used[j] = tp = True
            if tp:
                continue
            n_fp += 1
            x1, y1, x2, y2 = [int(round(v)) for v in b[0]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(g.shape[1], max(x2, x1 + 1)), min(g.shape[0], max(y2, y1 + 1))
            if g[y1:y2, x1:x2].mean() >= float(e["glare_overlap"]):
                n_gfp += 1
    n = len(gt["images"])
    return {"glare_fp": n_gfp, "fp": n_fp, "dets": n_det, "glare_fp_per_img": n_gfp / max(n, 1),
            "fp_per_img": n_fp / max(n, 1), "glare_fp_frac": n_gfp / max(n_fp, 1),
            "glare_area_frac": float(np.mean(glare_frac)) if glare_frac else 0.0}


# ------------------------------------------------------------------------------------------------ run-level
def find_run(cfg: dict, name: str):
    """-> (family, run_dir, weights)."""
    runs = p(cfg, "runs")
    if name.startswith("rfdetr_nano_"):
        from .baselines import rfdetr_best
        d = runs / "rfdetr" / name
        return "rfdetr", d, rfdetr_best(d)
    if name.startswith("dfine_s_"):
        from .baselines import dfine_best
        d = runs / "dfine" / name
        return "dfine", d, dfine_best(d)
    d = runs / "yolo" / name
    return "yolo", d, d / "weights" / "best.pt"


def make_predictor(cfg, name, device=None):
    fam, d, w = find_run(cfg, name)
    if w is None or not Path(w).exists():
        raise FileNotFoundError(f"no trained weights for {name} in {d}")
    if fam == "yolo":
        return YoloPredictor(w, cfg, device), d
    if fam == "rfdetr":
        return RFDETRPredictor(w, cfg, device, class_offset=int(cfg["rfdetr"].get("class_offset", 1))), d
    from .baselines import dfine_model_config, parse_run
    return DFinePredictor(w, dfine_model_config(cfg, parse_run(name)["budget"]), p(cfg, "dfine_repo"), cfg, device), d


def evaluate_run(cfg: dict, name: str, sets=None, device=None, force=False, limit=None) -> dict:
    sets = sets or SETS
    pred, rd = make_predictor(cfg, name, device)
    ed = rd / "eval"
    ed.mkdir(parents=True, exist_ok=True)
    mpath = ed / "metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() and not force else {}
    metrics.update({"run": name, "family": pred.family})

    def preds_for(set_name):
        gt = cached_gt(cfg, set_name)
        if limit:
            gt = dict(gt, images=gt["images"][:limit])
            keep = {im["id"] for im in gt["images"]}
            gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
        f = ed / f"preds_{set_name}.json"
        if f.exists() and not force:
            return gt, json.loads(f.read_text())
        t = time.time()
        dets = run_predictions(pred, gt)
        f.write_text(json.dumps(dets))
        print(f"[eval] {name}: {len(dets)} detections on {len(gt['images'])} {set_name} images in {time.time() - t:.0f}s")
        return gt, dets

    if {"night", "bright", "glare"} & set(sets):
        gt, dets = preds_for("night")
        if "night" in sets:
            metrics.update({f"night_{k}": v for k, v in coco_metrics(gt, dets).items()})
        if "bright" in sets:
            metrics.update({f"night_{k}": v for k, v in ap_by_brightness(cfg, gt, dets, "night").items()})
        if "glare" in sets:
            metrics.update({f"night_{k}": v for k, v in glare_false_positives(cfg, gt, dets).items()})
    if "day" in sets:
        gt, dets = preds_for("day")
        metrics.update({f"day_{k}": v for k, v in coco_metrics(gt, dets).items()})
    if "night_AP" in metrics and "day_AP" in metrics:          # Q1: the day-night gap
        metrics["day_night_gap_AP"] = metrics["day_AP"] - metrics["night_AP"]
        metrics["night_day_ratio"] = metrics["night_AP"] / metrics["day_AP"] if metrics["day_AP"] > 0 else float("nan")
    if "fps" in sets:
        runs = int(cfg["eval"]["fps_runs"])
        if getattr(pred, "forward_latency", None):
            metrics.update(pred.forward_latency(cfg, runs))
        im = np.full((720, 1280, 3), 60, np.uint8)
        for _ in range(5):
            pred.predict_array(im)
        t = time.perf_counter()
        n = max(10, runs // 4)
        for _ in range(n):
            pred.predict_array(im)
        metrics["e2e_ms"] = (time.perf_counter() - t) / n * 1000
        metrics["e2e_fps"] = 1000 / metrics["e2e_ms"]
        metrics["fps_device"] = "cuda" if torch.cuda.is_available() and str(device or cfg["train"]["device"]) != "cpu" else "cpu"
    mpath.write_text(json.dumps(metrics, indent=2))
    print(f"[eval] {name}: " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.items()
                                          if isinstance(v, float) and k in ("night_AP", "night_AP50", "night_APs", "day_AP",
                                                                            "day_night_gap_AP", "night_glare_fp_per_img", "e2e_fps")))
    return metrics


def all_run_names(cfg) -> list[str]:
    runs = p(cfg, "runs")
    out = []
    for fam in ("yolo", "rfdetr", "dfine"):
        d = runs / fam
        if d.exists():
            out += sorted(x.name for x in d.iterdir() if (x / "DONE.json").exists())
    return out
