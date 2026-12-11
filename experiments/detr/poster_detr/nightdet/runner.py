"""Stage 5 (teacher), YOLO training per method, and stage 8: the ablation grid.

Methods are added one at a time (Q2/Q3: which components help, and how that depends on the night-label budget):
    baseline     YOLO26-S, stock Ultralytics augmentation (with RF-DETR Nano and D-FINE-S, the Q1 gap baselines)
    darken       + photometric darkening of day images
    sim          depth-aware night simulation instead of darkening
    sim_kd       + day-teacher FPN distillation on simulated pairs
    sim_kd_vis   + visibility-weighted M and ignored invisible boxes   (the full method)
    sim_vis      sim + visibility, no teacher (optional, separates the visibility effect from distillation)
    sim_add      ADDITIVE sim: every real image is kept as is (never swapped); extra simulated-night copies of a fixed
                 aug.p_add share (default 20%) of the day images are appended to the training set (fresh sim each epoch)
Every run lives in <runs>/yolo/<method>_nightXXX_sN and resumes from weights/last.pt if interrupted.
The day teacher is baseline_night000_s0 (trained on day images only).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .config import p
from .data import budget_tag, images_by, make_train_yaml, norm_key

METHODS = {
    "baseline":   dict(mode="none",   kd=False, vis=False),
    "darken":     dict(mode="darken", kd=False, vis=False),
    "sim":        dict(mode="sim",    kd=False, vis=False),
    "sim_kd":     dict(mode="sim",    kd=True,  vis=False),
    "sim_kd_vis": dict(mode="sim",    kd=True,  vis=True),
    "sim_vis":    dict(mode="sim",    kd=False, vis=True),
    "sim_add":    dict(mode="sim",    kd=False, vis=False, add=True),
}
TEACHER_RUN = "baseline_night000_s0"


def yolo_run_dir(cfg, name) -> Path:
    return p(cfg, "runs") / "yolo" / name


def run_name(method, budget, seed) -> str:
    return f"{method}_{budget_tag(budget)}_s{seed}"


def teacher_path(cfg) -> Path:
    t = str(cfg["distill"]["teacher"])
    return yolo_run_dir(cfg, TEACHER_RUN) / "weights" / "best.pt" if t == "auto" else Path(t)


def is_done(run_dir: Path) -> bool:
    return (run_dir / "DONE.json").exists()


def build_ncfg(cfg: dict, method: str) -> dict:
    m = METHODS[method]
    nc = {"mode": m["mode"], "kd": m["kd"], "vis": m["vis"], "method": method}
    if m["mode"] == "none":
        return nc
    bdd = p(cfg, "bdd_yolo")
    nc.update(
        p_night=float(cfg["aug"]["p_night"]), darken=cfg["darken"], sim=cfg["sim"],
        depth_dir=str(p(cfg, "depth_cache")), d_min=float(cfg["depth"]["d_min"]), d_max=float(cfg["depth"]["d_max"]),
        day_keys=[norm_key(f) for f in images_by(bdd, "train", "daytime")],
        visibility=cfg["visibility"],
        p_add=float(cfg["aug"].get("p_add", 0.2)) if m.get("add") else 0.0,
        add_seed=int(cfg["aug"].get("add_seed", 0)),
    )
    if m["kd"]:
        tp = teacher_path(cfg)
        if not tp.exists():
            raise FileNotFoundError(f"teacher {tp} not found: train it first with `python run.py teacher`")
        nc.update(teacher=str(tp), lam=float(cfg["distill"]["lam"]), bg_weight=float(cfg["distill"]["bg_weight"]))
    return nc


def train_overrides(cfg: dict, method: str, budget, seed: int, run_dir: Path) -> dict:
    t = cfg["train"]
    data = make_train_yaml(p(cfg, "bdd_yolo"), budget, t.get("val_list", "val"), run_dir.parent / f"_data_{run_dir.name}.yaml")
    model = t["model"]
    if METHODS[method]["kd"] and cfg["distill"].get("student_init") == "teacher":
        model = str(teacher_path(cfg))
    ov = dict(model=model, data=str(data), imgsz=t["imgsz"], batch=t["batch"], epochs=t["epochs"],
              workers=t["workers"], device=t["device"], amp=t["amp"], cache=t["cache"], close_mosaic=t["close_mosaic"],
              patience=t["patience"], fraction=t["fraction"], save_period=t["save_period"], plots=t["plots"],
              project=str(run_dir.parent), name=run_dir.name, exist_ok=True, seed=int(seed))
    ov.update(t.get("extra") or {})
    return ov


def train_yolo(cfg: dict, method: str, budget, seed: int) -> Path:
    from .trainer import run_training

    name = run_name(method, budget, seed)
    rd = yolo_run_dir(cfg, name)
    if is_done(rd):
        print(f"[train] {name} already done ({rd})")
        return rd
    last = rd / "weights" / "last.pt"
    resume = None
    if last.exists():
        import csv
        n_ep = 0
        if (rd / "results.csv").exists():
            with open(rd / "results.csv") as f:
                n_ep = sum(1 for _ in csv.DictReader(f))
        if n_ep >= int(cfg["train"]["epochs"]) and (rd / "weights" / "best.pt").exists():
            print(f"[train] {name}: all epochs finished, marking done")
        else:
            resume = str(last)
            print(f"[train] {name}: resuming from {last} (epoch {n_ep})")
    t0 = time.time()
    if resume or not last.exists():
        run_training(train_overrides(cfg, method, budget, seed, rd), build_ncfg(cfg, method), resume=resume)
    (rd / "DONE.json").write_text(json.dumps({"method": method, "budget": budget, "seed": seed,
                                              "best": str(rd / "weights" / "best.pt"),
                                              "hours": round((time.time() - t0) / 3600, 3)}))
    return rd


# ------------------------------------------------------------------------------------------------ grid
def grid_jobs(cfg, methods=None, budgets=None, seeds=None, with_detr=False) -> list[tuple]:
    g = cfg["grid"]
    methods = methods or g["methods"]
    budgets = budgets if budgets is not None else g["budgets"]
    seeds = seeds if seeds is not None else g["seeds"]
    jobs = []
    if any(METHODS[m]["kd"] for m in methods if m in METHODS):
        jobs.append(("baseline", 0, 0))                    # the teacher must exist before any KD run
    for s in seeds:
        for b in budgets:
            for m in methods:
                jobs.append((m, b, s))
            if with_detr:
                jobs += [(d, b, s) for d in g.get("extra_baselines", [])]
    seen, out = set(), []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def job_done(cfg, job) -> bool:
    m, b, s = job
    if m.startswith("rfdetr_nano"):
        from .baselines import rfdetr_dirs
        night = m[len("rfdetr_nano_"):] if m != "rfdetr_nano" else "none"
        return (rfdetr_dirs(cfg, b, s, night)[1] / "DONE.json").exists()
    if m == "dfine_s":
        from .baselines import dfine_dirs
        return (dfine_dirs(cfg, b, s)[1] / "DONE.json").exists()
    return is_done(yolo_run_dir(cfg, run_name(m, b, s)))


def run_grid(cfg: dict, config_path: str, sets: list[str], methods=None, budgets=None, seeds=None,
             with_detr=False, do_eval=False, dry_run=False, eval_sets=None) -> None:
    """Runs each job in its own subprocess (frees GPU memory between runs, safe on Windows)."""
    jobs = grid_jobs(cfg, methods, budgets, seeds, with_detr)
    todo = [j for j in jobs if not job_done(cfg, j)]
    print(f"[grid] {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run")
    for j in jobs:
        print(f"   {'done' if j not in todo else 'todo'}  {j[0]:<12} budget {j[1]:>3}%  seed {j[2]}")
    if dry_run:
        return
    base = [sys.executable, str(Path(__file__).resolve().parent.parent / "run.py")]
    extra = ["--config", config_path] + (["--set", *sets] if sets else [])
    for (m, b, s) in jobs:
        if (m, b, s) in todo:
            stage = {"rfdetr_nano": "rfdetr", "dfine_s": "dfine"}.get(m, "train")
            cmd = base + [stage, "--budget", str(b), "--seed", str(s)] + (["--method", m] if stage == "train" else []) + extra
            print("[grid] " + " ".join(cmd))
            subprocess.run(cmd, check=True)
        if do_eval:
            name = run_name(m, b, s) if m in METHODS else f"{'rfdetr_nano' if m == 'rfdetr_nano' else 'dfine_s'}_{budget_tag(b)}_s{s}"
            cmd = base + ["eval", "--run", name] + (["--sets", ",".join(eval_sets)] if eval_sets else []) + extra
            subprocess.run(cmd, check=True)
