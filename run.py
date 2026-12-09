#!/usr/bin/env python3
"""Single driver for the night-detection pipeline. Run `python run.py -h` for the stages.

  python run.py check                                   # paths, data, depth cache coverage, GPU
  python run.py depth                                   # stage 3: Depth Anything V2 cache over day train images
  python run.py realism --n 12                          # stage 4: realism dump (needs some depth maps)
  python run.py teacher                                 # stage 5: day teacher = baseline at 0% night labels, seed 0
  python run.py train --method sim_kd_vis --budget 10 --seed 0     # one YOLO run (resumes automatically)
  python run.py rfdetr --budget 10 --seed 0             # stage 1: RF-DETR Nano baseline
  python run.py dfine  --budget 10 --seed 0             # stage 1: D-FINE-S baseline
  python run.py grid --eval                             # stage 8: the full ablation grid (resumable)
  python run.py eval --all                              # stage 9: metrics for every finished run
  python run.py aggregate                               # seed aggregation -> runs/results/summary.md
Common options: --config path.yaml, --set key.sub=value [key=value ...], --device cpu|0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nightdet.config import DEFAULT_CONFIG, load_config, p  # noqa: E402


def cmd_check(cfg, a):
    import torch
    from nightdet.data import data_yaml, depth_path, images_by
    ok = True
    bdd = p(cfg, "bdd_yolo")
    for b in cfg["grid"]["budgets"]:
        f = data_yaml(bdd, b)
        print(f"  {'ok ' if f.exists() else 'MISSING'} {f}")
        ok &= f.exists()
    meta = bdd / "meta.csv"
    print(f"  {'ok ' if meta.exists() else 'MISSING'} {meta}")
    if meta.exists():
        days = images_by(bdd, "train", "daytime")
        dd = p(cfg, "depth_cache")
        have = sum(depth_path(dd, f).exists() for f in days)
        print(f"  depth cache: {have}/{len(days)} day train images have a depth map in {dd}")
        print(f"  night train: {len(images_by(bdd, 'train', 'night'))}, test night: {len(images_by(bdd, 'test', 'night'))}, "
              f"test day: {len(images_by(bdd, 'test', 'daytime'))}")
    print(f"  torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)"
             if torch.cuda.is_available() else ""))
    try:
        import ultralytics
        print(f"  ultralytics {ultralytics.__version__} (pipeline written against 8.4.215)")
    except ImportError:
        print("  ultralytics NOT installed")
        ok = False
    for d in ("dfine_repo",):
        print(f"  {'ok ' if p(cfg, d).exists() else 'not found (only needed for that stage)'} {d}: {p(cfg, d)}")
    print("RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_depth(cfg, a):
    from nightdet.depth_cache import build_depth_cache
    build_depth_cache(cfg, limit=a.limit, device=None if a.device is None else ("cpu" if a.device == "cpu" else f"cuda:{a.device}"))


def cmd_realism(cfg, a):
    from nightdet.realism import realism_dump
    realism_dump(cfg, n=a.n, seed=a.seed)


def cmd_train(cfg, a):
    from nightdet.runner import train_yolo
    train_yolo(cfg, a.method, a.budget, a.seed)


def cmd_teacher(cfg, a):
    from nightdet.runner import train_yolo
    rd = train_yolo(cfg, "baseline", 0, 0)
    print(f"teacher: {rd / 'weights' / 'best.pt'}")


def cmd_objstats(cfg, a):
    from nightdet.object_stats import object_stats
    object_stats(cfg, n=a.n, seed=a.seed)


def cmd_rfdetr(cfg, a):
    from nightdet.baselines import train_rfdetr
    train_rfdetr(cfg, a.budget, a.seed, device=None if a.device is None else ("cpu" if a.device == "cpu" else "cuda"),
                 night=a.night)


def cmd_dfine(cfg, a):
    from nightdet.baselines import train_dfine
    train_dfine(cfg, a.budget, a.seed, device=None if a.device is None else ("cpu" if a.device == "cpu" else "cuda"))


def cmd_grid(cfg, a):
    from nightdet.runner import run_grid
    sets = list(a.set or [])
    if a.device is not None:
        sets.append(f"train.device={a.device}")
        if a.device == "cpu":
            sets.append("train.amp=false")
    run_grid(cfg, cfg["_config_path"], sets, methods=a.methods, budgets=a.budgets, seeds=a.seeds,
             with_detr=bool(cfg["grid"].get("with_detr", True)) and not a.no_detr, do_eval=a.eval, dry_run=a.dry_run, eval_sets=a.sets)


def cmd_eval(cfg, a):
    from nightdet.evaluate import all_run_names, evaluate_run
    names = all_run_names(cfg) if a.all else [a.run]
    for n in names:
        evaluate_run(cfg, n, sets=a.sets, device=a.device, force=a.force, limit=a.limit)


def cmd_aggregate(cfg, a):
    from nightdet.aggregate import aggregate
    aggregate(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=str(DEFAULT_CONFIG))
    common.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.imgsz=640 distill.lam=4")
    common.add_argument("--device", default=None, help="cpu or a CUDA index (overrides train.device)")
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("check", parents=[common])
    s = sub.add_parser("depth", parents=[common]); s.add_argument("--limit", type=int)
    s = sub.add_parser("realism", parents=[common]); s.add_argument("--n", type=int, default=12); s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("objstats", parents=[common]); s.add_argument("--n", type=int, default=300); s.add_argument("--seed", type=int, default=0)
    sub.add_parser("teacher", parents=[common])
    for name in ("train", "rfdetr", "dfine"):
        s = sub.add_parser(name, parents=[common])
        s.add_argument("--budget", type=int, required=True, help="night-label budget in percent: 0, 10 or 100")
        s.add_argument("--seed", type=int, default=0)
        if name == "rfdetr":
            s.add_argument("--night", default="none", choices=["none", "darken", "sim"],
                           help="turn train day images into darkened / simulated night (calibrated config, aug.p_night)")
        if name == "train":
            from nightdet.runner import METHODS
            s.add_argument("--method", required=True, choices=list(METHODS))
    s = sub.add_parser("grid", parents=[common])
    s.add_argument("--methods", nargs="*"); s.add_argument("--budgets", nargs="*", type=int)
    s.add_argument("--seeds", nargs="*", type=int)
    s.add_argument("--no-detr", action="store_true", help="skip the RF-DETR Nano / D-FINE-S baselines")
    s.add_argument("--eval", action="store_true", help="evaluate each run right after it finishes")
    s.add_argument("--sets", type=lambda x: x.split(","), default=None)
    s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("eval", parents=[common])
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run name, e.g. sim_kd_vis_night010_s0 or rfdetr_nano_night010_s0")
    g.add_argument("--all", action="store_true")
    s.add_argument("--sets", type=lambda x: x.split(","), default=None, help="night,day,bright,glare,fps")
    s.add_argument("--force", action="store_true", help="recompute cached predictions")
    s.add_argument("--limit", type=int, help="only the first N images per set (quick check)")
    sub.add_parser("aggregate", parents=[common])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.device is not None:
        cfg["train"]["device"] = a.device
        if a.device == "cpu":
            cfg["train"]["amp"] = False
    fn = {"check": cmd_check, "depth": cmd_depth, "realism": cmd_realism, "teacher": cmd_teacher, "train": cmd_train,
          "rfdetr": cmd_rfdetr, "objstats": cmd_objstats, "dfine": cmd_dfine, "grid": cmd_grid, "eval": cmd_eval,
          "aggregate": cmd_aggregate}[a.stage]
    return fn(cfg, a) or 0


if __name__ == "__main__":
    sys.exit(main())
