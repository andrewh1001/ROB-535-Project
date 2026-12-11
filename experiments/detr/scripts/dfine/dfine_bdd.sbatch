#!/bin/bash -l
#SBATCH --job-name=rob535-dfine-bdd
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=dfine-bdd-%j.log

# sbatch dfine_bdd.sbatch
# sbatch --time=08:00:00 dfine_bdd.sbatch train night000 -t /absolute/weights.pth -u epochs=NUMBER
# sbatch --time=02:00:00 dfine_bdd.sbatch eval night -r /absolute/best_stg1.pth
# train accepts night000, night010, night100. eval accepts day, night, all.
# Additional arguments go to D-FINE's train.py. Resume with the original split,
# model config and training settings, replacing -t with -r /path/to/last.pth.
set -eo pipefail

group19=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/group19
coco="$group19/bdd_yolo/coco"
project="$HOME/rob535-baseline/dfine"
repo="$project/D-FINE"
run_root="$group19/runs_dfine/$USER"
model_config=${DFINE_MODEL_CONFIG:-configs/dfine/custom/dfine_hgnetv2_s_custom.yml}

module load singularity
command -v singularity
singularity --version
cd "$repo"
mounts=(--bind "$group19/data.sqfs:/data:image-src=/" --bind "$coco:$coco:ro" --bind "$project:$project")
if [[ "${1:-first-batch}" != first-batch ]]; then
    mkdir -p "$run_root"
    mounts+=(--bind "$run_root:$run_root")
    # Optional upstream weight downloads run from inside the compute-node container.
    export SINGULARITYENV_http_proxy="${http_proxy:-${HTTP_PROXY:-http://proxy.arc-ts.umich.edu:3128/}}"
    export SINGULARITYENV_https_proxy="${https_proxy:-${HTTPS_PROXY:-$SINGULARITYENV_http_proxy}}"
    export SINGULARITYENV_no_proxy="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,.localdomain,.umich.edu}}"
fi
container_env=(--env "MPLBACKEND=Agg" --env "OMP_NUM_THREADS=2")
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    container_env+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi

singularity exec --cleanenv --nv --pwd "$repo" "${mounts[@]}" "${container_env[@]}" \
    "$group19/apptainer/pytorch.sif" "$project/env/bin/python" -B -E -s -u - \
    "$coco" "$model_config" "$run_root" "$SLURM_JOB_ID" "$@" <<'PY'
import argparse
import json
import math
import os
import random
import shlex
import sys
from itertools import islice
from pathlib import Path

import yaml
from PIL import Image

coco, model_config, run_root = map(Path, sys.argv[1:4])
job_id = sys.argv[4]
mode, *args = sys.argv[5:] or ["first-batch"]
if mode == "first-batch" and not args:
    split = "night000"
elif mode == "train" and args and args[0] in ("night000", "night010", "night100"):
    split = args.pop(0)
elif mode == "eval" and args and args[0] in ("all", "day", "night"):
    split = "eval_test_" + args.pop(0)
else:
    raise SystemExit("Use first-batch, train night000|night010|night100, or eval all|day|night.")

sample = Path("/data/bdd100k/images/100k/train/a302322c-4c6d332a.jpg")
with Image.open(sample) as image:
    image.load()
    print(f"Opened {sample} ({image.width} x {image.height})")


def read_split(name):
    with (coco / f"dfine_{name}.yml").open() as f:
        return yaml.safe_load(f)


def loader_paths(team, key):
    ds = team[key]["dataset"]
    return {field: ds[field] for field in ("img_folder", "ann_file")}


team = read_split(split)
classes = team["num_classes"]
if classes != 11 or team["remap_mscoco_category"] is not False:
    raise SystemExit("Expected Group 19's 11 output indices and remap_mscoco_category: False.")
overrides = {"num_classes": classes, "remap_mscoco_category": False}
for name in ("train_dataloader", "val_dataloader"):
    # Keep the transforms and box conversions from the authors' model config.
    overrides[name] = {"dataset": loader_paths(team, name), "total_batch_size": 2, "num_workers": 2}

if mode == "first-batch":
    import numpy as np
    import torch
    from src.core import YAMLConfig
    from src.solver.det_engine import train_one_epoch

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see the allocated GPU inside the container.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    to_check = [
        ("night000", "train_dataloader"),
        ("night000", "val_dataloader"),
        ("eval_test_day", "val_dataloader"),
        ("eval_test_night", "val_dataloader"),
    ]
    for name, key in to_check:
        paths = loader_paths(team if name == split else read_split(name), key)
        with open(paths["ann_file"]) as f:
            images = json.load(f)["images"]
        if not images:
            raise SystemExit(f"Empty image list: {paths['ann_file']}")
        for i in sorted({0, len(images) // 2, len(images) - 1}):
            path = Path(paths["img_folder"]) / images[i]["file_name"]
            with Image.open(path) as image:
                image.load()
        print(f"OK  {name} {key}: {len(images)} images, sampled JPEGs decoded")
    del images

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    overrides["HGNetv2"] = {"pretrained": False}
    train = overrides["train_dataloader"]
    train.update(num_workers=0, collate_fn={"base_size_repeat": None})
    cfg = YAMLConfig(str(model_config), **overrides)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    for samples, targets in islice(loader, 8):
        labels = torch.cat([target["labels"] for target in targets])
        if labels.numel():
            break
    else:
        raise SystemExit("The sampled training batches contained no labeled boxes.")
    if labels.min().item() < 1 or labels.max().item() >= classes:
        raise SystemExit(f"Unexpected label in training batch: {labels.unique().tolist()}")
    print(f"Training batch: {tuple(samples.shape)}, {labels.numel()} annotated boxes")
    device = torch.device("cuda")
    model = cfg.model.to(device)
    stats = train_one_epoch(
        model, cfg.criterion.to(device), [(samples, targets)], cfg.optimizer, device,
        epoch=0, use_wandb=False, max_norm=0.1,
    )
    if not math.isfinite(stats["loss"]):
        raise SystemExit(f"Non-finite training loss: {stats['loss']}")
    print(f"D-FINE real batch passed | loss={stats['loss']:.4f}")
else:
    from src.core.yaml_utils import merge_dict, parse_cli

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("-r", "--resume")
    options.add_argument("--output-dir", type=Path)
    options.add_argument("-u", "--update", nargs="+")
    opts, trainer_args = options.parse_known_args(args)
    if mode == "eval" and opts.resume is None:
        raise SystemExit("Supply the trained checkpoint to evaluate with -r /path/to/checkpoint.pth.")
    default_run = run_root / f"{split}-{job_id}"
    if mode == "train" and opts.resume and not opts.resume.startswith(("http://", "https://")):
        default_run = Path(opts.resume).resolve().parent
    output = (opts.output_dir or default_run).resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Loading {model_config} with Group 19 {split}. Results: {output}")
    settings = {"__include__": [str(model_config.resolve())], **overrides}
    merge_dict(settings, parse_cli(opts.update))
    config_file = output / f"bdd_{split}_{job_id}.yml"
    with config_file.open("w") as f:
        yaml.safe_dump(settings, f, sort_keys=False)
    command = [
        sys.executable, "-B", "-E", "-s", "-u", "train.py", "-c", str(config_file),
        "--device", "cuda", "--output-dir", str(output), "--seed", "0", *trainer_args,
    ]
    if opts.resume:
        command.extend(["-r", opts.resume])
    if mode == "eval":
        command.append("--test-only")
    print(shlex.join(command), flush=True)
    os.execv(sys.executable, command)
PY
