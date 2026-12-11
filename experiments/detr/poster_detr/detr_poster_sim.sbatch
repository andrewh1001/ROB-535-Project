#!/bin/bash -l
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=detr-poster-%x-%j.log

set -euo pipefail

family=${1:?Pass dfine or rfdetr}
variant=${2:?Pass BASELINE, V2 or ALL}
pipeline=$(realpath "${3:?Pass the directory with the original poster simulator code}")
snapshot=$(realpath -e "${4:?Pass the matching JSON file from presets/}")
case "$family" in dfine|rfdetr) ;; *) echo "Unknown detector: $family" >&2; exit 2 ;; esac
case "$variant" in BASELINE|V2|ALL) ;; *) echo "Unknown variant: $variant" >&2; exit 2 ;; esac
[[ -s "$pipeline/nightdet/night_sim.py" ]] || {
  echo "Missing poster renderer: $pipeline/nightdet/night_sim.py" >&2
  exit 2
}

group19=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/group19
project="$HOME/rob535-baseline/$family"
scratch="$group19/runs_poster_detr/$USER/coco-init/$variant"
out="$scratch/$family"
mkdir -p "$out"
exec 9>"$out/.training.lock"
flock -n 9 || { echo "A job is already using $out" >&2; exit 1; }
module load singularity

# Each repeated submission resumes from this detector and variant's own checkpoint.
export SINGULARITYENV_MPLBACKEND=Agg
export SINGULARITYENV_OMP_NUM_THREADS=1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
tc="$HOME/rob535-baseline/rfdetr/triton-toolchain"
if [[ "$family" == rfdetr && -x "$tc/bin/x86_64-conda-linux-gnu-cc" ]]; then
  export SINGULARITYENV_CC="$tc/bin/x86_64-conda-linux-gnu-cc"
  export SINGULARITYENV_PREPEND_PATH="$tc/bin:$tc/x86_64-conda-linux-gnu/bin"
fi

depth_mount=()
if [[ "$variant" != BASELINE ]]; then
  depth_mount=(--bind "$group19/depth.sqfs:/depth:image-src=/")
fi

singularity exec --cleanenv --nv --pwd "$project" "${depth_mount[@]}" \
  --bind "$group19/data.sqfs:/data:image-src=/" \
  --bind "$group19/bdd_yolo:$group19/bdd_yolo:ro" \
  --bind "$project:$project" --bind "$scratch:$scratch" \
  --bind "$pipeline:$pipeline:ro" --bind "$(dirname "$snapshot"):$(dirname "$snapshot"):ro" \
  "$group19/apptainer/pytorch.sif" "$project/env/bin/python" -B -u - \
  "$family" "$variant" "$pipeline" "$snapshot" "$group19" "$project" "$scratch" "$out" <<'PY'
import json
import os
import random
import runpy
import sys
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

family, variant, pipeline, snapshot, group, project, scratch, out = sys.argv[1:]
sys.path.insert(0, pipeline)
from nightdet.config import load_config
from nightdet.data import decode_depth, depth_path, images_by
from nightdet.night_sim import simulate_night

group, project, scratch, out = map(Path, (group, project, scratch, out))
bdd = group / "bdd_yolo"
coco = bdd / "coco"
cfg = load_config(Path(pipeline) / "container/config_greatlakes.yaml")
saved = json.loads(Path(snapshot).read_text())
simulate = variant != "BASELINE"
expected_mode = "sim" if simulate else "none"
if saved["mode"] != expected_mode or saved.get("kd") or saved.get("vis"):
    raise SystemExit(f"Preset mode does not match {variant}: {snapshot}")
cfg["sim"] = saved["sim"]
cfg["depth"].update(d_min=float(saved["d_min"]), d_max=float(saved["d_max"]))
cfg["paths"].update(bdd_yolo=str(bdd), depth_cache="/depth", runs=str(scratch))
cfg["aug"]["p_night"] = float(saved["p_night"])
cv2.setNumThreads(1)
epoch_target = 20
workers = 6
print(f"{family} {variant}, COCO-init, budget 0, seed 0, {epoch_target} epochs")
print("GPU:", torch.cuda.get_device_name(0))

# Persist the exact effective inputs and reject a preset change on resume.
renderer = Path(sys.modules[simulate_night.__module__].__file__)

manifest = {
    "variant": variant, "sim": cfg["sim"], "depth": cfg["depth"],
    "p_night": cfg["aug"]["p_night"], "epochs": epoch_target, "seed": 0,
    "poster_snapshot": snapshot,
    "renderer_sha256": sha256(renderer.read_bytes()).hexdigest(),
}
manifest_path = out / "simulation.json"
encoded_manifest = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
if manifest_path.exists() and manifest_path.read_text() != encoded_manifest:
    raise SystemExit(f"Simulator settings differ from the earlier run in {out}")
manifest_path.write_text(encoded_manifest)
print("Simulator settings:", manifest_path)

day = {Path(f.replace("\\", "/")).stem for f in images_by(bdd, "train", "daytime")}
train_annotations = coco / "rfdetr_night000/train/_annotations.coco.json"
with train_annotations.open() as stream:
    training_images = json.load(stream)["images"]
depth_dir = Path("/depth")
for item in training_images:
    file_name = item["file_name"]
    if Path(file_name).stem not in day:
        raise SystemExit(f"Training image is outside the daytime split: {file_name}")
    if simulate and not depth_path(depth_dir, file_name).is_file():
        raise SystemExit(f"No depth map for {file_name}")
print(f"Verified daytime membership for {len(training_images)} training images")
if simulate:
    print("Verified depth maps for all training images")

if family == "rfdetr":
    from nightdet.baselines import train_rfdetr

    cfg["rfdetr"].update(epochs=epoch_target, batch_size=16, grad_accum_steps=1,
                         resolution=640, num_workers=workers, pretrain_weights="",
                         assignment="auto" if os.environ.get("CC") else "scipy")
    train_rfdetr(cfg, 0, 0, device="cuda", night=expected_mode)
else:
    repo = project / "D-FINE"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from src.data.dataset.coco_dataset import CocoDetection

    dataset_config = yaml.safe_load((coco / "dfine_night000.yml").read_text())
    splits = ("train_dataloader", "val_dataloader")
    settings = {
        "__include__": [str(repo / "configs/dfine/custom/dfine_hgnetv2_s_custom.yml")],
        "epochs": epoch_target,
        "num_classes": dataset_config["num_classes"],
        "remap_mscoco_category": dataset_config["remap_mscoco_category"],
    }
    for name in splits:
        ds = dataset_config[name]["dataset"]
        settings[name] = {
            "dataset": {k: ds[k] for k in ("img_folder", "ann_file")},
            "total_batch_size": 8 if name == "train_dataloader" else 2,
            "num_workers": workers if name == "train_dataloader" else 2,
        }

    train_ann = Path(settings["train_dataloader"]["dataset"]["ann_file"]).resolve()
    depth_min, depth_max = (float(cfg["depth"][k]) for k in ("d_min", "d_max"))
    original_load = CocoDetection.load_item
    printed_example = False

    def load_with_simulation(dataset, index):
        global printed_example
        image, target = original_load(dataset, index)
        if Path(dataset.ann_file).resolve() != train_ann or random.random() >= cfg["aug"]["p_night"]:
            return image, target
        filename = dataset.coco.imgs[dataset.ids[index]]["file_name"]
        code = cv2.imread(str(depth_path(depth_dir, filename)), cv2.IMREAD_UNCHANGED)
        if code is None:
            raise RuntimeError(f"Cannot read depth map for {filename}")
        depth = decode_depth(code, depth_min, depth_max)
        rng = np.random.default_rng(random.getrandbits(64))
        labels = target["labels"].numpy() - 1  # BDD COCO IDs 1..10 to simulator IDs 0..9.
        boxes = target["boxes"].numpy()
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        simulated = simulate_night(bgr, depth, cfg["sim"], rng, labels, boxes)
        if not printed_example:
            print(f"D-FINE {variant} worker simulated {filename}", flush=True)
            printed_example = True
        return Image.fromarray(cv2.cvtColor(simulated, cv2.COLOR_BGR2RGB)), target

    if simulate:
        CocoDetection.load_item = load_with_simulation
    checkpoint = out / "last.pth"
    if checkpoint.is_file():
        last_epoch = torch.load(checkpoint, map_location="cpu", weights_only=False)["last_epoch"]
        if last_epoch + 1 >= epoch_target:
            print(f"D-FINE {variant} already completed {epoch_target} epochs")
            sys.exit(0)
        checkpoint_args = ["-r", str(checkpoint)]
    else:
        initial = Path.home() / ".cache/torch/hub/checkpoints/dfine_s_coco.pth"
        if not initial.is_file():
            raise SystemExit(f"COCO-pretrained D-FINE checkpoint missing: {initial}")
        checkpoint_args = ["-t", str(initial)]
    model_config = out / "model.yml"
    model_config.write_text(yaml.safe_dump(settings, sort_keys=False))
    sys.argv = ["train.py", "-c", str(model_config), "--device", "cuda", "--output-dir",
                str(out), "--seed", "0", "--use-amp", *checkpoint_args]
    runpy.run_path(str(repo / "train.py"), run_name="__main__")
PY
