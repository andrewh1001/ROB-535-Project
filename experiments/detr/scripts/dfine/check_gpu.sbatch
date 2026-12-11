#!/bin/bash -l
#SBATCH --job-name=rob535-dfine-check
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=dfine-gpu-%j.log

set -eo pipefail

project="$HOME/rob535-baseline/dfine"
module load mamba/py3.12
source activate "$project/env"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
cd "$project/D-FINE"

python - <<'PY'
import torch
from src.core import YAMLConfig

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch could not access the GPU assigned to this job.")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

# Exercise the small detector with Group 19's class count and synthetic input.
config = YAMLConfig(
    "configs/dfine/dfine_hgnetv2_s_coco.yml",
    num_classes=10,
    remap_mscoco_category=False,
)
config.yaml_cfg["HGNetv2"]["pretrained"] = False
model = config.model.cuda().eval()
with torch.inference_mode():
    outputs = model(torch.zeros(1, 3, 640, 640, device="cuda"))

boxes = outputs["pred_boxes"]
scores = outputs["pred_logits"]
if tuple(boxes.shape) != (1, 300, 4) or tuple(scores.shape) != (1, 300, 10):
    raise RuntimeError(f"Unexpected output shapes: {tuple(boxes.shape)}, {tuple(scores.shape)}")
if not (torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item()):
    raise RuntimeError("The detector produced a non-finite output.")
print(f"Box tensor: {tuple(boxes.shape)} | Class score tensor: {tuple(scores.shape)}")
print("D-FINE GPU check passed")
PY
