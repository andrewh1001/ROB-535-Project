#!/bin/bash -l
#SBATCH --job-name=rob535-dfine-setup
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --dependency=singleton
#SBATCH --output=dfine-setup-%j.log

set -eo pipefail

project="$HOME/rob535-baseline/dfine"
env_dir="$project/env"
repo="$project/D-FINE"
revision=956d1709314c2c6a4df6f34de232054578a7449f
mkdir -p "$project"

# Keep downloads working on compute nodes that use U-M's HTTP proxy.
export http_proxy="${http_proxy:-${HTTP_PROXY:-http://proxy.arc-ts.umich.edu:3128/}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-$http_proxy}}"
export no_proxy="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,.localdomain,.umich.edu}}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy" NO_PROXY="$no_proxy"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg

module load mamba/py3.12
if [[ ! -f "$env_dir/conda-meta/history" ]]; then
    mamba create --yes --prefix "$env_dir" --override-channels -c conda-forge python=3.11 pip
fi
source activate "$env_dir"

if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/Peterande/D-FINE.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
cd "$repo"
echo "Using D-FINE revision $(git rev-parse HEAD)"

# This CUDA wheel includes kernels for the V100 on the Great Lakes gpu partition.
torch_version='torch==2.7.1+cu126'
vision_version='torchvision==0.22.1+cu126'
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 \
    "$torch_version" "$vision_version"

# D-FINE's validator imports matplotlib. Keep its COCO and model-tooling dependencies
# on versions compatible with the repository's training and evaluation code.
python -m pip install --no-cache-dir -r requirements.txt \
    "$torch_version" "$vision_version" 'faster-coco-eval==1.7.2' \
    'transformers==4.49.0' 'accelerate==1.6.0' matplotlib

python -m pip check
python train.py --help

# Run the repository's evaluation path with a single perfect detection.
python - <<'PY'
import torch
from faster_coco_eval import COCO
from src.data.dataset.coco_eval import CocoEvaluator

truth = COCO({
    "images": [{"id": 1, "file_name": "synthetic.jpg", "height": 32, "width": 32}],
    "categories": [{"id": 1, "name": "object"}],
    "annotations": [{
        "id": 1, "image_id": 1, "category_id": 1,
        "bbox": [4, 4, 12, 12], "area": 144, "iscrowd": 0,
    }],
})
evaluator = CocoEvaluator(truth, ["bbox"])
evaluator.update({1: {
    "boxes": torch.tensor([[4.0, 4.0, 16.0, 16.0]]),
    "scores": torch.tensor([1.0]),
    "labels": torch.tensor([1]),
}})
evaluator.synchronize_between_processes()
evaluator.accumulate()
evaluator.summarize()
ap = evaluator.coco_eval["bbox"].stats[0]
if not 0.999 < ap <= 1.000001:
    raise RuntimeError(f"Expected an AP of 1 for a perfect detection, got {ap}")
print("D-FINE synthetic evaluation check passed")
PY

python -m pip freeze > "$project/requirements-installed.txt"
git rev-parse HEAD > "$project/dfine-revision.txt"
echo "D-FINE setup passed"
