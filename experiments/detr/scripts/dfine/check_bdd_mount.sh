#!/usr/bin/env bash
# Run on a Great Lakes CPU node. An optional argument selects a team container.
set -euo pipefail

group19=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/group19
archive="$group19/data.sqfs"
coco="$group19/bdd_yolo/coco"
python="$HOME/rob535-baseline/dfine/env/bin/python"
sample=a302322c-4c6d332a.jpg
image_root=/data/bdd100k/images/100k

if [[ ! -r "$archive" || ! -x "$python" ]]; then
    echo "Check access to $archive and $python." >&2
    exit 1
fi
if (( $# > 1 )); then
    echo "Usage: bash check_bdd_mount.sh [path-to-team-container]" >&2
    exit 2
fi
split_image="$coco/rfdetr_night000/train/$sample"
if [[ -r "$split_image" ]]; then
    printf 'The training JPEG is also readable at %s\n' "$split_image"
elif [[ -L "$split_image" ]]; then
    printf 'Training folder symlink: %s -> %s\n' "$split_image" "$(readlink "$split_image")"
fi

container=${1:-}
if [[ -z "$container" ]]; then
    # Look only in Group 19's top level and its container folder.
    mapfile -t candidates < <(
        find "$group19" -maxdepth 1 \( -iname '*.sif' -o -iname '*.simg' \) -print
        if [[ -d "$group19/apptainer" ]]; then
            find -H "$group19/apptainer" -maxdepth 3 \( -iname '*.sif' -o -iname '*.simg' \) -print
        fi
    )
    if (( ${#candidates[@]} != 1 )); then
        echo "Found ${#candidates[@]} candidate containers in Group 19's shared folders."
        for item in "${candidates[@]}"; do
            printf '  %s\n' "$item"
        done
        echo "Use the container path from the RF-DETR job as this script's argument."
        if [[ -d "$group19/apptainer" ]]; then
            find -H "$group19/apptainer" -maxdepth 3 -type f \
                \( -name '*.sh' -o -name '*.sbatch' -o -name '*.slurm' \) \
                -exec grep -nHE 'data\.sqfs|squashfuse|image-src=' {} + || true
        fi
        if command -v unsquashfs >/dev/null; then
            echo "Looking for the original JPEG in the archive directory listing..."
            unsquashfs -processors 1 -ls "$archive" | \
                awk -F/ -v leaf="$sample" '$NF == leaf && $(NF-1) == "train" {print "Archive entry: " $0}' || true
        fi
        exit 2
    fi
    container=${candidates[0]}
fi
if [[ ! -r "$container" ]]; then
    echo "Container path is unreadable: $container" >&2
    exit 1
fi
runtime=$(command -v apptainer || command -v singularity) || {
    echo "No Apptainer or Singularity command found. Check the module line in the RF-DETR job." >&2
    exit 1
}
printf 'Using %s with container %s\n' "$runtime" "$container"

# Find the same train JPEG that failed on the native compute node.
photo=$("$runtime" exec --cleanenv --bind "$archive:/mnt:image-src=/" "$container" \
    sh -c '
        for dir in /mnt/bdd100k/images/100k /mnt/data/bdd100k/images/100k /mnt/images/100k /mnt/100k /mnt; do
            if [ -f "$dir/train/$1" ]; then
                printf "%s\n" "$dir/train/$1"
                exit 0
            fi
        done
        find /mnt -path "*/train/$1" -print -quit
    ' sh "$sample")
if [[ "$photo" != /mnt/* ]]; then
    echo "Mounted $archive, but could not locate train/$sample inside it." >&2
    exit 1
fi
inside=${photo#/mnt}
printf 'JPEG inside data.sqfs: %s\n' "$inside"

# Match the archive tree to the absolute /data paths in the COCO annotations.
src=${inside%"/train/$sample"}
dst=$image_root
while [[ -n "$src" && "$dst" != /data && "${src##*/}" == "${dst##*/}" ]]; do
    src=${src%/*}
    dst=${dst%/*}
done
data_bind="$archive:$dst:image-src=${src:-/}"
echo "Checking bind: $data_bind"

"$runtime" exec --cleanenv --bind "$group19:$group19:ro" --bind "$data_bind" "$container" \
    "$python" -I - "$coco" "$image_root/train/$sample" <<'PY'
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

def decode(path):
    try:
        with Image.open(path) as image:
            image.load()
    except OSError as err:
        raise SystemExit(f"Cannot decode {path}\nResolved path: {path.resolve()}\n{err}")

coco = Path(sys.argv[1])
sample = Path(sys.argv[2])
decode(sample)
print(f"Opened original failing JPEG: {sample}", flush=True)
for name, split in [
    ("dfine_night000.yml", "train"),
    ("dfine_night000.yml", "val"),
    ("dfine_eval_test_day.yml", "val"),
    ("dfine_eval_test_night.yml", "val"),
]:
    with (coco / name).open() as f:
        dataset = yaml.safe_load(f)[f"{split}_dataloader"]["dataset"]
    with open(dataset["ann_file"]) as f:
        images = json.load(f)["images"]
    if not images:
        raise SystemExit(f"Empty split: {name} ({split})")
    for index in (0, len(images) // 2, len(images) - 1):
        decode(Path(dataset["img_folder"]) / images[index]["file_name"])
    print(f"OK  {name} ({split}): {len(images)} images, sample JPEGs opened", flush=True)
PY
printf 'CONTAINER=%q\nDATA_BIND=%q\nBDD100K mount check passed\n' "$container" "$data_bind"
