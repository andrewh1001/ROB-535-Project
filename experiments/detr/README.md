# D-FINE-S and RF-DETR Nano Experiments

This directory contains the training and evaluation
pipeline for the cross-detector comparison in our
ROB 535 final project.

## Experimental protocol

- Dataset: BDD100K
- Initialization: COCO-pretrained weights
- Training: 20 epochs
- Random seed: 0
- Real night training images: 0%
- Simulation probability: 0.5 for V2 and ALL
- Evaluation: separate held-out day and night splits

## Contents

- poster_detr/: training pipeline and simulator presets
- scripts/dfine/: environment setup and evaluation
- configs/: configurations from the completed experiments
- versions/: dependency versions and D-FINE Git revision

## Training on Great Lakes

From the repository root:

    pipeline="$(realpath experiments/detr/poster_detr)"

    for model in dfine rfdetr; do
        for variant in BASELINE V2 ALL; do
            sbatch "$pipeline/detr_poster_sim.sbatch" \
                "$model" "$variant" "$pipeline" \
                "$pipeline/presets/$variant.json"
        done
    done

The scripts assume the original Great Lakes directory
structure, installed detector environments, pretrained
weights, BDD100K dataset and mounted depth cache.
Adapt the paths and Slurm account for other systems.
Existing run directories may trigger checkpoint resumption.

## Evaluation

D-FINE evaluation uses dfine_bdd.sbatch.
RF-DETR evaluation is implemented in nightdet/evaluate.py.
Select the best validation checkpoint for each experiment.

## Held-out results (COCO AP50-95, %)

| Detector | Variant | Day AP | Night AP |
|---|---|---:|---:|
| D-FINE-S | BASELINE | 32.80 | 24.60 |
| D-FINE-S | V2 | 31.30 | 25.60 |
| D-FINE-S | ALL | 31.50 | 24.80 |
| RF-DETR Nano | BASELINE | 36.02 | 26.47 |
| RF-DETR Nano | V2 | 34.74 | 25.91 |
| RF-DETR Nano | ALL | 33.67 | 26.02 |

Datasets, installed environments and model checkpoints
are not included in this repository.
