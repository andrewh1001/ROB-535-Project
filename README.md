# Night detection on BDD100K

Training-only changes to make YOLO26-S detect better at night: photometric darkening, a depth-aware night
simulator, day-teacher FPN distillation and visibility-weighted targets. RF-DETR Nano and D-FINE-S baselines included.

Expects the BDD100K YOLO conversion (`lists/`, `data_nightXXX.yaml`, `meta.csv`, `coco/`) in `../bdd_yolo`. Paths are set in `config.yaml`.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python run.py check
python run.py depth                                   # Depth Anything V2 cache for the simulator
python run.py teacher                                 # day-only teacher
python run.py train --method sim_kd_vis --budget 10 --seed 0
python run.py grid --eval                             # baseline, darken, sim, sim_kd, sim_kd_vis x budgets x seeds
python run.py eval --all
python run.py aggregate
```

Methods: `baseline`, `darken`, `sim`, `sim_kd`, `sim_kd_vis`. Budgets are the percent of night labels (0, 10, 100).
Any setting can be overridden with `--set key=value`, e.g. `--set train.imgsz=640 sim.obj_relight_p=0.9`.
