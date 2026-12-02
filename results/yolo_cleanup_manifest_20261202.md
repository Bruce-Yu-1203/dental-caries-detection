# YOLO cleanup manifest — 2026-12-02

Reason: `YOLO_DC1000_Final_Experiment_Plan.md` supersedes earlier YOLO plans. E0 and E1 are preserved
unchanged; all post-E1 YOLO experiments of the old plan were moved out of the active workspace.

Backup (recoverable, outside the active runs tree, gitignored):
`data/processed/archive/obsolete_post_E1_20261202/`

| Original path | Backup path | What it was |
|---|---|---|
| data/processed/work/yolo_runs/E2 | work/yolo_runs/E2_clahe_1280 | old E2: 1280 + CLAHE (weights, logs, preds, metrics) |
| data/processed/work/yolo_runs/E3 | work/yolo_runs/E3_clahe_pan_aug_1280 | old E3: 1280 + CLAHE + mild PAN augmentation |
| data/processed/work/yolo_clahe/ | work/yolo_clahe/ | CLAHE copy of the dataset (1.1 GB) |
| data/processed/work/run_log.txt | work/run_log_aborted_queue.txt | log of the aborted first queue (partial E0 attempt) |
| data/processed/work/run_log_E2.txt | work/run_log_E2_clahe.txt | old E2 log |
| data/processed/work/run_log_E3.txt | work/run_log_E3_clahe_pan_aug.txt | old E3 log |
| results/clahe_before_after_101.png | results/clahe_before_after_101.png | CLAHE example figure |
| deep_models/caries/clahe.py | code_snapshot/caries/clahe.py | CLAHE dataset builder (removed) |
| deep_models/caries/postprocess.py | code_snapshot/caries/postprocess.py | nested-box removal (removed) |
| deep_models/tests/test_postprocess.py | code_snapshot/tests/test_postprocess.py | its unit tests (removed) |

Code snapshot also contains the exact `yolo.py`, `prepare_data.py` and `run_experiments.py` versions that
produced E0 and E1. The current `yolo.py` keeps the same prediction and metric code path (the `raw` block of
`metrics_val.json`); it no longer computes the nested-box block that E0/E1's stored JSON files still contain.

Kept untouched: raw DC1000 data, `data/processed/work/{splits.json, manifest.json, gt_boxes.json,
gt_severity.json, yolo/}`, `yolo_runs/E0`, `yolo_runs/E1`, `run_log_E0.txt`, `run_log_E1.txt`,
`deep_models/caries/{data.py, metrics.py, compare.py, prepare_data.py, unet.py}`, `yolo11n.pt`,
`results/predictions/` (empty, not created by the YOLO work), and `YOLO_DC1000_Simplified_Plan.md`
(an older planning document, left for the owner to decide).
