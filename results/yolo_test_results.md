# YOLO held-out test results (official DC1000 test set: 100 PANs, 638 lesions)

Evaluated once after freezing the configuration on validation. Thresholds are the per-model values
chosen on validation (max F1 at IoU 0.3); nothing was tuned on test. Shared lesion-level metrics
(`deep_models/caries/metrics.py`), IoU 0.3 unless noted. Final = E2 (YOLO11n, 1920, default augmentation,
batch 4); three training seeds (522 = the run used for selection, 43, 44).

| Metric | E0 baseline (640) | E2 seed 522 | E2 seed 43 | E2 seed 44 | **E2 mean ± SD** |
|---|---|---|---|---|---|
| AP@0.3 | 0.380 | 0.630 | 0.614 | 0.610 | **0.618 ± 0.011** |
| AP@0.5 | 0.282 | 0.497 | 0.487 | 0.487 | **0.490 ± 0.006** |
| Ultralytics mAP50 | 0.285 | 0.491 | 0.473 | 0.480 | 0.482 ± 0.009 |
| Ultralytics mAP50-95 | 0.120 | 0.239 | 0.239 | 0.232 | 0.237 ± 0.004 |
| Precision | 0.559 | 0.616 | 0.629 | 0.646 | 0.631 ± 0.015 |
| Recall | 0.362 | 0.586 | 0.572 | 0.564 | 0.574 ± 0.011 |
| F1 | 0.440 | 0.601 | 0.599 | 0.603 | **0.601 ± 0.002** |
| F1 at IoU 0.5 | 0.360 | 0.508 | 0.511 | 0.517 | 0.512 ± 0.005 |
| FP / image | 1.82 | 2.33 | 2.15 | 1.97 | 2.15 ± 0.18 |
| TP / FP / FN | 231 / 182 / 407 | 374 / 233 / 264 | 365 / 215 / 273 | 360 / 197 / 278 | |
| Threshold (from val) | 0.099 | 0.173 | 0.207 | 0.217 | |
| Recall <16 px (n=244) | 2.0 % | 29.5 % | 25.4 % | 25.8 % | 26.9 ± 2.3 % |
| Recall 16–32 px (n=197) | 28.4 % | 62.4 % | 61.9 % | 60.9 % | 61.8 ± 0.8 % |
| Recall ≥32 px (n=197) | 86.3 % | 90.9 % | 91.9 % | 89.8 % | 90.9 ± 1.0 % |
| Recall superficial (n=294) | 7.5 % | 36.4 % | 35.7 % | 34.0 % | 35.4 ± 1.2 % |
| Recall medium (n=166) | 39.2 % | 69.3 % | 65.1 % | 65.1 % | 66.5 ± 2.4 % |
| Recall deep (n=178) | 80.9 % | 85.4 % | 85.4 % | 85.4 % | 85.4 ± 0.0 % |
| Params (M) | 2.6 | 2.6 | 2.6 | 2.6 | |

Latency: use `results/yolo_latency.json` (all models re-measured in one session on the validation
images: E0 27.0 ms, E2 35.1 ms median end-to-end, batch 1, RTX 3080 Ti). The values stored in
`metrics_test.json` (42 / 52 ms) were measured during these test runs under a different session load
and are not used for comparison.

Lesion size = sqrt(box width × box height) in original pixels. Severity from the DC1000 `colors` masks
(102 superficial / 153 medium / 255 deep). Per-run files: `data/processed/work/yolo_runs/<id>/metrics_test.json`,
`preds_test.json`, and `test_metrics.json` (same keys as the other methods, for `compare.py`).
