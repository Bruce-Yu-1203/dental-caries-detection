# YOLO experiments (validation split, 74 images / 559 lesions)

Lesion-level metrics from deep_models/caries/metrics.py at IoU 0.3 unless noted; threshold chosen on validation (max F1). Recall columns at that threshold. Latency: end-to-end median ms per image, batch 1.

| ID | parent | imgsz | augmentation | heads | AP@0.3 | AP@0.5 | mAP50 | mAP50-95 | P | R | F1 | FP/img | thr | R<16px% | R16-32px% | R>=32px% | R_superficial% | R_medium% | R_deep% | params_M | latency_ms_median | peak_VRAM_GB | batch | epochs | train_min | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | - | 640 | default | P3-P5 | 0.276 | 0.191 | 0.189 | 0.077 | 0.484 | 0.274 | 0.35 | 2.2 | 0.099 | 1.8 | 25.5 | 73.3 | 9.6 | 33.1 | 61.3 | 2.6 | 27.0 | 1.17 | 8 | 97 | 7.6 | baseline |
| E1 | E0 | 1280 | default | P3-P5 | 0.481 | 0.376 | 0.361 | 0.171 | 0.654 | 0.403 | 0.498 | 1.61 | 0.227 | 15.0 | 41.8 | 80.2 | 23.6 | 45.6 | 72.3 | 2.6 | 37.3 | 5.04 | 8 | 64 | 5.9 | retained (+0.205 vs E0) |
| E1_b4 | E1 | 1280 | default | P3-P5 | 0.52 | 0.396 | 0.376 | 0.174 | 0.605 | 0.494 | 0.544 | 2.43 | 0.122 | 24.1 | 54.3 | 84.0 | 35.4 | 51.9 | 79.0 | 2.6 | 37.6 | 2.76 | 4 | 85 | 9.5 | control for E2 (batch 4) |
| E2 | E1 | 1920 | default | P3-P5 | 0.581 | 0.471 | 0.456 | 0.24 | 0.646 | 0.533 | 0.584 | 2.2 | 0.173 | 33.6 | 56.2 | 81.7 | 42.5 | 54.4 | 77.3 | 2.6 | 35.1 | 7.11 | 4 | 90 | 19.1 | retained (+0.061 vs E1_b4) |
| E3 | E2 | 1920 | radiograph | P3-P5 | 0.581 | 0.462 | 0.458 | 0.226 | 0.694 | 0.487 | 0.572 | 1.62 | 0.22 | 25.0 | 51.4 | 84.0 | 36.4 | 50.0 | 75.6 | 2.6 | 38.8 | 7.09 | 4 | 100 | 21.5 | rejected (AP@0.3 tie; lower AP@0.5, mAP50-95, small recall) |
| E4 | E2 | 1920 | default | P2-P5 | 0.567 | 0.472 | 0.447 | 0.229 | 0.682 | 0.476 | 0.561 | 1.68 | 0.198 | 23.2 | 51.0 | 83.2 | 35.0 | 48.8 | 75.6 | 2.64 | 41.1 | 11.4 | 4 | 73 | 23.5 | rejected (-0.014 AP@0.3; lower small recall) |
