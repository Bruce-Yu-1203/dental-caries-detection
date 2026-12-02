# YOLO seed repeats (validation split, 74 images / 559 lesions)

Same configuration, split and protocol; only the training seed changes (522 = original run, 43, 44).
1280 = E1_b4 (YOLO11n, 1280, batch 4); 1920 = E2 (YOLO11n, 1920, batch 4, accepted configuration).
Mean ± sample SD over 3 seeds; paired difference = 1920 − 1280 with the same seed.

| Metric | 1280 (522 / 43 / 44) | 1920 (522 / 43 / 44) | 1280 mean ± SD | 1920 mean ± SD | Paired diff (522 / 43 / 44) | Mean diff |
|---|---|---|---|---|---|---|
| AP@0.3 | 0.520 / 0.523 / 0.522 | 0.581 / 0.559 / 0.564 | 0.522 ± 0.001 | 0.568 ± 0.012 | +0.061 / +0.036 / +0.042 | +0.046 |
| AP@0.5 | 0.396 / 0.390 / 0.389 | 0.471 / 0.451 / 0.477 | 0.392 ± 0.004 | 0.466 ± 0.014 | +0.075 / +0.061 / +0.088 | +0.075 |
| mAP50-95 | 0.174 / 0.181 / 0.176 | 0.240 / 0.225 / 0.228 | 0.177 ± 0.004 | 0.231 ± 0.008 | +0.066 / +0.044 / +0.052 | +0.054 |
| F1@0.3 | 0.544 / 0.556 / 0.547 | 0.584 / 0.564 / 0.562 | 0.549 ± 0.006 | 0.570 ± 0.012 | +0.040 / +0.008 / +0.015 | +0.021 |
| Recall@0.3 | 0.494 / 0.445 / 0.478 | 0.533 / 0.512 / 0.496 | 0.472 ± 0.025 | 0.513 ± 0.019 | +0.039 / +0.066 / +0.018 | +0.041 |
| FP/image | 2.43 / 1.19 / 2.03 | 2.20 / 2.30 / 2.01 | 1.88 ± 0.63 | 2.17 ± 0.14 | −0.23 / +1.11 / −0.01 | +0.29 |
| Recall <16 px | 24.1 / 22.3 / 25.0 % | 33.6 / 31.8 / 28.6 % | 23.8 ± 1.4 % | 31.4 ± 2.5 % | +9.5 / +9.5 / +3.6 pts | +7.6 pts |
| Recall superficial | 35.4 / 30.4 / 34.3 % | 42.5 / 40.7 / 38.9 % | 33.3 ± 2.6 % | 40.7 ± 1.8 % | +7.1 / +10.4 / +4.6 pts | +7.4 pts |
| Epochs trained | 85 / 100 / 100 | 90 / 74 / 99 | | | | |

Notes
- 1920 beats 1280 on AP@0.3, AP@0.5, mAP50-95, F1, recall, small-lesion and superficial recall for every
  seed. FP/image is not consistently different (it depends on the F1-selected threshold).
- Seed 522 is the run used for model selection, so it is optimistic: the 3-seed mean (0.568) is a fairer
  estimate of E2 than the single 0.581.
- E3 (0.581) and E4 (0.567) were single-seed comparisons against E2 seed 522. They fall inside E2's seed
  range (0.559–0.581), so the fair reading is "no evidence of improvement", not "clearly worse".
- 3 seeds and 74 validation images: no claim of statistical significance.
