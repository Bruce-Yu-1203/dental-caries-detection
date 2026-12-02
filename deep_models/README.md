# Deep models for caries localization (SYDE 522, Group 13)

YOLO (bounding boxes) and U-Net (pixel masks) on DC1000, with the same split and the same
lesion-level metrics so they can sit in one table with the SVM / Random Forest baselines.

Quick start: upload this folder and DC1000 to Google Drive, open `DeepModels_Colab.ipynb`
in Colab with a GPU runtime, set `IMAGE_DIR` / `MASK_DIR`, and run the cells top to bottom.

| File | What it does |
|---|---|
| `caries/prepare_data.py` | Pairs images with masks, makes the split (`splits.json`), turns mask blobs into GT boxes (+ per-lesion severity), writes the YOLO dataset. With `--test-image-dir/--test-mask-dir` the official DC1000 test set is kept as test and the rest is split train/val |
| `caries/unet.py` | U-Net (ResNet-34 encoder) train / test |
| `caries/yolo.py` | YOLO11 (Ultralytics) train / validation eval / latency / test, one run per experiment id |
| `caries/yolo_table.py` | Active YOLO comparison table: `results/yolo_experiments.{csv,md}` |
| `run_experiments.py` | Registry of the active YOLO experiments |
| `../configs/yolo11n-p2.yaml` | YOLO11n + P2/4 detection branch (E4) |
| `caries/metrics.py` | Lesion matching (box IoU >= 0.3), precision, recall, F1, FP/image, AP, Dice, IoU |
| `caries/compare.py` | Collects every `*/test_metrics.json` into `results_table.csv` |

Fair comparison rules built in:
- One split (`WORK/splits.json`, seed 522) for every method. The SVM / RF code should load it too.
- U-Net output is turned into one scored box per connected component, so both models are matched
  to ground truth the same way.
- The score threshold is tuned on the validation split (max F1) and applied once to test.
- Inference time is per image on the same GPU, after warm-up.

For the classical pipeline: write predictions as `{image_id: [[x1, y1, x2, y2, score], ...]}`
in original pixel coordinates, call `caries.metrics.detection_metrics` / `average_precision`,
and save a `test_metrics.json` with the same keys into e.g. `WORK/svm/` so `compare.py` picks it up.

## YOLO experiments (plan: `YOLO_DC1000_Final_Experiment_Plan.md`)

Data actually used (local DC1000 copy): `org_train_dataset` (493 PANs with `labels_clean`) split 85/15
into train 419 / val 74 with seed 522, and the official `org_test_dataset` (100 PANs) as the held-out test
set: 593 images, 4500 lesions. The 384x384 crops in `train/` are not used (duplicates of org_train or
from panoramas that are not in the download). The test set is not used until the final configuration is frozen.

```
python -m caries.prepare_data --image-dir $R/org_train_dataset/images --mask-dir $R/org_train_dataset/labels_clean     --severity-dir $R/org_train_dataset/colors_clean --test-image-dir $R/org_test_dataset/images     --test-mask-dir $R/org_test_dataset/labels --test-severity-dir $R/org_test_dataset/colors --work-dir ../data/processed/work
python run_experiments.py --work-dir ../data/processed/work --only E2 E1_b4 E3 E4
python -m caries.check_aug --work-dir ../data/processed/work      # E3 transforms fire in training only
python -m caries.yolo latency --work-dir ../data/processed/work --names E0 E1 E1_b4 E2 E3 E4
python -m caries.yolo_table --work-dir ../data/processed/work --runs E0 E1 E1_b4 E2 E3 E4
```

| ID | Change vs accepted parent | Status |
|---|---|---|
| E0 | YOLO11n, 640, default augmentation | done |
| E1 | 1280 input | done, retained |
| E1_b4 | 1280 at batch 4: matched control for E2 | done (control) |
| E2 | 1920 input (batch 4: batch 8 did not fit in 12 GB) | done, retained |
| E3 | Radiograph-specific augmentation (Kunt et al. 2023), Mosaic and scale kept | done, rejected |
| E4 | P2/4 detection branch (Zhang & Liu 2026), P3-P5 kept | done, rejected |

Accepted configuration after the optimisation stage: E2 (YOLO11n, 1920, default augmentation, batch 4).
Leave-one-out, repeated seeds and the test set are not run yet (they wait for review). Latency of all
runs re-measured together: `results/yolo_latency.json`. E3 transform check: `results/e3_aug_check/`.

Common protocol: AdamW lr0 0.001 cosine, 100-epoch cap, patience 20, best checkpoint by Ultralytics
fitness (mAP50-95), batch 8 (E0/E1) or 4 (1920 runs and E1_b4), nbs 64, AMP, training seed 522, every run starts from the original
`yolo11n.pt`. Confidence threshold chosen on validation (max F1, IoU 0.3): part of the protocol, not an
optimisation. The active comparison table is `results/yolo_experiments.md`; experiments from the
superseded plan (CLAHE, PAN augmentation, nested-box removal) are archived, see
`results/yolo_cleanup_manifest_20261202.md`.
