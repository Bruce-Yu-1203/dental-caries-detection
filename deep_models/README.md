# Deep models for caries localization (SYDE 522, Group 13)

YOLO (bounding boxes) and U-Net (pixel masks) on DC1000, with the same split and the same
lesion-level metrics so they can sit in one table with the SVM / Random Forest baselines.

Quick start: upload this folder and DC1000 to Google Drive, open `DeepModels_Colab.ipynb`
in Colab with a GPU runtime, set `IMAGE_DIR` / `MASK_DIR`, and run the cells top to bottom.

| File | What it does |
|---|---|
| `caries/prepare_data.py` | Pairs images with masks, makes the 70/15/15 split (`splits.json`), turns mask blobs into GT boxes, writes the YOLO dataset |
| `caries/unet.py` | U-Net (ResNet-34 encoder) train / test |
| `caries/yolo.py` | YOLO11 (Ultralytics) train / test |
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
