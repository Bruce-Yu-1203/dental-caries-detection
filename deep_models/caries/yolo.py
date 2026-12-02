"""YOLO object detector for caries bounding boxes (Ultralytics).

Train:     python -m caries.yolo train --work-dir WORK
Evaluate:  python -m caries.yolo test  --work-dir WORK

Ground-truth boxes are the connected components of the DC1000 segmentation masks
(built by prepare_data.py). Images are trained at 1280 px because lesions are small.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_manifest
from .metrics import average_precision, best_score_threshold, detection_metrics


def train(args):
    from ultralytics import YOLO
    work = Path(args.work_dir)
    model = YOLO(args.model)
    model.train(
        data=str(work / "yolo" / "data.yaml"),
        imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, patience=args.patience,
        seed=args.seed, deterministic=True, project=str(work / "yolo_runs"), name="train",
        exist_ok=True, single_cls=True,
        # radiograph-friendly augmentation: no colour hue/saturation, no vertical flip
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, flipud=0.0, fliplr=0.5,
        degrees=3.0, scale=0.3, mosaic=1.0, close_mosaic=10,
        workers=args.workers, plots=True,
    )


def _trained_model_name(work: Path, default: str) -> str:
    import yaml
    f = work / "yolo_runs" / "train" / "args.yaml"
    name = yaml.safe_load(f.read_text()).get("model", default) if f.exists() else default
    return Path(str(name)).stem


def predict(model, items, imgsz, device):
    """Return {id: [[x1,y1,x2,y2,score], ...]} in original pixels, plus per-image ms."""
    preds, times = {}, []
    for it in items:
        t0 = time.perf_counter()
        r = model.predict(it["image"], imgsz=imgsz, conf=0.001, iou=0.5, max_det=100,
                          verbose=False, device=device)[0]
        times.append(time.perf_counter() - t0)
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        sc = b.conf.cpu().numpy() if len(b) else np.zeros(0)
        preds[it["id"]] = [[*map(float, xy), float(s)] for xy, s in zip(xyxy, sc)]
    return preds, times


def test(args):
    import torch
    from ultralytics import YOLO
    work = Path(args.work_dir)
    pairs, splits, _ = load_manifest(work)
    gts = json.loads((work / "gt_boxes.json").read_text())
    weights = args.weights or str(work / "yolo_runs" / "train" / "weights" / "best.pt")
    model = YOLO(weights)
    device = 0 if torch.cuda.is_available() else "cpu"

    # Ultralytics' own COCO-style mAP on the test split (reported for YOLO in the paper)
    v = model.val(data=str(work / "yolo" / "data.yaml"), split="test", imgsz=args.imgsz,
                  device=device, project=str(work / "yolo_runs"), name="test", exist_ok=True, plots=True)

    for _ in range(3):  # warm-up
        model.predict(pairs[splits["test"][0]]["image"], imgsz=args.imgsz, verbose=False, device=device)

    val_preds, _ = predict(model, [pairs[i] for i in splits["val"]], args.imgsz, device)
    thr = best_score_threshold({i: gts[i] for i in splits["val"]}, val_preds, args.iou)

    test_ids = splits["test"]
    preds, times = predict(model, [pairs[i] for i in test_ids], args.imgsz, device)
    g = {i: gts[i] for i in test_ids}
    res = {
        "method": f"YOLO ({_trained_model_name(work, args.model)})",
        "n_test_images": len(test_ids), "n_test_lesions": sum(len(x) for x in g.values()),
        "score_thr_from_val": thr,
        "lesion@iou": detection_metrics(g, preds, args.iou, thr),
        "lesion@0.5": detection_metrics(g, preds, 0.5, thr),
        "AP50": average_precision(g, preds, 0.5),
        f"AP@{args.iou}": average_precision(g, preds, args.iou),
        "ultralytics_mAP50": float(v.box.map50),
        "ultralytics_mAP50_95": float(v.box.map),
        "inference_ms_per_image": 1000 * float(np.mean(times)),  # includes pre/post-processing
        "params_millions": sum(p.numel() for p in model.model.parameters()) / 1e6,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    out = work / "yolo_runs"
    (out / "test_predictions.json").write_text(json.dumps(preds))
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained checkpoint, e.g. yolov8s.pt / yolo11s.pt")
    ap.add_argument("--weights", default=None, help="trained weights for test (default: best.pt of the train run)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=522)
    ap.add_argument("--iou", type=float, default=0.3, help="box IoU for a lesion to count as found")
    args = ap.parse_args()
    train(args) if args.mode == "train" else test(args)


if __name__ == "__main__":
    main()
