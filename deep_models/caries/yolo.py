"""YOLO11 caries detector (Ultralytics): one experiment per run name, validation-first protocol.

Train:     python -m caries.yolo train   --work-dir WORK --name E2 --imgsz 1920 --parent E1
Evaluate:  python -m caries.yolo eval    --work-dir WORK --name E2                 (validation split)
Latency:   python -m caries.yolo latency --work-dir WORK --names E0 E1 E2         (all models, same session)
Test:      python -m caries.yolo eval    --work-dir WORK --name FINAL --split test (only after freezing)

Ground-truth boxes are the connected components of the DC1000 masks (prepare_data.py) and are scored
with the shared lesion-level metrics in metrics.py (IoU 0.3 primary). Every run caches its
low-threshold validation predictions; the confidence threshold is chosen on validation (max F1).

Augmentation policies (--aug):
  default     Ultralytics defaults (Mosaic 1.0, scale 0.5, translate 0.1, fliplr 0.5, hsv). Used by E0-E2.
              No Albumentations transforms (E0/E1 were trained without the package installed; if it is
              installed now we pass an empty list so Ultralytics' automatic defaults stay off).
  radiograph  E3, adapted from Kunt et al. (2023): defaults kept (Mosaic, scale, translate, fliplr),
              flipud 0, rotation +-10 deg, plus RandomGamma(0.6-1.4, p=0.3) and mild 3x3 GaussianBlur
              (sigma 0.3-1.0, p=0.1) through Ultralytics' `augmentations` hook (training only).
Model: --cfg configs/yolo11n-p2.yaml builds the P2 variant (E4) and transfers yolo11n.pt weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .data import load_manifest
from .metrics import average_precision, best_score_threshold, box_iou, detection_metrics

# lesion size = sqrt(box width * box height) in original pixels
SIZE_BINS = [(0, 16, "<16px"), (16, 32, "16-32px"), (32, 1e9, ">=32px")]
SEVERITY = {102: "superficial", 153: "medium", 255: "deep"}
RADIOGRAPH_GEOM = dict(degrees=10.0, flipud=0.0)


def run_dir(work: Path, name: str) -> Path:
    return work / "yolo_runs" / name


def sha256(path, n=16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def has_albumentations() -> bool:
    try:
        import albumentations  # noqa: F401
        return True
    except ImportError:
        return False


def radiograph_albumentations():
    """Image-only transforms for E3 (boxes unaffected). gamma_limit is in percent: 60-140 -> gamma 0.6-1.4."""
    import albumentations as A
    return [
        A.RandomGamma(gamma_limit=(60, 140), p=0.3),
        A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.3, 1.0), p=0.1),
    ]


def build_model(args, log: dict):
    """Stock YOLO11n, or a local YAML (P2) initialised from the original pretrained checkpoint."""
    import torch
    from ultralytics import YOLO
    if not args.cfg:
        return YOLO(args.model)
    model = YOLO(args.cfg)
    src = torch.load(args.model, map_location="cpu", weights_only=False)["model"].float().state_dict()
    dst = model.model.state_dict()
    n_det_old = max(int(k.split(".")[1]) for k in src)       # Detect index in yolo11n.pt (23)
    n_det_new = max(int(k.split(".")[1]) for k in dst)       # Detect index in the P2 model (26)
    new_sd, mapped, skipped = {}, [], []
    for k, v in src.items():
        i = int(k.split(".")[1])
        if i < n_det_old:  # backbone + neck: identical layer indices in the append-only YAML
            k2 = k
        else:  # Detect: old branch j (P3,P4,P5) -> new branch j+1 (P2 is branch 0)
            parts = k.split(".")
            parts[1] = str(n_det_new)
            if parts[2] in ("cv2", "cv3") and parts[3].isdigit():
                parts[3] = str(int(parts[3]) + 1)
            k2 = ".".join(parts)
        if k2 in dst and dst[k2].shape == v.shape:
            new_sd[k2] = v
            mapped.append(k2)
        else:
            skipped.append(k)
    dst.update(new_sd)
    model.model.load_state_dict(dst)
    log["weight_transfer"] = {
        "source": args.model, "transferred_tensors": len(mapped), "model_tensors": len(dst),
        "skipped_source_tensors": len(skipped), "skipped_examples": skipped[:12],
        "new_tensors_random_init": len([k for k in dst if k not in new_sd]),
        "detect_tensors_transferred": len([k for k in mapped if k.split(".")[1] == str(n_det_new)]),
    }
    print("weight transfer:", json.dumps(log["weight_transfer"], indent=1))
    # Ultralytics rebuilds a YAML-only model from scratch inside the trainer, so hand it a checkpoint:
    # the trainer then loads every tensor of this initialised model by name and shape.
    init = Path(args.work_dir).resolve() / "yolo_runs" / "_init" / f"{args.name}_init.pt"
    init.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(init))
    log["init_checkpoint"] = str(init)
    return YOLO(str(init))


def train(args):
    import torch
    import ultralytics
    work = Path(args.work_dir).resolve()
    meta = {"name": args.name, "parent": args.parent, "model": args.model, "cfg": args.cfg,
            "data": args.data, "aug": args.aug, "imgsz": args.imgsz, "seed": args.seed,
            "epochs": args.epochs, "batch": args.batch, "fraction": args.fraction}
    model = build_model(args, meta)

    aug = {}
    if args.aug == "radiograph":
        aug = dict(RADIOGRAPH_GEOM, augmentations=radiograph_albumentations())
    elif has_albumentations():
        aug = dict(augmentations=[])  # keep automatic Albumentations defaults off, as in E0/E1

    peak = {"reserved": 0, "allocated": 0}

    def track_mem(_):
        if torch.cuda.is_available():
            peak["reserved"] = max(peak["reserved"], torch.cuda.max_memory_reserved())
            peak["allocated"] = max(peak["allocated"], torch.cuda.max_memory_allocated())

    model.add_callback("on_train_batch_end", track_mem)
    t0 = time.time()
    model.train(
        data=str(work / args.data / "data.yaml"),
        imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, patience=args.patience,
        optimizer="AdamW", lr0=args.lr0, cos_lr=True,
        seed=args.seed, deterministic=True, project=str(work / "yolo_runs"), name=args.name,
        exist_ok=True, single_cls=True, cache=args.cache, workers=args.workers,
        fraction=args.fraction, plots=True, **aug,
    )
    try:
        import albumentations
        alb = albumentations.__version__
    except ImportError:
        alb = None
    meta.update({
        "wall_seconds": time.time() - t0,
        "peak_vram_reserved_GB": peak["reserved"] / 1e9, "peak_vram_allocated_GB": peak["allocated"] / 1e9,
        "augmentations": [str(t) for t in aug.get("augmentations", [])] if aug.get("augmentations") else [],
        "geometric_overrides": {k: v for k, v in aug.items() if k != "augmentations"},
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                     "cuda": torch.version.cuda, "albumentations": alb},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "pretrained_sha256": sha256(args.model),
        "split_sha256": sha256(work / "splits.json"),
    })
    (run_dir(work, args.name) / "experiment.json").write_text(json.dumps(meta, indent=1))


def predict(model, paths: dict, imgsz, device):
    """Return {id: [[x1,y1,x2,y2,score], ...]} in original pixels."""
    preds = {}
    for i, p in paths.items():
        r = model.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.5, max_det=300,
                          verbose=False, device=device)[0]
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        sc = b.conf.cpu().numpy() if len(b) else np.zeros(0)
        preds[i] = [[*map(float, xy), float(s)] for xy, s in zip(xyxy, sc)]
    return preds


def gt_recall_breakdown(gts, preds, sev, iou_thr, score_thr):
    """Recall per lesion-size bin and per severity, using the same greedy matching as metrics.py."""
    hit = {}
    for img_id, gt in gts.items():
        gt = np.asarray(gt, float).reshape(-1, 4)
        pr = np.asarray([p for p in preds.get(img_id, []) if p[4] >= score_thr], float).reshape(-1, 5)
        pr = pr[np.argsort(-pr[:, 4])]
        ious, used = box_iou(pr, gt), np.zeros(len(gt), bool)
        for k in range(len(pr)):
            if not len(gt):
                break
            cand = np.where(~used, ious[k], -1)
            j = int(cand.argmax())
            if cand[j] >= iou_thr:
                used[j] = True
        hit[img_id] = used
    out = {}
    for lo, hi, label in SIZE_BINS:
        n = m = 0
        for img_id, gt in gts.items():
            for j, (x1, y1, x2, y2) in enumerate(gt):
                s = np.sqrt((x2 - x1) * (y2 - y1))
                if lo <= s < hi:
                    n += 1; m += bool(hit[img_id][j])
        out[f"recall_{label}"] = m / n if n else None
        out[f"n_{label}"] = n
    if sev:
        for v, label in SEVERITY.items():
            n = m = 0
            for img_id, gt in gts.items():
                for j, s in enumerate(sev.get(img_id, [])[:len(gt)]):
                    if s == v:
                        n += 1; m += bool(hit[img_id][j])
            out[f"recall_{label}"] = m / n if n else None
            out[f"n_{label}"] = n
    return out


def evaluate(gts, preds, sev, thr):
    res = {"AP@0.3": average_precision(gts, preds, 0.3), "AP@0.5": average_precision(gts, preds, 0.5),
           "score_thr": thr,
           "lesion@0.3": detection_metrics(gts, preds, 0.3, thr),
           "lesion@0.5": detection_metrics(gts, preds, 0.5, thr),
           "lesion@0.3_conf0.25": detection_metrics(gts, preds, 0.3, 0.25)}
    res.update(gt_recall_breakdown(gts, preds, sev, 0.3, thr))
    return res


def measure_latency(model, image_paths, imgsz, device, repeats=3, warmup=5):
    """End-to-end ms per image, batch 1: read original PNG, letterbox, forward, NMS, rescale to original."""
    import torch
    for p in image_paths[:warmup]:
        model.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.5, max_det=300, verbose=False, device=device)
    ts = []
    for _ in range(repeats):
        for p in image_paths:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.5, max_det=300, verbose=False, device=device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t0))
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "mean_ms": float(ts.mean()), "p95_ms": float(np.percentile(ts, 95)),
            "n_images": len(image_paths), "repeats": repeats,
            "protocol": "batch 1, original PNG read from disk, warm-up 5, CUDA sync, includes NMS + rescale"}


def eval_run(args):
    import torch
    from ultralytics import YOLO
    work = Path(args.work_dir).resolve()
    rd = run_dir(work, args.name)
    meta = json.loads((rd / "experiment.json").read_text())
    pairs, splits, _ = load_manifest(work)
    gts_all = json.loads((work / "gt_boxes.json").read_text())
    sev_f = work / "gt_severity.json"
    sev_all = json.loads(sev_f.read_text()) if sev_f.exists() else {}
    model = YOLO(str(rd / "weights" / "best.pt"))
    device = 0 if torch.cuda.is_available() else "cpu"
    imgsz, data = meta["imgsz"], meta["data"]

    def cached_preds(split):
        f = rd / f"preds_{split}.json"
        if f.exists() and not args.repredict:
            return json.loads(f.read_text())
        paths = {i: work / data / "images" / split / f"{i}.png" for i in splits[split]}
        p = predict(model, paths, imgsz, device)
        f.write_text(json.dumps(p))
        return p

    # the confidence threshold is always chosen on validation (max lesion-level F1 at IoU 0.3)
    gv = {i: gts_all[i] for i in splits["val"]}
    pv = cached_preds("val")
    thr = best_score_threshold(gv, pv, 0.3)

    split = args.split
    ids = splits[split]
    g = {i: gts_all[i] for i in ids}
    sev = {i: sev_all.get(i, []) for i in ids}
    p = pv if split == "val" else cached_preds(split)
    v = model.val(data=str(work / data / "data.yaml"), split=split, imgsz=imgsz, rect=True,
                  device=device, project=str(rd), name=f"ultra_{split}", exist_ok=True,
                  plots=False, verbose=False)
    lat = measure_latency(model, [pairs[i]["image"] for i in ids], imgsz, device)
    res = {
        "experiment": args.name, **meta, "split": split, "n_images": len(ids),
        "n_lesions": sum(len(x) for x in g.values()),
        "ultralytics_mAP50": float(v.box.map50), "ultralytics_mAP50_95": float(v.box.map),
        "raw": evaluate(g, p, sev, thr),
        "latency": lat, "latency_ms": lat["median_ms"],
        "params_millions": sum(q.numel() for q in model.model.parameters()) / 1e6,
        "strides": [int(s) for s in model.model.stride.tolist()],
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    results_csv = rd / "results.csv"
    if results_csv.exists():
        import csv
        rows = list(csv.DictReader(results_csv.open()))
        res["epochs_trained"] = len(rows)
        res["train_seconds"] = float(rows[-1].get("time", "nan") or "nan") if rows else None
        fit = [float(r["metrics/mAP50-95(B)"]) for r in rows]  # Ultralytics 8.4 checkpoint fitness
        res["best_epoch"] = int(np.argmax(fit)) + 1
    (rd / f"metrics_{split}.json").write_text(json.dumps(res, indent=1))
    if split == "test":  # same keys as the other methods so compare.py can pick it up
        les = res["raw"]
        (rd / "test_metrics.json").write_text(json.dumps({
            "method": f"YOLO11n ({args.name})", "lesion@iou": les["lesion@0.3"],
            "lesion@0.5": les["lesion@0.5"], "AP50": les["AP@0.5"], "AP@0.3": les["AP@0.3"],
            "inference_ms_per_image": res["latency_ms"], "params_millions": res["params_millions"],
        }, indent=1))
    r = res["raw"]
    print(f"[{args.name} | {split}] AP@0.3={r['AP@0.3']:.3f} AP@0.5={r['AP@0.5']:.3f} "
          f"F1@0.3={r['lesion@0.3']['f1']:.3f} R={r['lesion@0.3']['recall']:.3f} "
          f"FP/img={r['lesion@0.3']['fp_per_image']:.2f} mAP50-95={res['ultralytics_mAP50_95']:.3f} "
          f"| {lat['median_ms']:.1f} ms median")


def latency_all(args):
    """Re-measure every listed run in one session on the validation images (written to a separate file)."""
    import torch
    from ultralytics import YOLO
    work = Path(args.work_dir).resolve()
    pairs, splits, _ = load_manifest(work)
    device = 0 if torch.cuda.is_available() else "cpu"
    paths = [pairs[i]["image"] for i in splits["val"]]
    out = {}
    for name in args.names:
        rd = run_dir(work, name)
        meta = json.loads((rd / "experiment.json").read_text())
        model = YOLO(str(rd / "weights" / "best.pt"))
        out[name] = measure_latency(model, paths, meta["imgsz"], device)
        print(name, out[name])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "latency"])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--name", help="experiment id, e.g. E2")
    ap.add_argument("--names", nargs="*", help="runs for latency mode")
    ap.add_argument("--out", default="../results/yolo_latency.json")
    ap.add_argument("--parent", default=None, help="accepted parent experiment id (recorded only)")
    ap.add_argument("--model", default="yolo11n.pt", help="original pretrained checkpoint")
    ap.add_argument("--cfg", default=None, help="local model YAML, e.g. ../configs/yolo11n-p2.yaml (E4)")
    ap.add_argument("--data", default="yolo", help="dataset folder in WORK")
    ap.add_argument("--aug", choices=["default", "radiograph"], default="default")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="ram")
    ap.add_argument("--fraction", type=float, default=1.0, help="<1 for smoke tests")
    ap.add_argument("--seed", type=int, default=522)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--repredict", action="store_true")
    args = ap.parse_args()
    {"train": train, "eval": eval_run, "latency": latency_all}[args.mode](args)


if __name__ == "__main__":
    main()
