"""E3 sanity check: are the radiograph transforms applied in training only, and is Mosaic still on?

    python -m caries.check_aug --work-dir WORK --imgsz 1920 --n 200 --out ../results/e3_aug_check

Builds the training and validation datasets the same way Ultralytics' DetectionTrainer does, counts
how often RandomGamma / GaussianBlur fire on training samples (by wrapping their `apply` in this
process only), checks that the validation pipeline contains no Albumentations / Mosaic, and saves a
few augmented training samples with their boxes drawn.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .yolo import RADIOGRAPH_GEOM, radiograph_albumentations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="../results/e3_aug_check")
    args = ap.parse_args()

    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.augment import Albumentations, Mosaic, RandomPerspective
    from ultralytics.data.utils import check_det_dataset

    work = Path(args.work_dir).resolve()
    data = check_det_dataset(str(work / "yolo" / "data.yaml"))
    cfg = get_cfg(overrides=dict(imgsz=args.imgsz, single_cls=True, augmentations=radiograph_albumentations(),
                                 **RADIOGRAPH_GEOM))
    train_ds = build_yolo_dataset(cfg, data["train"], 4, data, mode="train")
    val_ds = build_yolo_dataset(cfg, data["val"], 4, data, mode="val", rect=True)

    def find(ds, cls):
        out = []
        def walk(t):
            if isinstance(t, cls):
                out.append(t)
            for c in getattr(t, "transforms", []) if not isinstance(t, Albumentations) else []:
                walk(c)
        walk(ds.transforms)
        return out

    alb = find(train_ds, Albumentations)[0]
    mosaic = find(train_ds, Mosaic)[0]
    persp = find(train_ds, RandomPerspective)[0]
    # per-transform firing rate: each configured transform alone on a real training image
    import albumentations as A
    probe = cv2.imread(str(Path(data["train"]) / sorted(p.name for p in Path(data["train"]).glob("*.png"))[0]))
    counts = {}
    for t in alb.transform.transforms:
        one = A.Compose([t])
        counts[type(t).__name__] = sum(not np.array_equal(one(image=probe)["image"], probe) for _ in range(500)) / 500
    step = {"calls": 0, "image_changed": 0}
    orig_call = Albumentations.__call__
    def call(self, labels):
        before = labels["img"].copy()
        res = orig_call(self, labels)
        step["calls"] += 1
        step["image_changed"] += not np.array_equal(before, res["img"])
        return res
    Albumentations.__call__ = call

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for k in range(args.n):
        s = train_ds[int(rng.integers(len(train_ds)))]
        if k < 4:
            img = s["img"].permute(1, 2, 0).numpy().copy()
            h, w = img.shape[:2]
            for (cx, cy, bw, bh) in s["bboxes"].numpy():
                x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.imwrite(str(out / f"train_sample_{k}.jpg"), cv2.resize(img, None, fx=0.5, fy=0.5))

    report = {
        "train_samples": args.n,
        "albumentations_in_train": [str(t) for t in alb.transform.transforms],
        "albumentations_step": step, "single_transform_fire_rate_500_trials": counts,
        "mosaic_p": mosaic.p, "rotation_degrees": persp.degrees, "translate": persp.translate, "scale": persp.scale,
        "val_has_albumentations": bool(find(val_ds, Albumentations)), "val_has_mosaic": bool(find(val_ds, Mosaic)),
        "val_transforms": str(val_ds.transforms),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
