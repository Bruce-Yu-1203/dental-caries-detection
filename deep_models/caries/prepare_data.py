"""Step 1: pair DC1000 images with masks, make the shared split, and build the YOLO dataset.

Usage (Colab):
    python -m caries.prepare_data --image-dir /content/DC1000/images \
        --mask-dir /content/DC1000/masks --work-dir /content/drive/MyDrive/syde522/work --inspect

Outputs in --work-dir:
    manifest.json   image/mask pairs + settings
    splits.json     train / val / test ids (share this with the SVM / RF pipeline)
    gt_boxes.json   ground-truth lesion boxes per image, original pixel coordinates
    yolo/           YOLO-format dataset (images/, labels/, data.yaml)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .data import list_images, make_split, mask_to_boxes, pair_images_and_masks, read_mask


def inspect(image_dir, mask_dir, pairs, n=20):
    imgs, masks = list_images(image_dir), list_images(mask_dir)
    print(f"images found: {len(imgs)} | masks found: {len(masks)} | paired: {len(pairs)}")
    if len(pairs) < min(len(imgs), len(masks)):
        print("  unpaired image examples:", [p.name for p in imgs[:3]], "mask examples:", [p.name for p in masks[:3]])
    values, sizes = Counter(), Counter()
    for p in pairs[:n]:
        m = cv2.imread(p["mask"], cv2.IMREAD_UNCHANGED)
        img = cv2.imread(p["image"], cv2.IMREAD_UNCHANGED)
        sizes[(img.shape[:2], m.shape[:2], str(img.dtype))] += 1
        if m.ndim == 3:
            vals = [tuple(v) for v in np.unique(m.reshape(-1, m.shape[-1]), axis=0)[:20].tolist()]
        else:
            vals = np.unique(m)[:20].tolist()
        values.update(map(str, vals))
    print("(image shape, mask shape, dtype) on first", n, "pairs:", dict(sizes))
    print("mask pixel values seen:", dict(values))
    print("-> if masks hold several classes, pick the caries ones with --caries-values; default = every non-zero value")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--test-image-dir", default=None,
                    help="official test images; when given, they form the test split and --image-dir is split into train/val only")
    ap.add_argument("--test-mask-dir", default=None)
    ap.add_argument("--severity-dir", default=None,
                    help="optional multiclass masks (e.g. colors_clean) to record each lesion's severity value")
    ap.add_argument("--test-severity-dir", default=None)
    ap.add_argument("--caries-values", type=int, nargs="*", default=None,
                    help="mask values that count as caries (default: any non-zero)")
    ap.add_argument("--min-area", type=int, default=10, help="drop GT components smaller than this (pixels)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=522)
    ap.add_argument("--skip-empty", action="store_true", help="exclude images whose mask has no caries")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--reuse-split", action="store_true", help="keep an existing splits.json")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    pairs = pair_images_and_masks(args.image_dir, args.mask_dir)
    if not pairs:
        raise SystemExit("No image/mask pairs found. Check the folders and file names.")
    for p in pairs:
        p["source"] = "train"
    test_pairs = []
    if args.test_image_dir:
        test_pairs = pair_images_and_masks(args.test_image_dir, args.test_mask_dir)
        overlap = {p["id"] for p in pairs} & {p["id"] for p in test_pairs}
        if overlap:
            raise SystemExit(f"image ids appear in both train and test folders: {sorted(overlap)[:10]}")
        for p in test_pairs:
            p["source"] = "test"
        pairs = pairs + test_pairs
    if args.inspect:
        inspect(args.image_dir, args.mask_dir, pairs)

    sev_dirs = {"train": args.severity_dir, "test": args.test_severity_dir}
    gt_boxes, gt_sev, kept, empty = {}, {}, [], 0
    for p in pairs:
        m = read_mask(p["mask"], args.caries_values)
        boxes = mask_to_boxes(m, args.min_area)
        if sev_dirs.get(p["source"]):
            gt_sev[p["id"]] = box_severity(Path(sev_dirs[p["source"]]) / Path(p["mask"]).name, m, args.min_area)
        if not boxes:
            empty += 1
            if args.skip_empty:
                continue
        gt_boxes[p["id"]] = boxes
        p["height"], p["width"] = m.shape
        kept.append(p)
    n_les = sum(len(b) for b in gt_boxes.values())
    print(f"kept {len(kept)} images, {n_les} lesions ({empty} images with no caries)")

    split_path = work / "splits.json"
    if args.reuse_split and split_path.exists():
        splits = json.loads(split_path.read_text())
    else:
        if test_pairs:
            tr = [p["id"] for p in kept if p["source"] == "train"]
            splits = make_split(tr, args.val_frac, 0.0, args.seed)
            splits["test"] = sorted(p["id"] for p in kept if p["source"] == "test")
        else:
            splits = make_split([p["id"] for p in kept], args.val_frac, args.test_frac, args.seed)
        split_path.write_text(json.dumps(splits, indent=1))
    print({k: len(v) for k, v in splits.items()})

    config = {k: v for k, v in vars(args).items() if k not in {"inspect", "reuse_split"}}
    (work / "manifest.json").write_text(json.dumps({"config": config, "pairs": kept}, indent=1))
    (work / "gt_boxes.json").write_text(json.dumps(gt_boxes))
    if gt_sev:
        (work / "gt_severity.json").write_text(json.dumps(gt_sev))

    build_yolo(work, {p["id"]: p for p in kept}, splits, gt_boxes)


def box_severity(sev_path: Path, binary: np.ndarray, min_area: int) -> list[int]:
    """Majority multiclass value inside each connected component, same order as mask_to_boxes."""
    sev = cv2.imread(str(sev_path), cv2.IMREAD_UNCHANGED)
    if sev is None or sev.shape[:2] != binary.shape:
        return []
    if sev.ndim == 3:
        sev = sev[..., :3].max(axis=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i][4] >= min_area:
            vals = sev[labels == i]
            vals = vals[vals > 0]
            out.append(int(np.bincount(vals).argmax()) if len(vals) else 0)
    return out


def build_yolo(work: Path, pairs: dict, splits: dict, gt_boxes: dict):
    root = work / "yolo"
    for split, ids in splits.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in ids:
            p = pairs[i]
            src = Path(p["image"])
            dst = root / "images" / split / f"{i}{src.suffix.lower()}"
            if not dst.exists():
                try:
                    os.symlink(src.resolve(), dst)
                except OSError:
                    shutil.copy(src, dst)
            H, W = p["height"], p["width"]
            lines = []
            for x1, y1, x2, y2 in gt_boxes[i]:
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                lines.append(f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            (root / "labels" / split / f"{i}.txt").write_text("\n".join(lines))
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: caries\n"
    )
    print("YOLO dataset written to", root)


if __name__ == "__main__":
    main()
