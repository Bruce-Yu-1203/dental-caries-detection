"""Dataset discovery, mask handling and the shared train/val/test split for DC1000.

Every method in the project (SVM, Random Forest, YOLO, U-Net) should read the same
`splits.json` written by `prepare_data.py`, so the comparison uses identical images.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# Suffixes that are stripped from mask file names so "001_mask.png" pairs with "001.jpg".
MASK_SUFFIX_RE = re.compile(r"([_\-\s]?(mask|label|labels|gt|seg|annotation))+$", re.I)


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."))


def _key(p: Path) -> str:
    return MASK_SUFFIX_RE.sub("", p.stem).lower()


def pair_images_and_masks(image_dir: str | Path, mask_dir: str | Path) -> list[dict]:
    """Pair images with masks by file name (ignoring extension and a _mask/_label suffix)."""
    images = {_key(p): p for p in list_images(image_dir)}
    masks = {_key(p): p for p in list_images(mask_dir)}
    pairs = [
        {"id": k, "image": str(images[k]), "mask": str(masks[k])}
        for k in sorted(images.keys() & masks.keys())
    ]
    return pairs


def read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:  # 16-bit radiographs -> 8-bit
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def read_mask(path: str | Path, caries_values: list[int] | None = None) -> np.ndarray:
    """Return a binary uint8 mask (1 = caries).

    `caries_values=None` treats every non-zero pixel as caries, which turns a multiclass
    label map (e.g. shallow / medium / deep caries) into a single caries class. Pass a list
    of label values to keep only some classes. RGB masks count any non-black pixel.
    """
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    if caries_values is None:
        return (m > 0).astype(np.uint8)
    return np.isin(m, caries_values).astype(np.uint8)


def mask_to_boxes(mask: np.ndarray, min_area: int = 0) -> list[list[float]]:
    """Connected components of a binary mask -> [x1, y1, x2, y2] boxes (pixel coords)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
    return boxes


def prob_to_scored_boxes(prob: np.ndarray, thr: float = 0.5, min_area: int = 0) -> list[list[float]]:
    """Segmentation probability map -> [x1, y1, x2, y2, score] per connected component.

    The score is the mean probability inside the component, so U-Net output can be ranked
    and evaluated with the same detection metrics as YOLO (precision/recall/F1/AP).
    """
    binary = (prob >= thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    sums = np.bincount(labels.ravel(), weights=prob.ravel(), minlength=n)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        score = float(sums[i] / area)
        out.append([float(x), float(y), float(x + w), float(y + h), score])
    return out


def make_split(ids: list[str], val_frac=0.15, test_frac=0.15, seed=522) -> dict[str, list[str]]:
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test, n_val = round(n * test_frac), round(n * val_frac)
    return {
        "test": sorted(ids[:n_test]),
        "val": sorted(ids[n_test:n_test + n_val]),
        "train": sorted(ids[n_test + n_val:]),
    }


def load_manifest(work_dir: str | Path) -> tuple[dict[str, dict], dict[str, list[str]], dict]:
    """Return (pairs_by_id, splits, config) written by prepare_data.py."""
    work_dir = Path(work_dir)
    manifest = json.loads((work_dir / "manifest.json").read_text())
    splits = json.loads((work_dir / "splits.json").read_text())
    pairs = {p["id"]: p for p in manifest["pairs"]}
    return pairs, splits, manifest["config"]
