"""Lesion-level metrics shared by all four methods.

Predictions and ground truth are boxes in ORIGINAL image pixel coordinates:
    gts   = {image_id: [[x1, y1, x2, y2], ...]}
    preds = {image_id: [[x1, y1, x2, y2, score], ...]}

A prediction is a true positive when it overlaps a not-yet-matched ground-truth lesion
with box IoU >= `iou_thr` (greedy matching, highest score first). The classical
SVM / Random Forest sliding-window pipelines can produce the same format and reuse
`detection_metrics` directly, which keeps the comparison fair.
"""
from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, :4], np.asarray(b, float)[:, :4]
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _match_all(gts, preds, iou_thr):
    """Return list of (score, is_tp) over all predictions, plus total GT count."""
    records, n_gt = [], 0
    for img_id, gt in gts.items():
        gt = np.asarray(gt, float).reshape(-1, 4)
        pr = np.asarray(preds.get(img_id, []), float).reshape(-1, 5)
        n_gt += len(gt)
        order = np.argsort(-pr[:, 4])
        pr = pr[order]
        ious = box_iou(pr, gt)
        used = np.zeros(len(gt), bool)
        for i in range(len(pr)):
            j = -1
            if len(gt):
                cand = np.where(~used, ious[i], -1)
                j = int(cand.argmax())
                if cand[j] < iou_thr:
                    j = -1
            if j >= 0:
                used[j] = True
            records.append((pr[i, 4], j >= 0))
    return records, n_gt


def average_precision(gts, preds, iou_thr=0.5) -> float:
    """VOC-style all-point interpolated AP for a single class (caries)."""
    records, n_gt = _match_all(gts, preds, iou_thr)
    if n_gt == 0:
        return float("nan")
    if not records:
        return 0.0
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[1], precision, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def filter_scores(preds, score_thr):
    return {k: [p for p in v if p[4] >= score_thr] for k, v in preds.items()}


def detection_metrics(gts, preds, iou_thr=0.3, score_thr=0.0) -> dict:
    """Lesion-level precision, recall, F1 and false positives per image."""
    preds = filter_scores(preds, score_thr)
    records, n_gt = _match_all(gts, preds, iou_thr)
    tp = sum(r[1] for r in records)
    fp = len(records) - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou_thr": iou_thr, "score_thr": score_thr,
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "fp_per_image": fp / max(len(gts), 1),
    }


def best_score_threshold(gts, preds, iou_thr=0.3) -> float:
    """Pick the score threshold that maximises lesion-level F1 (use on the VAL split only)."""
    scores = sorted({round(p[4], 4) for v in preds.values() for p in v})
    if not scores:
        return 0.0
    cands = np.unique(np.quantile(scores, np.linspace(0, 1, min(len(scores), 101))))
    best = max(cands, key=lambda t: detection_metrics(gts, preds, iou_thr, t)["f1"])
    return float(best)


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, int, int, int]:
    """Per-image Dice and IoU for binary masks. Also returns (inter, pred_sum, gt_sum) for pooling."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = int((pred & gt).sum())
    ps, gs = int(pred.sum()), int(gt.sum())
    union = ps + gs - inter
    dice = 2 * inter / (ps + gs) if ps + gs else 1.0
    iou = inter / union if union else 1.0
    return dice, iou, inter, ps, gs
