"""U-Net for pixel-level caries segmentation on panoramic radiographs.

Train:     python -m caries.unet train --work-dir WORK
Evaluate:  python -m caries.unet test  --work-dir WORK

Design choices (explain these in the paper, not the code):
  * Images are rescaled to a fixed height (default 768 px, aspect ratio kept) and CLAHE
    contrast enhancement is applied, because early lesions are low-contrast.
  * Training uses 512x512 random crops; most crops are centred on a lesion because
    caries cover a tiny fraction of each PAN (class imbalance).
  * Loss = BCE + Dice. ResNet-34 encoder pretrained on ImageNet (segmentation_models_pytorch).
  * Inference runs on the whole rescaled image (fully convolutional), then the
    probability map is resized back to the original resolution.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import load_manifest, prob_to_scored_boxes, read_gray, read_mask
from .metrics import average_precision, best_score_threshold, detection_metrics, dice_iou


# ---------------------------------------------------------------- preprocessing
def preprocess(img: np.ndarray, height: int, clahe: bool = True) -> np.ndarray:
    h, w = img.shape
    new_w = int(round(w * height / h))
    img = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return img


def resize_mask(mask: np.ndarray, height: int) -> np.ndarray:
    h, w = mask.shape
    return cv2.resize(mask, (int(round(w * height / h)), height), interpolation=cv2.INTER_NEAREST)


class CariesDataset(Dataset):
    def __init__(self, items, height, crop, train, pos_frac=0.7, clahe=True, caries_values=None):
        self.train, self.crop, self.pos_frac = train, crop, pos_frac
        self.ids, self.images, self.masks = [], [], []
        for it in items:  # cache rescaled arrays in RAM (~1 MB per image)
            self.ids.append(it["id"])
            self.images.append(preprocess(read_gray(it["image"]), height, clahe))
            self.masks.append(resize_mask(read_mask(it["mask"], caries_values), height))
        self.fg = [np.argwhere(m > 0) for m in self.masks]

    def __len__(self):
        return len(self.ids)

    def _crop(self, idx):
        img, m = self.images[idx], self.masks[idx]
        H, W = img.shape
        c = self.crop
        if len(self.fg[idx]) and random.random() < self.pos_frac:
            cy, cx = self.fg[idx][random.randrange(len(self.fg[idx]))]
            y0 = int(np.clip(cy - random.randint(c // 8, 7 * c // 8), 0, max(H - c, 0)))
            x0 = int(np.clip(cx - random.randint(c // 8, 7 * c // 8), 0, max(W - c, 0)))
        else:
            y0, x0 = random.randint(0, max(H - c, 0)), random.randint(0, max(W - c, 0))
        img, m = img[y0:y0 + c, x0:x0 + c], m[y0:y0 + c, x0:x0 + c]
        if img.shape != (c, c):  # image smaller than crop
            ph, pw = c - img.shape[0], c - img.shape[1]
            img = np.pad(img, ((0, ph), (0, pw)))
            m = np.pad(m, ((0, ph), (0, pw)))
        return img, m

    def __getitem__(self, idx):
        if not self.train:
            img, m = self.images[idx], self.masks[idx]
        else:
            img, m = self._crop(idx)
            if random.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            img = img.astype(np.float32)
            if random.random() < 0.8:  # brightness / contrast / gamma jitter
                img = img * random.uniform(0.85, 1.15) + random.uniform(-15, 15)
                img = 255 * (np.clip(img, 0, 255) / 255) ** random.uniform(0.8, 1.25)
        img = np.ascontiguousarray(img, np.float32) / 255.0
        return torch.from_numpy(img)[None], torch.from_numpy(np.ascontiguousarray(m, np.float32))[None]


# ---------------------------------------------------------------- model / loss
def build_model(encoder="resnet34", pretrained=True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=1, classes=1)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def loss_fn(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def predict_full(model, img_t: torch.Tensor, device) -> np.ndarray:
    """img_t (1,1,H,W) -> probability map (H,W). Pads to a multiple of 32."""
    _, _, H, W = img_t.shape
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = F.pad(img_t.to(device), (0, pw, 0, ph), mode="reflect")
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, 0, :H, :W].cpu().numpy()


# ---------------------------------------------------------------- train
def train(args):
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    pairs, splits, cfg = load_manifest(args.work_dir)
    cv = cfg.get("caries_values")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.work_dir) / "unet"
    out.mkdir(exist_ok=True)

    tr = CariesDataset([pairs[i] for i in splits["train"]], args.height, args.crop, True, clahe=not args.no_clahe, caries_values=cv)
    va = CariesDataset([pairs[i] for i in splits["val"]], args.height, args.crop, False, clahe=not args.no_clahe, caries_values=cv)
    # several random crops per image per epoch
    sampler = torch.utils.data.RandomSampler(tr, replacement=True, num_samples=len(tr) * args.crops_per_image)
    dl = DataLoader(tr, batch_size=args.batch, sampler=sampler, num_workers=args.workers, drop_last=True)

    model = build_model(args.encoder, not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, history, bad = -1.0, [], 0
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        model.eval()
        inter = psum = gsum = 0
        for i in range(len(va)):
            x, y = va[i]
            prob = predict_full(model, x[None], device)
            _, _, a, b, c = dice_iou(prob >= 0.5, y[0].numpy() > 0)
            inter, psum, gsum = inter + a, psum + b, gsum + c
        val_dice = 2 * inter / max(psum + gsum, 1)
        history.append({"epoch": ep, "train_loss": tot / len(dl), "val_dice": val_dice, "sec": time.time() - t0})
        print(f"epoch {ep:3d}  loss {tot / len(dl):.4f}  val Dice {val_dice:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if val_dice > best:
            best, bad = val_dice, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping"); break
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"best val Dice {best:.4f} -> {out / 'best.pt'}")


# ---------------------------------------------------------------- test
def run_split(model, items, a, device, cv, min_area):
    """Return per-image scored boxes (orig coords), pixel stats, and timings."""
    preds, pix, times = {}, [], []
    for it in items:
        img = read_gray(it["image"]); gt = read_mask(it["mask"], cv)
        H, W = img.shape
        x = torch.from_numpy(preprocess(img, a["height"], not a["no_clahe"]).astype(np.float32) / 255)[None, None]
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        prob = predict_full(model, x, device)
        if device.type == "cuda": torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
        preds[it["id"]] = prob_to_scored_boxes(prob, 0.5, min_area)
        pix.append(dice_iou(prob >= 0.5, gt))
    return preds, pix, times


def test(args):
    pairs, splits, cfg = load_manifest(args.work_dir)
    cv, min_area = cfg.get("caries_values"), cfg.get("min_area", 10)
    gts = json.loads((Path(args.work_dir) / "gt_boxes.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.work_dir) / "unet"
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    a = ck["args"]
    model = build_model(a["encoder"], pretrained=False).to(device).eval()
    model.load_state_dict(ck["model"])
    n_params = sum(p.numel() for p in model.parameters())

    # warm-up so timings exclude CUDA initialisation
    dummy = torch.zeros(1, 1, a["height"], a["height"] * 2)
    for _ in range(3):
        predict_full(model, dummy, device)

    # choose the component score threshold on VAL (max lesion F1), then apply it to TEST
    val_preds, _, _ = run_split(model, [pairs[i] for i in splits["val"]], a, device, cv, min_area)
    thr = best_score_threshold({i: gts[i] for i in splits["val"]}, val_preds, args.iou)

    test_ids = splits["test"]
    preds, pix, times = run_split(model, [pairs[i] for i in test_ids], a, device, cv, min_area)
    g = {i: gts[i] for i in test_ids}
    inter = sum(p[2] for p in pix); psum = sum(p[3] for p in pix); gsum = sum(p[4] for p in pix)
    has_gt = [p for p in pix if p[4] > 0]
    res = {
        "method": "U-Net (ResNet-34)",
        "n_test_images": len(test_ids), "n_test_lesions": sum(len(v) for v in g.values()),
        "score_thr_from_val": thr,
        "lesion@iou": detection_metrics(g, preds, args.iou, thr),
        "lesion@0.5": detection_metrics(g, preds, 0.5, thr),
        "AP50": average_precision(g, preds, 0.5),
        f"AP@{args.iou}": average_precision(g, preds, args.iou),
        "dice_pooled": 2 * inter / max(psum + gsum, 1),
        "iou_pooled": inter / max(psum + gsum - inter, 1),
        "dice_mean_per_image": float(np.mean([p[0] for p in has_gt])) if has_gt else float("nan"),
        "iou_mean_per_image": float(np.mean([p[1] for p in has_gt])) if has_gt else float("nan"),
        "inference_ms_per_image": 1000 * float(np.mean(times)),
        "params_millions": n_params / 1e6,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    (out / "test_predictions.json").write_text(json.dumps(preds))
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--crops-per-image", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--seed", type=int, default=522)
    ap.add_argument("--iou", type=float, default=0.3, help="box IoU for a lesion to count as found")
    args = ap.parse_args()
    train(args) if args.mode == "train" else test(args)


if __name__ == "__main__":
    main()
