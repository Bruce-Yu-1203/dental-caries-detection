"""Collect every */test_metrics.json under the work dir into one results table (CSV + printout).

The SVM / RF pipeline can drop its own test_metrics.json (same keys) into e.g. WORK/svm/
and it will appear in the same table.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()
    work = Path(args.work_dir)
    rows = []
    for f in sorted(work.glob("*/test_metrics.json")):
        r = json.loads(f.read_text())
        les = r["lesion@iou"]
        rows.append({
            "method": r["method"],
            "precision": les["precision"], "recall": les["recall"], "f1": les["f1"],
            "fp_per_image": les["fp_per_image"], "match_iou": les["iou_thr"],
            "AP50": r.get("AP50"), "dice": r.get("dice_pooled"), "iou_pix": r.get("iou_pooled"),
            "ms_per_image": r.get("inference_ms_per_image"), "params_M": r.get("params_millions"),
        })
    if not rows:
        raise SystemExit("no */test_metrics.json found")
    keys = list(rows[0])
    with open(work / "results_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else ("-" if v is None else str(v))
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(fmt(r[k]) for k in keys))
    print("saved", work / "results_table.csv")


if __name__ == "__main__":
    main()
