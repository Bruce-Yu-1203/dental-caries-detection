"""Build the active YOLO comparison table (validation split) from yolo_runs/<id>/metrics_val.json.

    python -m caries.yolo_table --work-dir WORK --runs E0 E1 E2 --decisions E2=retained

Writes results/yolo_experiments.csv and results/yolo_experiments.md. Only listed runs appear.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def peak_from_log(work: Path, name: str):
    f = work / f"run_log_{name}.txt"
    if not f.exists():
        return None
    vals = [float(x) for x in re.findall(r"\d+/\d+\s+([\d.]+)G", f.read_text(encoding="utf-8", errors="ignore"))]
    return max(vals) if vals else None


def row(work: Path, name: str, decision: str, latency: dict):
    rd = work / "yolo_runs" / name
    m = json.loads((rd / "metrics_val.json").read_text())
    e = json.loads((rd / "experiment.json").read_text())
    r = m["raw"]
    L = r["lesion@0.3"]
    peak = e.get("peak_vram_reserved_GB") or peak_from_log(work, name)
    lat = latency.get(name, {}).get("median_ms", m.get("latency", {}).get("median_ms", m.get("latency_ms")))
    pct = lambda v: None if v is None else round(100 * v, 1)
    return {
        "ID": name, "parent": e.get("parent") or ("E0" if name == "E1" else "-"),
        "imgsz": e["imgsz"], "augmentation": e.get("aug", "default"),
        "heads": "P2-P5" if e.get("cfg") else "P3-P5",
        "AP@0.3": round(r["AP@0.3"], 3), "AP@0.5": round(r["AP@0.5"], 3),
        "mAP50": round(m["ultralytics_mAP50"], 3), "mAP50-95": round(m["ultralytics_mAP50_95"], 3),
        "P": round(L["precision"], 3), "R": round(L["recall"], 3), "F1": round(L["f1"], 3),
        "FP/img": round(L["fp_per_image"], 2), "thr": round(r["score_thr"], 3),
        "R<16px%": pct(r.get("recall_<16px")), "R16-32px%": pct(r.get("recall_16-32px")),
        "R>=32px%": pct(r.get("recall_>=32px")),
        "R_superficial%": pct(r.get("recall_superficial")), "R_medium%": pct(r.get("recall_medium")),
        "R_deep%": pct(r.get("recall_deep")),
        "params_M": round(m["params_millions"], 2), "latency_ms_median": None if lat is None else round(lat, 1),
        "peak_VRAM_GB": None if peak is None else round(peak, 2), "batch": e.get("batch"),
        "epochs": m.get("epochs_trained"), "train_min": None if m.get("train_seconds") is None else round(m["train_seconds"] / 60, 1),
        "decision": decision,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--decisions", nargs="*", default=[], help="ID=text")
    ap.add_argument("--latency", default="../results/yolo_latency.json")
    ap.add_argument("--out", default="../results/yolo_experiments")
    args = ap.parse_args()
    work = Path(args.work_dir).resolve()
    dec = dict(d.split("=", 1) for d in args.decisions)
    lat_f = Path(args.latency)
    latency = json.loads(lat_f.read_text()) if lat_f.exists() else {}
    rows = [row(work, n, dec.get(n, ""), latency) for n in args.runs]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("-" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
    out.with_suffix(".md").write_text(
        "# YOLO experiments (validation split, 74 images / 559 lesions)\n\n"
        "Lesion-level metrics from deep_models/caries/metrics.py at IoU 0.3 unless noted; threshold chosen on "
        "validation (max F1). Recall columns at that threshold. Latency: end-to-end median ms per image, batch 1.\n\n"
        + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
