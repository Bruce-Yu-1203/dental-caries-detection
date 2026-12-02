"""Active YOLO experiment registry (YOLO_DC1000_Final_Experiment_Plan.md). Finished runs are skipped.

    python run_experiments.py --work-dir ../data/processed/work --only E2

Progressive optimisation: each run records its accepted parent. Every run starts from the original
pretrained yolo11n.pt; E4 transfers compatible tensors into the P2 model. Parents for E3/E4 are set
from the accepted configuration once the previous step has been reviewed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# name: dict of yolo.py train arguments (+ parent for the record)
EXPERIMENTS = {
    "E0": dict(imgsz=640, aug="default", parent=None),            # baseline (completed, preserved)
    "E1": dict(imgsz=1280, aug="default", parent="E0"),           # 1280 input (completed, preserved)
    # 1920 at batch 8 overflowed the 12 GB card into shared memory (~10x slower), so E2 uses batch 4
    # (nbs 64 keeps the effective batch via gradient accumulation; BatchNorm statistics still differ).
    # E1_b4 is the matched 1280 control at batch 4, so the 1920 effect is not confounded with batch size.
    "E2": dict(imgsz=1920, aug="default", parent="E1", batch=4),  # 1920 input
    "E1_b4": dict(imgsz=1280, aug="default", parent="E1", batch=4),  # matched control for E2
    # E2 retained (+0.061 AP@0.3 over the matched 1280/batch-4 control) -> E3 parent = E2
    "E3": dict(imgsz=1920, aug="radiograph", parent="E2", batch=4),  # Kunt-style radiograph augmentation
    # E3 rejected (AP@0.3 equal to E2, lower AP@0.5 / mAP50-95 / small-lesion recall) -> E4 parent = E2
    "E4": dict(imgsz=1920, aug="default", parent="E2", batch=4, cfg="../configs/yolo11n-p2.yaml"),  # + P2 branch
    # E4 rejected -> accepted configuration = E2. Seed repeats (training seed only; split unchanged):
    "E1_b4_s43": dict(imgsz=1280, aug="default", parent="E1_b4", batch=4, seed=43),
    "E1_b4_s44": dict(imgsz=1280, aug="default", parent="E1_b4", batch=4, seed=44),
    "E2_s43": dict(imgsz=1920, aug="default", parent="E2", batch=4, seed=43),
    "E2_s44": dict(imgsz=1920, aug="default", parent="E2", batch=4, seed=44),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--only", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    for name in args.only:
        cfg = EXPERIMENTS[name]
        rd = Path(args.work_dir) / "yolo_runs" / name
        common = [sys.executable, "-m", "caries.yolo"]
        if not (rd / "experiment.json").exists():
            cmd = common + ["train", "--work-dir", args.work_dir, "--name", name, "--batch", str(cfg.get("batch", args.batch)),
                            "--imgsz", str(cfg["imgsz"]), "--aug", cfg["aug"]]
            if cfg.get("parent"):
                cmd += ["--parent", cfg["parent"]]
            if cfg.get("seed") is not None:
                cmd += ["--seed", str(cfg["seed"])]
            if cfg.get("cfg"):
                cmd += ["--cfg", cfg["cfg"]]
            subprocess.run(cmd, check=True)
        if not (rd / "metrics_val.json").exists():
            subprocess.run(common + ["eval", "--work-dir", args.work_dir, "--name", name], check=True)


if __name__ == "__main__":
    main()
