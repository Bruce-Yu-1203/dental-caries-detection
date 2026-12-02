# SYDE 522 — YOLO DC1000 final experiment plan

## 1. Scope and reset

Evaluate three practical, literature-inspired improvements to YOLO11n for single-class lesion localization on panoramic radiographs (PANs): input resolution, radiograph-specific augmentation, and a stride-4 P2 detection branch. This is empirical evaluation, not exact reproduction or clinical validation. This plan supersedes all earlier YOLO plans.

Preserve completed E0 and E1 exactly (weights, configuration, predictions, logs, metrics, code needed to reproduce them). Remove obsolete post-E1 YOLO experiments from the active experiment tree, tables and configuration registry, including CLAHE, intensity normalization, old PAN augmentation variants, sharpening, nested-box removal and associated old outputs. Before removal, inventory exact paths, verify ownership and dependencies, and save a recoverable backup outside the active runs directory. Delete only explicitly identified obsolete YOLO artifacts; do not delete shared scripts, raw data, splits, pretrained weights, other group members' work, or unrelated files. Do not use broad globs, git reset --hard or git clean. If ownership is unclear, leave the file intact and report it. Do not delete E0/E1 even if they share directories with old experiments. Keep a cleanup manifest. Old results must not appear in the new active experiment table or influence selection.

## 2. Experiment matrix

| ID | Change relative to accepted parent | New training | Reference |
|---|---|---|---|
| E0 | YOLO11n, original images, 640, default augmentation | Already complete | Ultralytics YOLO11 |
| E1 | 1280 input | Already complete | [8] |
| E2 | 1920 input, otherwise E1 | Yes | [8] |
| E3 | Radiograph-specific augmentation; retain Mosaic and scale | Yes | [6] |
| E4 | Add P2/4 detection branch; retain P3/8, P4/16, P5/32 | Yes | [9] |
| Final | Freeze accepted configuration, robustness/ablation, independent test | As specified below | Shared protocol |

Nominal path: E1 -> E2 -> E3 -> E4. E3 uses accepted E2 (otherwise E1); E4 uses accepted E3 (otherwise latest accepted parent). Thus 1920 is the requested E2 candidate, not a guarantee that all later runs use it. Record actual parent and config for each run. Do not silently change the resolution. Each new model starts from original YOLO11n pretrained weights, not previous best.pt. E4 transfers compatible weights only. No CLAHE, normalization, tiling, ensemble, custom loss, attention, sharpening, or nested-box removal. Confidence threshold selection remains common evaluation, not a new optimization.

Historical user-reported validation values (verify stored artifacts): E0 AP30=.276, AP50=.191, mAP50=.189, mAP50-95=.077, F1=.35, small recall=1.8%, shallow recall=9.6%; E1 AP30=.481, AP50=.376, mAP50=.361, mAP50-95=.171, F1=.498, small recall=15%, shallow recall=24%. Do not regenerate these numbers or overwrite old runs.

## 3. Repository and shared protocol audit

Read existing `deep_models/caries/prepare_data.py`, `deep_models/caries/metrics.py`, current YOLO scripts/configs and E0/E1 saved arguments; inspect dataset README files, split manifest and image/label correspondence. Reuse existing group code rather than build a parallel pipeline. Expected shared split: 70/15/15, split seed 522, lesion IoU matching threshold 0.3; verify actual manifests and retain exact existing assignments. Reported train=419, validation=74 images and 559 validation lesions; verify rather than assume. Never regenerate split with training seed. Preserve lesion severity metadata and original-coordinate boxes; do not remove small lesions. Use original unenhanced images. Check duplicate/patient overlap if identifiers exist, and avoid changing annotation semantics. No test evaluation or visual inspection for optimization.

Record installed Ultralytics, PyTorch, CUDA, Albumentations and GPU versions, checkpoint hash, training seed, effective optimizer and LR schedule, batch, nbs/accumulation, AMP, workers, epochs, patience, augmentations (including optional automatic Albumentations), rect settings, and checkpoint selection rule. Use saved E1 config as source of truth. Keep software version fixed unless essential; document changes. Reuse original pretrained weights. Match optimizer, LR, epoch cap, early stopping and selection criteria. If optimizer=auto resolves differently, log effective settings and consider matched control. Keep split seed distinct from training seed (expected 42). Do not change training resolution dynamically or enable multi-scale training unless already used by E1.

## 4. E2 — 1920 input resolution

Research motivation: Panyarak et al. [8] studied 640 vs 1280 for bitewing caries detection. Overall mAP did not differ significantly; some early-lesion classes benefited at IoU .5. Our 1920 setting is a DC1000-specific extrapolation, not a reproduced paper setting. E1's observed gain motivates another resolution increase. With representative width 2943 and median lesion 17x21, sizes are ~3.7x4.6 at 640, 7.4x9.1 at 1280 and 11.1x13.7 at 1920, assuming aspect-preserving scaling by width. 1920 has 2.25x the nominal input area of 1280. This does not predict AP.

Implementation: clone saved E1 config; change imgsz to 1920 only. Use original images, standard YOLO11n and the same default augmentation. Keep rect=False for training if that is E1 behavior (rect may disable Mosaic); use matching rectangular validation/inference protocol and verify effective shapes. Do not resize raw dataset permanently. Preserve aspect ratio and use stride-aligned letterbox.

GPU smoke test on train/val only: RTX 3080 Ti capacity must be verified; try E1 batch first, then smaller batch (e.g. 8,4,2,1) if OOM. Record actual peak VRAM, batch, effective accumulation and optimizer. Preserve effective batch where supported; gradient accumulation does not make BatchNorm identical. If physical batch changes materially, consider a matched 1280 control with same batch before attributing effects entirely to resolution. Do not overwrite E1. If 1920 cannot run even with a practical small batch, stop and report; 1600 fallback requires explicit approval and distinct run ID. Validate one epoch/forward-backward before full training. Report AP, size recall and latency; do not select by speed alone unless AP differences are negligible.

## 5. E3 — Radiograph-specific augmentation (Mosaic retained)

Reference [6], preprocessing and augmentation section, PDF page 4: Kunt et al. used horizontal/vertical flips, up to 10% translation, up to 10 degrees rotation, Gaussian blur (reported sigma 7–31 px), gamma 0.6–1.4. Rotation, blur and gamma p=.3; others p=.5. Their study used bitewings. Our policy is an adaptation for full PAN and tiny lesions, not exact reproduction. No deterministic preprocessing.

| Transform | E3 policy |
|---|---|
| Mosaic | Keep accepted parent's actual probability and close_mosaic schedule (normally 1.0 and final 10 epochs); never disable for entire run |
| Random scale | Keep parent value |
| Horizontal flip | Keep parent value (normally .5) |
| Vertical flip | 0 |
| Translation | Keep parent value (normally .1) |
| Rotation | degrees=10 (native YOLO sampling; not claiming paper's separate p=.3 gate) |
| Gamma | gamma exponent uniform [.6,1.4], p=.3 |
| Gaussian blur | mild 3x3 kernel, sigma roughly .3–1.0 px, p=.1 |
| HSV, mixup, other native transforms | Keep parent values |

Rationale: gamma models exposure variation, small rotation models positioning, mild blur models imaging variation; the original strong blur risks erasing tiny lesions. Mosaic remains enabled to preserve training diversity. The E3 bundle is a single policy-level intervention, not proof of each transform's individual contribution.

Use native Ultralytics arguments for geometric transforms. For gamma and blur, inspect the installed version for supported custom Albumentations list (`augmentations`); API availability varies. Use image-only transforms, e.g. A.RandomGamma(gamma_limit=(60,140), p=.3), A.GaussianBlur(blur_limit=(3,3), sigma_limit=(.3,1.), p=.1), after verifying installed signatures and exponent semantics. Custom list may replace automatic default Albumentations; preserve equivalent preexisting transforms or explicitly document replacement, and avoid duplicate blur. If unsupported, implement a minimal local trainer/dataset adapter injecting image-only transforms into training pipeline; no global site-packages patch, no unverified monkey patch, no duplicated dataset. Keep geometric box transforms handled by YOLO. No validation/test augmentations or TTA. Ensure random seed controls added transforms as far as library permits. Save resolved config, transform order and probabilities. Inspect train-only augmented examples and box overlays, verify gamma/blur actually fire and Mosaic still active before close_mosaic. Compare E3 to its accepted parent.

## 6. E4 — P2 detection head

Reference [9], Zhang and Liu (2026), YOLO-ASPE: adds P2 to YOLO11n for small caries. Paper reports its P2-only ablation improved mAP50 by 6.8 percentage points and recall by 5.9 points on its dataset. This is not a prediction for DC1000. Borrow only four-scale detection, not SSFF, SE attention or EIoU loss. Our standard YOLO11 neck blocks are an implementation adaptation.

Inspect installed stock `yolo11.yaml` and layer graph. Create a local YAML with nano scale and dataset nc=1. Preserve backbone and standard P3/P4/P5 outputs. From neck P3 (stride 8), upsample 2x, concatenate with backbone stride-4 P2 feature, fuse using native C3k2 or compatible existing block. Feed P2 plus P3/P4/P5 into Detect in increasing stride order. Prefer append-only side branch before Detect, preserving other feature paths and layer indices where possible; a full bottom-up PAN rebuild is not necessary and would introduce more changes. Derive actual indices from installed YAML rather than assume numbers. Keep model depth/width scale n, original loss and training policy. No custom Python layer needed. Example conceptual graph:

```
Backbone P2 (stride 4) -----------+
                                 Concat -> C3k2 -> P2 Detect input
Neck P3 (stride 8) -> Upsample ---+
Neck P3 -------------------------------> P3 Detect input
Neck P4 -------------------------------> P4 Detect input
Neck P5 -------------------------------> P5 Detect input
```

At nominal square 1920, P2=480x480, P3=240x240, P4=120x120, P5=60x60. The four-scale model has 306000 spatial sites vs 75600 for three-scale (not number of final boxes). Actual rectangular inference shapes differ. P2 is expensive: 230400 extra sites on square input, so VRAM and inference latency need measurement.

Initialize `YOLO(local_p2_yaml).load(original_yolo11n_pt)` or equivalent installed API. Verify compatible tensor transfer by name/shape and semantic layer identity. Do not assume automatic transfer correctly maps shifted layers or Detect branches; log missing/new tensors, avoid accidental loading into unrelated same-shape layers. Preserve compatible backbone/neck; initialize new P2 and unmatched head weights normally. If using explicit head remapping, test and document it; no transfer from trained E1/E2/E3 checkpoints. Report transferred tensor count and parameter count. P2 versus parent may have different pretrained head coverage; acknowledge as a limitation.

Smoke tests: successful YAML parse, stride list [4,8,16,32], nc=1, four feature maps of expected spatial shapes, finite loss and gradients on small train batch, forward inference with original-coordinate boxes, save/reload checkpoint and inference; then full-size memory test. Try same batch as parent, reduce if necessary under E2 rules, and consider matched parent control. If 1920 P2 remains infeasible, stop; do not silently change resolution. An approved paired lower-resolution parent/P2 comparison is a separate experiment. Record params, FLOPs if reliably measurable, peak VRAM, training time and end-to-end latency. Evaluate small and shallow lesion recall closely.

## 7. Evaluation and selection

Reuse shared metrics.py; verify one-to-one lesion matching and original coordinate conversion. Group comparison at IoU .3; do not confuse Ultralytics `iou` (NMS) with GT matching threshold. Compute AP30, AP50, Ultralytics mAP50/mAP50-95, precision/recall/F1 at IoU .3, FP/image, recall by original lesion size and severity, and counts per group. Use existing size definitions (<16,16–32,>32 pixels) exactly as code defines size; verify whether width, max side or sqrt area. Preserve denominators. Use same NMS, max_det and sufficiently low score floor for AP across runs; never truncate AP at selected deployment threshold. Select each run's confidence threshold by maximizing validation F1 (shared grid and deterministic tie rule); freeze for final test. Record threshold, raw TP/FP/FN and predictions. No nested-box removal. Use identical checkpoint-selection policy to E1, state if native checkpoint fitness differs from AP30.

Primary selection: validation AP30; positive change is provisional. If clearly worse, revert to accepted parent; if within ~.01–.02 AP, treat as uncertain and inspect small recall, FP/image, mAP50-95 and latency, preferably repeat paired seeds before deciding. This band is a practical heuristic, not statistical significance. Do not chase arbitrary improvements by extensive tuning. Report negative results. Keep all new runs even if rejected. Compare actual epoch counts and early stopping; equal policy does not guarantee equal training budget. If important, run matched fixed-budget sensitivity analysis, not automatically.

Latency: same hardware, batch=1, original files, warmup, CUDA synchronization, same I/O/cache policy, repeat measurements; report end-to-end including reading, resize, forward, NMS and coordinate restoration, plus model-only if available. Report median and mean or p95 with measurement protocol. Do not infer speed from one pass.

## 8. Final ablation and robustness (after E4)

First complete E2–E4 with validation results and decide accepted configuration. Do not access test during development. Then perform leave-one-out ablations only for retained factors, keeping other final factors fixed. Reuse exact matching runs (e.g. final minus P2 = accepted parent if all other settings match). For resolution ablation, use 1280 rather than 640 to isolate additional 1920 gain; E0 vs E1 already measures 640->1280. If E3/E4 rejected, do not force them into final ablation. Additional seeds: repeat E1 and final with seeds 43,44 if initial seed 42, otherwise choose two distinct shared seeds; optionally repeat uncertain adjacent comparisons. Keep same split. Report mean and sample SD, paired differences, and limitations (74 validation images, selection bias, small sample of seeds). No claim of statistical significance from small differences alone. Select/freeze final config and thresholds before independent test. Evaluate predefined baseline/final and agreed comparison variants on same held-out cohort once; no tuning afterward. Group metrics same as SVM/RF/U-Net; retain YOLO-specific mAP. Optional paired image bootstrap on frozen predictions, not required.

## 9. Deliverables and execution order

1. Audit existing repository, manifest and E0/E1 artifacts; create safe cleanup manifest and backup; remove identified obsolete artifacts from active workspace; update active experiment registry and README to this plan.
2. Implement/reuse one configuration-driven runner and evaluator. No large refactor. Smoke test E2 then train, evaluate validation, save artifacts and determine parent.
3. Implement E3 augmentation adapter only if necessary; smoke test and train; evaluate and determine parent.
4. Add local P2 YAML; verify model graph/weights/VRAM and smoke test; train and evaluate.
5. Present cumulative table and accepted/rejected decisions. Stop before final ablations/repeats/test unless explicitly authorized.

Per-run artifacts: config/resolved args, parent ID, package versions, seed, split hash, model/weight hash, best.pt, training curves, epoch/time/VRAM, validation predictions, threshold, metrics JSON/CSV, subgroup counts and representative train/validation overlays. Keep a single comparison table: ID, parent, resolution, augmentation, heads, AP30/AP50/mAP50/mAP50-95, P/R/F1, FP/image, size/severity recall, threshold, params, latency, epochs, time and decision. Record actual outputs only. Never fabricate results. Retain failure logs and report blockers. Test no data leakage, coordinate consistency and E0/E1 artifact preservation. Avoid touching other group methods.

## 10. References (numbering continues milestone; adjust if final bibliography differs)

[3] X. Wang et al., “Multi-level uncertainty aware learning for semi-supervised dental panoramic caries segmentation,” Neurocomputing, vol. 540, art. 126208, 2023. https://doi.org/10.1016/j.neucom.2023.03.069 (DC1000 dataset).

[6] L. Kunt, J. Kybic, V. Nagyová, and A. Tichý, “Automatic caries detection in bitewing radiographs: part I—deep learning,” Clinical Oral Investigations, vol. 27, pp. 7463–7471, 2023. https://doi.org/10.1007/s00784-023-05335-1 . Full text: https://cmp.felk.cvut.cz/ftp/articles/kybic/Kunt-COI2023.pdf (augmentation and validation F1 threshold).

[8] W. Panyarak, K. Wantanajittikul, A. Charuakkra, S. Prapayasatok, and W. Suttapak, “Enhancing caries detection in bitewing radiographs using YOLOv7,” Journal of Digital Imaging, vol. 36, no. 6, pp. 2635–2647, 2023. https://doi.org/10.1007/s10278-023-00871-4 (resolution comparison; no 1920 experiment and no significant overall mAP gain).

[9] J. Zhang and B. Liu, “YOLO-ASPE: A lightweight framework for detecting caries in dental radiographic images,” Applied Sciences, vol. 16, no. 14, art. 7343, 2026. https://doi.org/10.3390/app16147343 (P2 branch and P2-only ablation; our implementation excludes other modules).

[10] Ultralytics, “Ultralytics YOLO11,” 2024, software documentation. https://docs.ultralytics.com/models/yolo11/ ; https://github.com/ultralytics/ultralytics . Implementation guides: https://docs.ultralytics.com/guides/model-yaml-config/ and https://docs.ultralytics.com/guides/yolo-data-augmentation/ . Verify against installed version rather than copying current examples for newer YOLO models.
