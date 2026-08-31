# Phase 6 — Final Validation & Benchmark

**Status:** ⬜ NOT STARTED (gated on Phases 2–5.5)

## Objectives (MASTER_PROMPT §10)

Freeze architecture, then run the complete system end-to-end.

### Final accuracy benchmark (all reported in `speed.md` + here)

- **Detection:** mAP, precision, recall (test split, held out).
- **Pose:** keypoint accuracy (PCK@0.1/0.2), failure rate.
- **HAR:** accuracy, macro-F1, precision, recall, confusion matrix.
- **Procedure:** complete-sequence accuracy, skipped-step recall,
  out-of-order recall, false alarm rate, missed-event rate, step detection
  latency.
- **System:** end-to-end latency, sustained FPS, dropped frames, CPU/GPU,
  RAM/VRAM, startup time, recovery time, long-run stability.

### Final robustness matrix

Different users (subjects S09–S12 are test-only), clothing, lighting, action
speeds (0.7/1.0/1.3), camera distance (scale 0.95–1.05), camera angle
(±3°), partial occlusion (hands in box/chamber), temporary tracking loss,
irrelevant movements, incorrect/skipped/repeated/out-of-order sequences.
Test set remains isolated from training (subject-disjoint, enforced by
validator).

### Optional challenge

Orientation-agnostic 3D HMR remains **PAUSED** (MASTER_PROMPT §3) and may be
considered only after this phase passes, with explicit user authorization.

## Results

(none yet)
