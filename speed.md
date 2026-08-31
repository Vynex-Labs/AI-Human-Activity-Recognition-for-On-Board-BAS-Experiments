# speed.md — Performance tracking (updated every phase)

> No model performance numbers exist yet — nothing has been trained.
> Fabricating FPS/latency is forbidden (MASTER_PROMPT §30). This file records
> only **measured** values.

## Environment notes

| Env | CPU | RAM | GPU | Notes |
|-----|-----|-----|-----|-------|
| dev sandbox | 2× Xeon @ 2.6 GHz | 3.8 GB | none | code + smoke tests only |
| user training box | — (user to report) | — | — | first report lands in `runs/train_*_repro.txt` |

## Measured: dataset generation (Phase 1, smoke)

- 480×360 @ 30 fps, 2-core CPU: **~8 ms/frame** (11,892 frames in 199 s
  including video encoding + JSONL + hashing).
- Full config estimate (user machine, 8 cores): 300 sequences / ~175k frames
  ≈ 25–40 min single-core; ~10 min with 4 workers (worker mode deferred).

## Measured: tests

- Full pytest suite (37 tests incl. 2 micro-dataset generations + validation):
  **~20 s** on the dev sandbox.

## Measured: training pipeline (Phase 1 stages only)

- `train_linux.sh` stages 1–2 on smoke dataset: **~7 s** total
  (validation 4 s + export 3 s), sandbox.

## Target template (to be filled by Phase 2–5)

| Component | FP32 | FP16 | INT8 |
|-----------|------|------|------|
| Detection (ms/frame) | — | — | — |
| Pose (ms/frame) | — | — | — |
| Hands (ms/frame) | — | — | — |
| Tracking (ms/frame) | — | — | — |
| HAR (ms/window) | — | — | — |
| FSM+log (ms) | — | — | — |
| End-to-end (ms/frame) | — | — | — |
| Sustained FPS | — | — | — |
| RAM / VRAM | — | — | — |
| Startup / model load | — | — | — |
