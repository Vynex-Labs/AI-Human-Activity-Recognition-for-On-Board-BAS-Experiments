# Phase 5 — Edge Deployment & Performance Engineering

**Status:** ⬜ NOT STARTED (pending Phase 1.5 gate approval)

## Objectives (MASTER_PROMPT §9)

Convert the trained system into a standalone offline deployment:

```
PyTorch → ONNX → TensorRT (where supported) → FP16 → optimized inference
```

ONNX Runtime remains the practical fallback (CPU-only machines).

Runtime engineering:
- model loading + warm-up
- asynchronous processing with bounded frame queues (drop-oldest)
- inference scheduling; CUDA Graphs / async execution where beneficial
- memory reuse, efficient pre/post-processing
- non-blocking logging; video encode on a separate thread

Measurement (per component + end-to-end):
capture, preprocessing, detection, pose, hands, tracking, HAR, FSM, logging,
GUI, end-to-end latency; FPS; CPU/GPU utilization; RAM/VRAM; startup + model
load time; thermal & long-run stability.

Precision benchmark: FP32 vs FP16 vs INT8 (adopt INT8 only if accuracy holds
AND speedup is meaningful — see `precision.md`).

## Phase 5.5 verification requirements

Long-duration tests: 5 / 15 / 30 / 60+ min. Check memory leaks, queue
growth, FPS degradation, throttling, dropped frames, inference failures,
video corruption, log corruption, GUI stability, recovery behavior.

## Results / decisions

(none yet)

## Verification

(not run yet)
