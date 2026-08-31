# precision.md — Precision tracking (FP32 / FP16 / INT8)

> MASTER_PROMPT §9: FP16 is the initial deployment target; INT8 only if
> accuracy remains acceptable AND measured performance improves meaningfully.
> **No model has been exported yet — every table below is empty by design.**

## Plan

1. Phase 3/5: export selected models to ONNX at FP32 (reference).
2. Convert to FP16 (TensorRT / ONNX Runtime EP) — measure accuracy delta on
   the held-out test split + latency + memory.
3. INT8 calibration (dataset-val subset) — same measurements; decision rule
   below.

## Decision rule

```
adopt FP16 : accuracy_drop ≤ 0.5 pts macro-F1 AND latency_gain ≥ 15%
adopt INT8 : accuracy_drop ≤ 1.0 pts macro-F1 AND latency_gain ≥ 25%
             (else revert to FP16/FP32 and record why)
```

## Results (to be filled — do not pre-fill with estimates)

### Detector

| Precision | mAP (test) | latency ms | VRAM MB | Notes |
|-----------|-----------|------------|---------|-------|
| FP32 | — | — | — | — |
| FP16 | — | — | — | — |
| INT8 | — | — | — | — |

### Pose

| Precision | PCK@0.2 | latency ms | VRAM MB | Notes |
|-----------|---------|------------|---------|-------|
| FP32 | — | — | — | — |
| FP16 | — | — | — | — |
| INT8 | — | — | — | — |

### HAR (fused CTR-GCN / selected model)

| Precision | macro-F1 | latency ms | VRAM MB | Notes |
|-----------|----------|------------|---------|-------|
| FP32 | — | — | — | — |
| FP16 | — | — | — | — |
| INT8 | — | — | — | — |

### Final selected precision

- **Selected:** — (pending Phase 5.5 gate)
- **Reason:** —
- **Observed degradation:** —
- **Compatibility notes:** —
