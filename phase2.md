# Phase 2 — Computer Vision Perception

**Status:** ⬜ NOT STARTED (pending Phase 1.5 gate approval)

## Objectives (MASTER_PROMPT §6)

Implement + fine-tune the perception pipeline with transfer learning:

```
camera → object detection (YOLO26 candidate)
       → pose (RTMPose candidate)
       → hands (MediaPipe Hands candidate)
       → tracking (OC-SORT candidate)
       → synchronized per-frame perception record
```

Required outputs per frame: timestamp, person ID, object IDs/classes,
bounding boxes, pose landmarks + confidence, hand landmarks, tracking state,
detection confidence.

Evaluation scripts must measure: detection P/R/mAP, pose accuracy, hand
landmark quality, tracking consistency, FPS, latency, memory, failure rate.

## Planned implementation

- `src/sih26174/perception/` — detector, pose, hands, tracker, sync modules
  (config-driven model selection; single model-loading path, no duplication).
- `scripts/train_detector.py` / `train_pose.py` — stage runners (self-install
  their heavy deps; checkpoints → `runs/detector/`, `runs/pose/`).
- Streaming video Dataset over `converted/index_*.json` (video + YOLO labels
  + pose JSON) — no frame duplication.
- Benchmarks on the **held-out test split** of dataset v1, plus a public
  sanity check (COCO subset) to anchor transfer effectiveness.

## Phase 2.5 gate requirements

Benchmark each component against **at least two** credible alternatives
(e.g. detector: YOLO26 vs YOLOv8/YOLO11; pose: RTMPose vs MMPose-Tinypose/
ViTPose-small; hands: MediaPipe vs RTMPose-hands; tracker: OC-SORT vs
ByteTrack/BoT-SORT). Record accuracy/latency/memory per option, ablate, and
decide by measured tradeoff — document in AGENT.md decision log.

## Results / decisions

(none yet)

## Verification

(not run yet)
