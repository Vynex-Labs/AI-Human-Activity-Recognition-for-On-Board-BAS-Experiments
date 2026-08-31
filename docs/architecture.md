# SIH26174 — System Architecture

Status: DEFINED (Phase 1). Updated at every phase gate.

## Target (from MASTER_PROMPT.md §2 — working hypothesis, subject to gate review)

```
FIXED PAYLOAD CAMERA (640×480 @ 30 fps)
        ↓
Object Detection        YOLO26 (candidate; benchmark vs YOLOv8/YOLO11 in Phase 2.5)
        ↓
Pose Estimation         RTMPose (candidate; benchmark vs MMPose variants / ViTPose)
        ↓
Hand Tracking           MediaPipe Hands 21 (candidate; benchmark vs Hands-only RTMPose)
        ↓
Tracking                OC-SORT (candidate; benchmark vs ByteTrack / BoT-SORT)
        ↓
Synchronized Perception Output (single time-stamped record per frame)
        ↓
Body-relative Feature Processing
  (joint pos/angle/velocity/acceleration, relative distances,
   hand→object distance, contact state, object identity & trajectory)
        ↓
Skeleton + Object Feature Fusion
        ↓
CTR-GCN  (skeleton HAR, candidate)
        ↓
TCN      (temporal refinement — must prove it pays its latency cost)
        ↓
Action Probability  (per class, per window)
        ↓
Experiment FSM (deterministic, experiment.yaml-driven)
        ↓
 next step suggestion | skipped step | out-of-order | valid
        ↓
Offline voice alerts (Piper/espeak, no network)
        ↓
Structured timestamped JSON logs
        ↓
┌──────────────────────┬──────────────────────┐
│ Local video storage  │ RTSP stream → IP     │  (independent threads;
└──────────────────────┴──────────────────────┘   failure isolation)
        ↓
Monitoring GUI (Flask, lightweight)
```

## Module map (repository)

```
src/sih26174/
├── config.py            # config loading + env overrides + validation
├── experiment.py        # experiment model (steps, transitions, validation)
├── dataset/
│   ├── schema.py        # annotation dataclasses + validation primitives
│   ├── synth/           # deterministic synthetic scene generator (Phase 1)
│   └── validate.py      # dataset validation tool (Phase 1)
├── perception/          # Phase 2 (detector, pose, hands, tracker, sync)
├── har/                 # Phase 3 (features, models, fusion)
├── fsm/                 # Phase 4 (experiment FSM, next-step, alerts)
├── voice/               # Phase 4 (offline TTS)
├── video/               # Phase 4 (local recording + RTSP streaming)
├── gui/                 # Phase 4 (Flask monitoring dashboard)
└── deploy/              # Phase 5 (ONNX/TensorRT, runtime, profiling)
scripts/                 # CLIs: generate/validate dataset, train, export, run
tests/                   # pytest suite
```

## Process / threading model (Phase 5 hardens)

```
[Capture] → frame_queue(bounded=120) → [Perception] → perception_queue
        → [HAR] → action_queue → [FSM+Log+Voice]
[Recorder thread] reads frame_queue snapshot → disk (H.264)
[Streamer thread] reads frame_queue snapshot → RTSP push
[GUI] polls state file (logs/state.json) — never blocks inference
```

Every queue is bounded with drop-oldest for frame streams; a subsystem
exception is caught, logged, and retried — it never takes down the pipeline
(MASTER_PROMPT.md §15).

## Key engineering decisions (Phase 1)

1. **Config-driven experiment** — all procedure semantics in
   `config/experiment.yaml`; code contains no hard-coded steps.
2. **Synthetic-first dataset** — no public dataset contains this exact
   procedure, objects, and on-rack geometry. A deterministic seeded
   generator produces frames + exact GT for transfer-learning fine-tuning
   and for FSM/HAR unit tests. Real footage (if recorded) augments v1.1
   in the same format. (Decision D-1, see AGENT.md.)
3. **2D body-relative features** — the fixed camera sees 2D pose; the
   optional 3D HMR challenge is PAUSED per master prompt §3. Body-relative
   normalization (root/shoulder-line reference frame) gives the orientation
   robustness the core system needs without 3D.
4. **MP4 + JSONL annotations** — single-file video keeps dataset compact;
   JSONL allows streaming validation. COCO exports are derived, not stored.

## What is NOT built yet (honest status)

- Phase 2: no detector/pose/hands/tracker code yet (stubs only).
- Phase 3: no HAR models yet.
- Phase 4: no FSM/voice/video/GUI code yet.
- Phase 5: no ONNX/TensorRT deployment yet.
- No training has been run anywhere (sandbox: 2 CPU, 3.8 GB RAM, no GPU).
