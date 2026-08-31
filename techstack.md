# techstack.md — Actual technologies in use

> This file lists what the project **actually uses today**, with versions
> measured in the development sandbox (2026-08-31). Aspirational items are
> marked *(planned — not yet installed/used)*.

## In use (Phase 1)

| Component | Technology | Version | Where |
|-----------|-----------|---------|-------|
| Language | Python | 3.11.2 | everywhere |
| Numerics | NumPy | 2.4.6 | dataset tooling |
| Imaging/video | OpenCV (cv2, headless) | 5.0.0 | renderer, validator, exports |
| Config | PyYAML | 6.x | all config loading |
| ML utils (analysis) | scikit-learn | 1.9.0 | dataset statistics |
| Tests | pytest | 9.1.1 | `tests/` |
| Progress | tqdm | 4.x | CLIs |
| Video container | MP4 (mp4v codec via OpenCV) | — | dataset v1 |
| VCS | Git | 2.x | repo |

## Planned (not yet installed — land with their phase)

| Phase | Technology | Role | Candidate status |
|-------|-----------|------|------------------|
| 2 | PyTorch / TorchVision | training runtime | *(planned; version pinned after first successful run)* |
| 2 | Ultralytics YOLO26 (`yolo26n.pt`, fallback `yolov8n.pt`) | object detection | **candidate — benchmark at 2.5** |
| 2 | RTMPose (mmpose) | pose estimation | **candidate — benchmark at 2.5** |
| 2 | MediaPipe Hands | hand landmarks (21) | **candidate — benchmark at 2.5** |
| 2 | OC-SORT | multi-object tracking | **candidate — benchmark at 2.5** |
| 3 | CTR-GCN (custom PyTorch impl, pretrained init if available) | skeleton HAR | **candidate — benchmark at 3.5** |
| 3 | TCN | temporal refinement | **adopt only if measured gain** |
| 3 | ST-GCN, LSTM/GRU | baselines | ablation |
| 4 | Piper TTS (fallback espeak-ng) | offline voice | *(planned)* |
| 4 | Flask | monitoring GUI | *(planned)* |
| 4/5 | FFmpeg / PyAV | H.264 record + RTSP stream | *(planned)* |
| 5 | ONNX / ONNX Runtime | interchange + CPU fallback | *(planned)* |
| 5 | TensorRT | GPU inference (if NVIDIA available) | *(planned)* |

## Not used (explicit non-choices, Phase 1)

- 3D Human Mesh Recovery — **PAUSED** optional challenge (MASTER_PROMPT §3).
- Per-frame image storage — MP4 + JSONL instead (decision D-3).
- Public HAR datasets as training data — no procedure semantics (decision D-1);
  used only as the *pretraining source* for perception models.

## Version-pinning policy

When a heavy dependency is first installed on the user machine, its exact
version is recorded here and in the run's `runs/train_*_repro.txt` before
any training starts. No phase may change pins without a decision-log entry.
