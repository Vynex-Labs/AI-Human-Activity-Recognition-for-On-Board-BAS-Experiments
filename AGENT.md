# AGENT.md — SIH26174 Project State (primary handoff document)

> Single source of truth for *current state*. Requirements live in
> `MASTER_PROMPT.md`; this file maps them to implementation and tracks status.
> Last updated: Phase 1 complete → Phase 1.5 gate (2026-08-31).

## 1. Current phase

**Phase 1 (Dataset & Experiment Definition) — IMPLEMENTED + TESTED.**
Stopped at **Phase 1.5 verification gate** — awaiting user decision.

## 2. Completed work (Phase 1)

| Item | Files | Status |
|------|-------|--------|
| Repository / environment inspection | (this session) | DONE |
| Experiment definition (8 steps, 10 HAR classes, 5 det classes, FSM semantics, voice strings) | `config/experiment.yaml`, `docs/experiment.md` | IMPLEMENTED |
| Config system + env overrides | `src/sih26174/config.py` | IMPLEMENTED + TESTED |
| Experiment model (validated loader) | `src/sih26174/experiment.py` | IMPLEMENTED + TESTED |
| Annotation format v1 | `docs/annotation_format.md`, `src/sih26174/dataset/schema.py` | IMPLEMENTED + TESTED |
| Deterministic synthetic generator (scenes, motions, camera, occlusion) | `src/sih26174/dataset/synth/*` | IMPLEMENTED + TESTED (smoke) |
| Scenario plans: correct / skipped / out-of-order / repeated / incomplete / irrelevant | `synth/generate.py` PlanBuilder | IMPLEMENTED + TESTED |
| Dataset validation tool (all 9 mandatory checks) | `dataset/validate.py`, `scripts/validate_dataset.py` | IMPLEMENTED + TESTED |
| Format export (YOLO labels, COCO-style pose, split indexes) | `scripts/export_coco.py` | IMPLEMENTED + TESTED |
| Training entry points (stages 1–2 live; 3–7 honest SKIPs) | `train_linux.sh`, `train_windows.bat` | IMPLEMENTED (Linux tested; Windows reviewed) |
| Test suite | `tests/` (37 tests, all pass ~20 s) | TESTED |
| Smoke dataset generated + validated | `data/dataset/v1` (19 seqs, 11,892 frames) | VERIFIED (PASS) |

## 3. Pending work

- **User decision at Phase 1.5 gate** (see `phase1.md` §7 + `AGENT_REVIEW.md`).
- Phase 2: perception stack (detector/pose/hands/tracker + sync + benchmarks).
- Phase 3: features, HAR models (LSTM/GRU baseline → TCN/ST-GCN/CTR-GCN), fusion.
- Phase 4: FSM engine, offline voice, recording, RTSP streaming, GUI.
- Phase 5: ONNX/TensorRT, FP16/INT8, long-run stability.
- Phase 6: frozen final benchmark + robustness matrix.

## 4. Decisions log

### D-1 — Synthetic-first dataset (Phase 1)
- **Decision:** build a deterministic, seeded 2D scene renderer that produces
  frames + exact ground truth (pose 17, hands 2×21, object boxes, state).
- **Selected:** custom synthetic generator v1 (this repo).
- **Alternatives:** (a) public HAR datasets (NTU RGB+D, Kinetics, AIST++) —
  wrong objects/scene/procedure, no step-level semantics; (b) real webcam
  recording now — no crew/rack available in this sandbox; (c) image-editing
  pipelines (cut-paste people) — less controllable for object interactions.
- **Evidence:** master prompt allows synthetic data ("create synthetic/recorded
  training data"); no public dataset contains the BAS procedure with
  chamber/vials/yellow-box and step timelines.
- **Risk/mitigation:** sim-to-real gap. Mitigations: body-relative features,
  camera photometric/geometry jitter, and a v1.1 plan to record real footage
  in the same annotation format (see Phase 1.5 questions).
- **Date:** 2026-08-31.

### D-2 — 2D body-relative features; 3D HMR paused (Phase 1)
- **Decision:** core system uses 2D pose/hands normalized to a body-root
  reference frame. The orientation-agnostic 3D HMR optional challenge stays
  PAUSED per MASTER_PROMPT §3.
- **Reason:** fixed camera → 2D perception is sufficient; 3D adds compute
  without a current requirement. Revisit only after Phase 6 passes.
- **Date:** 2026-08-31.

### D-3 — MP4 + JSONL annotations, derived COCO exports (Phase 1)
- **Decision:** store one MP4 per sequence + per-frame JSONL + timeline JSON;
  export YOLO/COCO on demand (`scripts/export_coco.py`).
- **Alternatives:** per-frame PNGs (10× size, slower I/O); pure COCO (needs
  image files per frame).
- **Reason:** compact, streamable validation, no pixel duplication.
- **Date:** 2026-08-31.

### D-4 — Config-driven experiment (Phase 1)
- **Decision:** ALL procedure semantics (steps, actions, objects, thresholds,
  voice, scenarios, speeds) live in `config/experiment.yaml`; code validates
  but never hard-codes them.
- **Reason:** MASTER_PROMPT §16 + the public problem statement text is not in
  the repo; if the official text differs, only the YAML changes.
- **Date:** 2026-08-31.

## 5. Commands

```bash
# dataset
python scripts/generate_dataset.py --smoke                 # ~3 min laptop CPU
python scripts/generate_dataset.py                         # full config
python scripts/validate_dataset.py --dataset data/dataset/v1
python scripts/export_coco.py --dataset data/dataset/v1

# tests (37 tests, ~20 s)
python -m pytest tests/ -q

# training pipeline (GPU machine)
./train_linux.sh            # or train_windows.bat
./train_linux.sh --dry-run
```

## 6. Known issues / limitations (Phase 1)

1. Synthetic v1 figures are simplified (stick-limbed, no texture) — accepted
   for v1; realism upgrades (v1.1) planned if Phase 1.5 review agrees.
2. No real footage in dataset v1 — sim-to-real gap must be measured in Phase 2/3.
3. `train_windows.bat` reviewed but not executed (no Windows here).
4. Full-size dataset (12 subjects × 6 scenarios × 3 speeds ≈ 216+ sequences,
   ~160k frames, ~1–3 GB) not yet generated in this sandbox — sized for the
   user machine; smoke subset verified end-to-end.
5. Generator is single-process (~8 ms/frame); a `--workers` mode is a Phase 2
   nicety, not required (determinism already guaranteed per-sequence).

## 7. Requirement traceability (MASTER_PROMPT.md → implementation)

Statuses: `[ ]` NOT STARTED · `[~]` IN PROGRESS · `[x]` IMPLEMENTED ·
`[T]` TESTED · `[V]` VERIFIED · `[P]` PENDING USER EXECUTION

| # | Requirement (master prompt) | Implementation | Test | Status |
|---|------------------------------|----------------|------|--------|
| 1 | Parse SIH26174 requirements; define experiment workflow | `config/experiment.yaml`, `docs/experiment.md` | `tests/test_experiment.py` | [T] |
| 2 | Define valid/invalid actions, transitions, pose & hand-object requirements | `docs/experiment.md` §3–5 | `test_experiment.py`, `test_synth.py` | [T] |
| 3 | Object classes | `config/experiment.yaml` objects | `test_experiment.py` | [T] |
| 4 | Design + generate custom dataset | `synth/*`, `scripts/generate_dataset.py` | `tests/test_synth.py`, `test_dataset_integration.py` | [T] (smoke [V]) |
| 5 | Annotation format | `docs/annotation_format.md`, `dataset/schema.py` | `tests/test_dataset_schema.py` | [T] |
| 6 | Validation split, no subject leakage | `dataset.yaml splits`, manifest | `test_dataset_integration.py` | [T] |
| 7 | Correct + incorrect + skipped + repeated + out-of-order + incomplete + irrelevant + speeds + camera variation | PlanBuilder scenarios; camera jitter | `test_synth.py`, smoke dataset | [T] |
| 8 | Document provenance | manifest.json, meta.json, `docs/annotation_format.md` | integration test (determinism) | [T] |
| 9 | Automated dataset validation (9 checks) | `dataset/validate.py` | `test_dataset_integration.py` | [T] |
| 10 | Phase 1.5 gate: quantitative analysis + confidence + alternatives | `phase1.md` §6–7, `AGENT_REVIEW.md` | — | [x] — AWAITING USER |
| 11 | Perception pipeline (detector/pose/hands/tracker + sync) | — (stubs absent by design) | — | [ ] Phase 2 |
| 12 | Perception benchmarks vs ≥2 alternatives | — | — | [ ] Phase 2.5 |
| 13 | HAR features (skeleton + object interaction) | — | — | [ ] Phase 3 |
| 14 | HAR models: LSTM/GRU → TCN/ST-GCN/CTR-GCN + fusion | — | — | [ ] Phase 3 |
| 15 | HAR gate: ablations, feature-set comparisons | — | — | [ ] Phase 3.5 |
| 16 | Deterministic FSM (all failure modes) | semantics in `experiment.yaml fsm:` | — | [ ] Phase 4 |
| 17 | Next-step suggestion with confidence | `experiment.yaml steps` | — | [ ] Phase 4 |
| 18 | Offline voice alerts | `config.yaml app.voice` | — | [ ] Phase 4 |
| 19 | Structured timestamped logs (JSON schema) | `docs/experiment.md` §9 | — | [ ] Phase 4 |
| 20 | Local video recording + IP streaming (failure-isolated) | `config.yaml app.streaming` | — | [ ] Phase 4 |
| 21 | Monitoring GUI | `config.yaml app.gui` | — | [ ] Phase 4 |
| 22 | System-logic verification (10 failure tests) | — | — | [ ] Phase 4.5 |
| 23 | PyTorch→ONNX→TensorRT→FP16 path | — | — | [ ] Phase 5 |
| 24 | Runtime engineering (queues, warm-up, async, scheduling) | — | — | [ ] Phase 5 |
| 25 | Per-component + end-to-end latency measurement | — | — | [ ] Phase 5 |
| 26 | Long-duration stability tests (5 min…1 h+) | — | — | [ ] Phase 5.5 |
| 27 | Frozen final benchmark + robustness matrix | — | — | [ ] Phase 6 |
| 28 | train_windows.bat / train_linux.sh | both (stages 1–2 live) | Linux run verified; bat reviewed | [T] (partial) |
| 29 | Reproducibility record per run | `runs/train_*_repro.txt`, manifest provenance | — | [x] |
| 30 | Graceful failure handling spec | `docs/experiment.md` §6–7, `MASTER_PROMPT §15` | — | [x] (spec) |
| 31 | Code quality (modular, typed, config-driven, no hard-coded logic) | `src/sih26174/*` | tests | [x] (Phase 1 scope) |
| 32 | Mandatory docs (12 files) | all present | — | [x] |
| 33 | Decision log format | `AGENT.md` §4 | — | [x] |
| 34 | No premature optimization | — (no perf work yet) | — | [x] |

## 8. Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Official problem statement text differs from our experiment def. | Medium | Medium | `experiment.yaml` is the single change point (D-4); ask user for the official text |
| Sim-to-real gap hurts real-world accuracy | High | High | body-relative features; Phase 2.5/3.5 gates on *measured* performance; optional real-footage v1.1 |
| YOLO26/RTMPose/MediaPipe/OC-SORT assumptions fail benchmarks | Medium | Medium | each gate benchmarks ≥2 alternatives (master prompt mandates) |
| No GPU in sandbox → can't run any training here | Certain | Low (by design) | user runs `train_*` on their machine; we provide scripts + smoke tests |
| Dataset realism insufficient for "different users/clothing/lighting" robustness (Phase 6) | Medium | Medium | jitter covers lighting/distance/angle; subjects cover body size/appearance; clothing variation is limited (suit colors) — expand if gates demand |

## 9. Next action

**STOPPED at Phase 1.5 gate.** Awaiting user:
1. Confidence questions answered in `phase1.md` §7 (see review below in chat).
2. Approve proceed → Phase 2 (perception stack + benchmarks).
3. Optionally provide the official SIH26174 problem-statement text so
   `config/experiment.yaml` can be aligned to it before Phase 2.
