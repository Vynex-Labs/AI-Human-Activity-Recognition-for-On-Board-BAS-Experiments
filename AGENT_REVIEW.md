# AGENT_REVIEW.md — Per-phase review log

## Phase 1 — Dataset & Experiment Definition (2026-08-31)

**What was attempted**
- Full environment inspection (repo, hardware, software) before any code.
- Defined the SIH26174-BAS01 experiment: 8 steps, 10 HAR classes, 5 detection
  classes, object state machines, pose/hand-object requirements, FSM
  semantics, voice strings, scenario catalog — all in `config/experiment.yaml`.
- Built a deterministic synthetic dataset pipeline: scene model + 2-bone IK
  body solver (COCO-17 + 2×MediaPipe-21), keyframed motion templates per
  action, camera photometric/geometry jitter, occlusion-aware confidence,
  anomaly scenario planner (correct / skipped / out-of-order / repeated /
  incomplete / irrelevant), continuity (no-teleport) insertions, MP4 +
  JSONL + timeline + manifest + provenance.
- Built the dataset validator implementing all 9 mandatory checks.
- Built Phase 2 handoff export (YOLO labels + COCO-style pose + split index).
- Wrote `train_linux.sh` / `train_windows.bat` (stages 1–2 live, 3–7 honest
  SKIP with exit code 3), 37 tests.

**What worked**
- Experiment model validates the YAML (step ordering, action↔step bijection,
  vocabulary, durations) — a broken YAML fails loudly.
- Generator dry-runs scene state through template events, so physically
  impossible plans fail at plan time (3 such bugs were caught by tests before
  they could reach a dataset).
- End-to-end smoke: 19 sequences / 11,892 frames generated in ~3.3 min on a
  2-core CPU; validator PASS (all checks); export produced 50,625 boxes and
  202,164 visible keypoints with balanced splits (4033/3936/3923 frames).
- Determinism verified by test: two generations → identical video SHA-256s.
- `train_linux.sh` real run: stages 1–2 executed with logs, 3–7 skipped,
  exit 3 (incomplete) — no fake success.

**What failed (and was fixed)**
- Shared `SceneState` object between plan dry-run and synthesis mutated the
  "pre-opened box" state → fixed with copies; caught by test.
- Python 3.11 f-string parser quirk (`f"…{d.get('k')}]…"`) → precompute vars.
- PEP 668 system pip in Debian sandbox → script uses PATH python / NO_DEPS.
- Renderer head drawn at nose position (detached head) → head center + neck.
- `pre_state` not propagated to Segment → fixed.
- Flat vs list config (`skin_tones`) → typed config.

**Benchmark results**
- No model benchmarks exist yet (no training anywhere — by design in this
  sandbox). Dataset-level numbers above (frames, boxes, keypoints, splits).
- Generation throughput: ~8 ms/frame (480×360, 2-core CPU).

**Model decisions**
- None (no models in Phase 1). Dataset/design decisions D-1…D-4 in AGENT.md.

**Rejected alternatives**
- Public HAR datasets only (NTU RGB+D etc.): no BAS procedure semantics.
- Per-frame PNG storage: 10× size for no benefit.
- Multi-process generation: deferred (determinism is already per-sequence;
  single-process is reproducible and simple).

**Unresolved problems**
1. Sim-to-real gap is unquantified — the biggest open risk for the project.
   Options: (a) accept for v1 and measure in Phase 2.5/3.5, (b) record real
   webcam footage (needs user's hardware/subject), (c) richer renderer v1.1.
2. Official SIH26174 problem-statement text not in repo — experiment defined
   from master-prompt constraints (step 4 = move yellow box). Needs user
   confirmation of the procedure.
3. Clothing variation is limited (suit colors, no texture) — Phase 6
   robustness may demand expansion.

**Confidence score: 74/100** — details in `phase1.md` §7.

**Recommendation for next phase:** PROCEED to Phase 2 *after user approval*,
optionally enriched by real-footage recording or the official problem text.
