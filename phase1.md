# Phase 1 — Dataset & Experiment Definition

**Status:** IMPLEMENTED + TESTED (smoke) · Gate 1.5: AWAITING USER
**Date:** 2026-08-31

## 1. Objectives (from MASTER_PROMPT §5)

Parse requirements, define the exact experiment workflow (valid/invalid
actions, transitions, objects, pose & hand-object requirements), design +
generate the custom dataset (correct/incorrect/skipped/repeated/out-of-order/
incomplete/irrelevant/speed/camera variation), create annotation format,
splits without subject leakage, document provenance, and build automated
dataset validation.

## 2. Environment inspection (master prompt §20)

| Aspect | Finding |
|--------|---------|
| Repository | fresh: `MASTER_PROMPT.md` + empty README; branch `arena/…` |
| Hardware (sandbox) | 2× Intel Xeon @2.6 GHz, 3.8 GB RAM, **no GPU**, 20 GB disk |
| Software | Python 3.11.2, git; **no** ML packages, no ffmpeg binary |
| Datasets | none present; none public matches this procedure (D-1) |
| Experiment definition | not in repo → defined here from master-prompt constraints |
| Existing functionality to reuse | none (greenfield) |

Consequence: **no heavy training possible in this sandbox** → all training
infrastructure is generated + smoke-tested; the user runs `train_*.sh/.bat`
on their machine (MASTER_PROMPT §30 "lightweight execution only").

## 3. Experiment definition

`config/experiment.yaml` (machine-readable) + `docs/experiment.md` (narrative):

- 8-step procedure (step 4 = `move_yellow_box`, per master prompt).
- 10 HAR classes (8 step actions + `standby` + `irrelevant`); `unknown` is
  inference-only.
- 5 detection classes (person, sample_vial, yellow_box, chamber, bench_rack).
- Object state machine (vial A→chamber, vial B→box, box position + lid,
  chamber lock) with per-step pose/hand-object requirements.
- FSM contract: advance thresholds (confidence ≥ 0.75, completion fraction
  ≥ 0.6), handling for skipped/out-of-order/repeated/unknown/low-confidence/
  tracking-loss/camera-interrupt/timeout/recovery; next-step suggestion with
  voice strings per step.
- Scenario catalog (6) + speeds (0.7/1.0/1.3) used by both the generator and
  Phase 4 system tests.

**Honest caveat:** the official SIH26174 problem statement is not in the
repository (portal login required). If the user provides it, only
`config/experiment.yaml` changes (decision D-4).

## 4. Implementation

```
src/sih26174/
  config.py          config + SIH26174_* env overrides (recursive)
  experiment.py      validated experiment model
  dataset/
    schema.py        annotation dataclasses + validation primitives
    synth/scene.py   scene layout, SceneState, 2-bone IK body, Camera
    synth/motions.py keyframed templates per action (precondition-checked)
    synth/renderer.py deterministic 2D renderer + photometric jitter
    synth/generate.py plan builder (6 scenarios), continuity, driver
    validate.py      9-check dataset validator
scripts/
  generate_dataset.py   (--smoke | full; deterministic; provenance)
  validate_dataset.py   (JSON report + exit codes)
  export_coco.py        YOLO labels + COCO-style pose + split indexes
train_linux.sh / train_windows.bat
tests/            37 tests
```

Key engineering properties:
- **Deterministic:** (seed, generator version, config sha) → identical bytes;
  verified by test (SHA-256 of regenerated videos match).
- **Physically consistent:** templates assert state preconditions; a dry-run
  state machine validates every plan before a single frame renders; a
  no-teleport continuity pass inserts short reposition segments.
- **Config-driven:** procedure semantics live only in YAML.
- **Provenance:** manifest.json (generator, git commit, config sha, seed,
  subjects, splits, per-sequence video sha256) + per-sequence meta.json
  (subject params, camera params, event trace).

## 5. Experiments & results (smoke)

Generated: `data/dataset/v1` — 3 subjects (train/val/test = 1/1/1),
scenarios {correct, skipped_step, out_of_order} @ speed 1.0, 4 standby +
6 irrelevant clips.

| Metric | Value |
|--------|-------|
| Sequences | 19 |
| Frames | 11,892 (avg 626/seq) |
| Generation time | 199 s (2-core CPU, 480×360) |
| Export: boxes / visible keypoints | 50,625 / 202,164 |
| Split balance (frames) | train 4,033 / val 3,936 / test 3,923 |
| Per-class segments (smoke) | 8 step classes ×7–9, standby 73, irrelevant 6 |
| Validation | PASS — missing files, duplicates, leakage, corruption, bboxes, keypoints, temporal, class balance |
| Tests | 37/37 pass in ~20 s |

Full-config sizing (user machine): 12 subjects × 6 scenarios × 3 speeds =
216 sequences + 84 clips ≈ 300 sequences, ~160–190k frames, ~1–3 GB (mp4v).
Generation ≈ 25–40 min single-core.

## 6. Failures encountered & resolved

1. `SceneState` aliasing between dry-run and synthesis (pre-opened box lost)
   → copies. Caught by test before dataset impact.
2. Python 3.11 f-string parser rejecting `f"…{d.get('k')}]…"` → precompute.
3. PEP 668 system-pip in sandbox → train scripts use PATH python + NO_DEPS.
4. Head geometry (detached, drawn at nose) → head center + neck.
5. `pre_state` not attached to Segment → fixed.
6. Flat-vs-nested config typing (skin_tones) → fixed.

No unresolved failures.

## 7. Phase 1.5 verification gate (MASTER_PROMPT §5)

### Quantitative dataset analysis

- **Class balance (smoke):** every step class has ≥ 7 segment samples;
  full config yields ~216 step sequences → ≥ 25 per step class × 3 speeds.
  `standby` is intentionally the majority (background class) — handled later
  by class-balanced loss / window sampling.
- **Sequence coverage:** all 6 scenarios × 3 speeds × 12 subjects; every
  step appears in correct order, out-of-order, repeated, incomplete, and
  with pre-conditions violated by design (out-of-order).
- **Annotation quality:** 100% by construction (renderer = annotator);
  validator re-checks bboxes/keypoints/timeline on a frame sample; 0 errors.
- **Train/val/test separation:** subject-disjoint (12 subjects → 8/2/2);
  validator asserts disjointness; test injects a leakage and catches it.
- **Sufficiency for transfer learning:** YES for *fine-tuning* pretrained
  perception models (large public dataset → pretrained → fine-tune on v1,
  per master prompt §1.2). NO as the sole source for full robustness —
  sim-to-real gap is the dominant risk (see below).

### Confidence: **74/100**

Why this confidence:
- Experiment definition is complete, validated, config-driven, and covers
  every master-prompt scenario type; the FSM contract is unambiguous.
- Dataset tooling is deterministic, provenance-complete, and all 9 mandatory
  validation checks pass; 37 tests green.
- Physical consistency is enforced (preconditions + state dry-run).
- The generator is reproducible to the byte (verified).

Remaining uncertainty:
- Sim-to-real gap is unquantified (no real footage anywhere in the pipeline
  yet). This is the single biggest threat to final on-board accuracy.
- The actual SIH26174 procedure may differ from SIH26174-BAS01 (portal text
  not available); cheap to fix (YAML), but must be confirmed.
- Renderer realism is "clean schematic" (stick limbs, flat background) —
  fine for transfer fine-tuning and FSM logic tests, but detector fine-tuning
  from a strong public pretrain may still see a large domain shift.
- Full-size dataset not yet generated here (sandbox CPU budget) — sized and
  smoke-verified, but the 300-sequence run happens on the user machine.

Better alternatives considered:
- **Record real webcam footage now** (best realism; needs user's hardware +
  a person + a replica of the rack layout). If feasible before Phase 2,
  recommend it: same annotation format, mixed training, smaller sim-to-real
  gap. Cost: days of collection + labeling effort.
- **Renderer v1.1** (textures, depth cueing, richer lighting, more
  silhouettes) — moderate effort, partial realism gain.
- **Cut-paste real people frames** (from public video) into the scene —
  high effort, moderate realism, worse control over hand-object contact.
- **Public datasets only** — rejected (no procedure semantics; D-1).

### Questions for the user (master prompt §5)

> Q1: What is your confidence from 0–100 that the dataset and experiment
> definition are sufficient for the next phase?
> **Agent answer: 74/100** — sufficient for transfer-learning fine-tuning and
> all system-level logic; not sufficient to guarantee real-world accuracy
> without either (a) real footage added, or (b) accepting a measured
> sim-to-real gap at the Phase 2.5/3.5 gates.

> Q2: Is there a better dataset-generation / annotation / augmentation /
> split strategy than the current one?
> **Agent answer:** the structure (deterministic synthetic + subject-disjoint
> splits + exact GT + scenario catalog) is the right backbone. The two
> upgrades worth doing — in order of value: (1) **add real recorded footage
> in the same format** (user-side), (2) renderer v1.1 realism pass. No
> change is recommended to the split strategy (subject-disjoint is the
> standard leak-free approach) or the annotation format (covers detection,
> pose, hands, objects, timeline, and anomaly events).

**Recommendation: PROCEED (to Phase 2) — with the standing option for the
user to inject real footage or the official problem text at any point before
Phase 3 training runs.**

**Do you want to proceed to the next phase, or investigate an alternative?**
