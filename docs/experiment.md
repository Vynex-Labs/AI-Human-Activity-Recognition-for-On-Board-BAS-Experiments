# SIH26174-BAS01 — Experiment Specification

**Status:** DEFINED (Phase 1)
**Machine-readable source of truth:** `config/experiment.yaml`

> **Provenance note.** The public SIH26174 problem statement (ISRO, Smart
> India Hackathon 2026 — "AI Human Activity Recognition for On-board BAS
> Experiments") is available on the sih.gov.in portal behind login; its full
> text is not in this repository. The master prompt fixes one concrete
> requirement — Step 4 is "Move yellow box" (action `move_yellow_box`) — and
> requires the experiment to be *configurable* (`experiment.yaml`). This
> document defines a complete, self-consistent 8-step onboard BAS procedure
> satisfying that constraint. **If the full problem statement text is
> provided, update `config/experiment.yaml` + this file; the pipeline reads
> everything from the YAML, so no code change is required.**

## 1. Mission context

Fixed-payload camera mounted on an onboard BAS (bioscience / analytical
science) rack. A crew member performs a predefined vial-loading procedure.
The assistant continuously recognizes the activity, validates the sequence
against the predefined procedure, suggests the next step, and alerts on
anomalies.

## 2. Objects in the scene

| Object id      | Detection class | Instance | Notes                                   |
|----------------|-----------------|----------|------------------------------------------|
| `person`       | `person`        | 1        | Crew member                              |
| `sample_vial_a`| `sample_vial`   | A        | Primary sample vial → chamber (Step 3)   |
| `sample_vial_b`| `sample_vial`   | B        | Spare vial → yellow box (Step 6)         |
| `yellow_box`   | `yellow_box`    | 1        | Hinged-lid stowage box                   |
| `chamber`      | `chamber`       | 1        | Fixed experiment chamber                 |
| `bench_rack`   | `bench_rack`    | 1        | Fixed rack / workbench surface           |

Detection classes (5): `person`, `sample_vial`, `yellow_box`, `chamber`, `bench_rack`.

## 3. Canonical procedure (8 steps)

| Step | Action                | What happens (physical)                                                        | Duration @1.0× |
|------|-----------------------|----------------------------------------------------------------------------------|----------------|
| 1    | `pick_up_vial`        | Reach to rack, grasp vial A                                                     | ~3.5 s         |
| 2    | `move_vial_to_chamber`| Carry vial A to chamber                                                          | ~4.0 s         |
| 3    | `insert_vial`         | Insert vial A into chamber (chamber locks, indicator on)                         | ~3.0 s         |
| 4    | `move_yellow_box`     | **Move yellow box** from stowage to work area (two-handed)                       | ~5.0 s         |
| 5    | `open_yellow_box`     | Open box lid                                                                      | ~2.5 s         |
| 6    | `place_vial_in_box`   | Grasp vial B from rack, place into open box                                      | ~6.0 s         |
| 7    | `close_yellow_box`    | Close box lid                                                                     | ~2.5 s         |
| 8    | `return_yellow_box`   | Return box to stowage position (two-handed)                                       | ~5.0 s         |

HAR class list = the 8 step actions + `standby` + `irrelevant` (10 classes).
`unknown` is an inference-only label (never in training data).

## 4. Pose / hand requirements per action

| Action                 | Hands required            | Pose requirement (body-relative)                                  |
|------------------------|---------------------------|--------------------------------------------------------------------|
| `pick_up_vial`         | right                     | wrist within 15 cm of vial; grasp close at end                      |
| `move_vial_to_chamber` | right (carrying)          | wrist tracks vial; root translates toward chamber                  |
| `insert_vial`          | right                     | wrist descends into chamber mouth; release                          |
| `move_yellow_box`      | both (grip box sides)     | both wrists on box sides; box + root translate together             |
| `open_yellow_box`      | right                     | wrist at lid; lid angle 0°→90°                                      |
| `place_vial_in_box`    | right (pick+carry+place)  | wrist at rack, then above open box; release                         |
| `close_yellow_box`     | right                     | wrist at lid; lid angle 90°→0°                                      |
| `return_yellow_box`    | both                      | mirror of Step 4                                                     |
| `standby`              | none                      | wrists near rest position; low velocity                             |
| `irrelevant`           | any                       | no object state change; hands ≥ 40 cm from experiment objects       |

## 5. Hand–object interaction model

Interaction state is fully determined by `(hand, object)` proximity +
grasp flag (used for both synthetic GT and the Phase 3 interaction features):

```
contact(hand, obj)  ⇔  dist(wrist(hand), obj.center) < obj.grasp_radius
held(obj)           ⇔  previous frame contact AND obj.state changed to 'in_hand'
released(obj)       ⇔  contact ends while obj over its target receptacle
```

Object state machine:

```
vial A: rack → in_hand(right) → chamber
vial B: rack → in_hand(right) → in_box
box:    stowed(position) ↔ work(position),  lid: closed ↔ open
chamber: empty → filled (locked)
```

## 6. Invalid / anomaly scenarios (must be detectable)

| Scenario              | Definition (dataset + test)                                                    |
|-----------------------|----------------------------------------------------------------------------------|
| `skipped_step`        | A step is omitted (e.g., box pre-opened → Step 5 absent)                          |
| `out_of_order`        | Two adjacent steps executed in the wrong order (e.g., box moved before vial insert) |
| `repeated_step`       | One step executed twice                                                           |
| `incomplete_step`     | Action starts, is abandoned before `min_completion_fraction` (default 0.6)       |
| `irrelevant_movement` | Off-procedure motion interleaved (wiping, gesturing, pacing)                      |
| `low_confidence`      | Recognition confidence < `min_action_confidence` (0.75) → do not advance FSM      |
| `unknown_action`      | Motion not in vocabulary → `unknown`, logged, FSM unchanged                       |
| `tracking_loss`       | Person invisible / tracker lost > `tracking_loss_pause_s` → FSM paused, re-anchor |
| `camera_interrupt`    | Frames lost → resume, continue local recording, retry stream                     |

## 7. FSM contract (Phase 4 implements; semantics fixed here)

```
IDLE → STEP_1 → STEP_2 → … → STEP_8 → DONE
```

- **Advance** only on recognized action == expected action of current step,
  confidence ≥ 0.75, duration ≥ 0.6 × min_duration.
- **Next-step suggestion** always emitted after each confirmed step
  (confidence = P(expected next action) from HAR).
- **Skipped step** detected when a step-k action is confirmed while
  step < k is not complete → voice warning naming the missing step.
- **Out-of-order** = unexpected action that belongs to a *different* pending
  step → `warn_and_pause` (announce expected vs detected, do not advance).
- **Repeated** = action of already-complete step → allowed, logged.
- **Timeout** = `step_timeout_s` (120 s) with no recognized activity on the
  current step → reminder voice alert.
- **Recovery** = `reanchor_last_confirmed` after tracking loss / interruption.

## 8. Voice alerts (offline)

All strings live in `config/experiment.yaml` (`voice_complete`,
`voice_next_hint`) plus warning templates in `fsm` section. No network.
Engine: offline TTS (Piper preferred, espeak-ng fallback).

## 9. Structured log format (Phase 4 emits)

```json
{
  "timestamp": "2026-09-01T10:24:31.482Z",
  "seq_id": "S01_train_correct_0001",
  "step": 4,
  "action": "move_yellow_box",
  "status": "completed",
  "confidence": 0.94,
  "frame_start": 912,
  "frame_end": 1061,
  "t_start_s": 30.4,
  "t_end_s": 35.37,
  "event": null
}
```

`event` ∈ `null | skipped | out_of_order | repeated | incomplete | unknown |
low_confidence | tracking_loss | camera_interrupt | timeout`.
