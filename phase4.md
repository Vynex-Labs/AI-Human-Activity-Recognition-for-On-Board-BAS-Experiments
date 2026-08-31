# Phase 4 — Experiment Validation & Application Logic

**Status:** ⬜ NOT STARTED (pending Phase 1.5 gate approval)

## Objectives (MASTER_PROMPT §8)

Convert action recognition into experiment understanding:

- **FSM engine** (`src/sih26174/fsm/`) — deterministic, driven entirely by
  `config/experiment.yaml` (`steps`, `fsm` section). Handles: correct step,
  skipped step, out-of-order, repeated, unknown, low-confidence, timeout,
  camera interruption, tracking loss, recovery (`reanchor_last_confirmed`).
- **Next-step suggestion** with confidence after each confirmed step.
- **Voice alerts** — offline TTS (Piper preferred, espeak-ng fallback); all
  strings from `experiment.yaml`; no network.
- **Structured logs** — timestamped JSON events (schema in
  `docs/experiment.md` §9), buffered + non-blocking (never stalls inference).
- **Video** — local recording thread (H.264) + RTSP stream to configured IP;
  both read from bounded frame queues; failures isolated (stream dies →
  recording + AI continue; log fails → local buffer).
- **GUI** — lightweight Flask dashboard: live frame, current/next step,
  confidence, event feed, resource meters. Reads a state file; never blocks
  the pipeline.

## Phase 4.5 verification requirements

Test matrix (from master prompt): correct sequence, skipped step,
out-of-order, repeated, incomplete, uncertain recognition, unknown action,
tracking loss, camera interruption, recovery/restart. Measure sequence
accuracy, skipped/out-of-order recall, false alerts, missed alerts, response
latency, recovery time. Default to FSM; justify any neural/probabilistic
replacement with evidence.

## Planned tests

`tests/test_fsm.py` — replay synthetic `timeline.json` files (all 6 scenario
types) through the FSM with a stub HAR (GT actions + confidence noise) and
assert every expected event (skipped/out-of-order/repeated/incomplete) and
voice/log side effect.

## Results / decisions

(none yet)

## Verification

(not run yet)
