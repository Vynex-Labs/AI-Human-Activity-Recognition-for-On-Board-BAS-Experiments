# Phase 3 — Human Activity Recognition

**Status:** ⬜ NOT STARTED (pending Phase 1.5 gate approval)

## Objectives (MASTER_PROMPT §7)

Build the HAR system:

- **Features — skeleton:** joint positions, angles, velocities,
  accelerations, relative joint distances, body-root-relative coordinates,
  confidence values (body-relative normalization per decision D-2).
- **Features — object interaction:** hand→object distance, wrist→object
  distance, object proximity, relative motion, contact/proximity state,
  object identity, object trajectory.
- **Fusion:** skeleton + hands + objects → single feature vector per frame.
- **Models:** baseline LSTM/GRU → TCN, ST-GCN, CTR-GCN (initial production
  candidate) → TCN temporal refinement head. Transfer learning where useful.
- **Training data:** fixed windows over `converted/` annotations, labels from
  `timeline.json` segments (including inserted reposition segments as
  `standby`).

## Planned experiments

| Experiment | Purpose |
|------------|---------|
| LSTM/GRU baseline | lower bound + latency reference |
| ST-GCN | spatial-temporal graph reference |
| CTR-GCN | preferred production candidate (confidence-robust) |
| CTR-GCN ± TCN head | does TCN pay its latency cost? |
| Feature ablations | skeleton-only / +hands / +objects / +hands+objects |
| Speed variants (0.7/1.0/1.3) | robustness to pace |
| Irrelevant/standby confusion | false-positive rate on background |

## Phase 3.5 gate requirements

Compare all models × feature sets on the held-out test split; measure
accuracy, precision, recall, macro-F1, confusion matrix, temporal detection
delay, speed robustness, irrelevant-movement FPR. Select the **smallest model
satisfying accuracy + latency**; record decision log entries. TCN is adopted
only if it improves the production system measurably.

## Results / decisions

(none yet)

## Verification

(not run yet)
