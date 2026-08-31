# test.md — Test matrix

Status: Phase 1 tests implemented + passing (37/37). Later phases add rows.

## Implemented (Phase 1) — run with `python -m pytest tests/ -q`

| Area | File | Tests | What it proves |
|------|------|-------|----------------|
| Experiment model | `tests/test_experiment.py` | 6 | YAML loads; step ordering; step 4 = move_yellow_box; vocabulary; transitions; broken YAML rejected; voice strings present |
| Config | `tests/test_config.py` | 5 | default load; env overrides (str/int, nested); missing file/section rejected |
| Dataset schema | `tests/test_dataset_schema.py` | 8 | roundtrip; bbox/keypoint/timeline validation incl. gap, bad class, truncation |
| Synthetic logic | `tests/test_synth.py` | 10 | all templates present; canonical plan final state; 5 scenario builders × seeds; repeated-plan box double-move; incomplete marking; precondition violations raise; body geometry ranges; continuity insert / no-insert |
| Integration | `tests/test_dataset_integration.py` | 5 | micro dataset generates; validator PASS; **determinism (identical video SHA-256 across regenerations)**; validator detects corrupt annotation; validator detects split leakage |

**Current result:** 37 passed (~20 s, dev sandbox).

## Mandatory dataset checks → tests (MASTER_PROMPT §5)

| Check | Where enforced |
|-------|----------------|
| missing files | `validate.py` per-sequence file check |
| invalid annotations | `validate.py` frame sampling + schema checks |
| duplicate samples | `validate.py` key uniqueness (subject, scenario, speed, seed) |
| class imbalance | `validate.py` per-class counts vs threshold (warning) |
| train/val/test leakage | `validate.py` subject disjointness + injected-leakage test |
| corrupted frames | `validate.py` full decode + all-black detection |
| invalid bounding boxes | `validate.py` + `schema.validate_bbox` (unit-tested) |
| invalid keypoints | `validate.py` + `schema.validate_keypoints` (unit-tested) |
| temporal annotation errors | `validate.py` timeline contiguity/coverage (unit + integration) |

## Planned (later phases)

| Phase | Tests |
|-------|-------|
| 2 | detector/pose/hands/tracker unit tests on micro dataset; sync test; FPS/latency smoke |
| 3 | feature pipeline unit tests; window builder; model train/eval smoke (tiny epochs) |
| 4 | FSM replay tests (all 6 scenarios + failure injections: tracking loss, low confidence, unknown, timeout); log schema tests; recorder/streamer failure isolation |
| 5 | export parity (ONNX vs PyTorch on sample); warm-up smoke; queue boundedness |
| 6 | full robustness matrix replay (phase6.md) |

## Regression policy

- Every phase must leave `pytest` green before its verification gate.
- Dataset changes require re-running `validate_dataset.py` + integration tests.
- Model changes require re-running that phase's benchmark scripts; results
  appended (never overwritten) to the relevant `runs/<stage>/` metrics.
