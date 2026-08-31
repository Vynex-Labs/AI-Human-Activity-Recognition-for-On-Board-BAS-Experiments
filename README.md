# SIH26174 — AI Human Activity Recognition for On-board BAS Experiments

**Smart India Hackathon 2026 · ISRO · Smart Automation track**

An offline, edge-deployable AI assistant for a fixed-payload camera watching an
on-board BAS (bioscience / analytical science) experiment rack. It recognizes
the crew member's activity, validates it against the predefined experiment
procedure, suggests the next expected step, detects skipped / out-of-order /
repeated steps, issues offline voice alerts, writes timestamped structured
logs, records video locally, streams video to a specified IP, and provides a
monitoring GUI.

> **Authoritative specification:** [`MASTER_PROMPT.md`](MASTER_PROMPT.md) —
> read it before contributing. `AGENT.md` is the live project state.

## Current status (Phase 1.5 — dataset verification gate)

| Phase | Name | Status |
|-------|------|--------|
| 1 | Dataset & experiment definition | ✅ IMPLEMENTED + TESTED (smoke) |
| 1.5 | Dataset verification gate | ⏸ AWAITING USER REVIEW |
| 2 | Perception (detection/pose/hands/tracking) | ⬜ NOT STARTED |
| 3 | HAR (skeleton + object fusion) | ⬜ NOT STARTED |
| 4 | Experiment FSM, voice, video, GUI | ⬜ NOT STARTED |
| 5 | Edge deployment & performance | ⬜ NOT STARTED |
| 6 | Final validation & benchmark | ⬜ NOT STARTED |

**Nothing has been trained anywhere yet.** This sandbox (2 CPU cores, 3.8 GB
RAM, no GPU) hosts code + lightweight validation only; heavy training runs on
the user's machine via `train_linux.sh` / `train_windows.bat`.

## What exists right now

```
config/experiment.yaml    the 8-step procedure, actions, FSM thresholds, voice
config/config.yaml        global config (paths, hardware, precision, app)
config/dataset.yaml       synthetic dataset generation config
docs/experiment.md        full experiment specification
docs/annotation_format.md dataset v1 format (JSONL + MP4 + manifest)
docs/architecture.md      target architecture + module map
src/sih26174/
  config.py               config loading + env overrides (SIH26174_*)
  experiment.py           experiment model (validated, config-driven)
  dataset/                schema, synthetic generator, validator
scripts/
  generate_dataset.py     deterministic synthetic dataset generator
  validate_dataset.py     dataset validation (all mandatory checks)
  export_coco.py          YOLO labels + COCO-style pose export
train_linux.sh / train_windows.bat
  training entry points (stages 1–2 live; 3–7 appear as phases land)
tests/                    37 pytest tests (all passing, ~20 s)
```

The experiment (SIH26174-BAS01, configurable — change the YAML, not code):

```
1 pick_up_vial → 2 move_vial_to_chamber → 3 insert_vial → 4 move_yellow_box
→ 5 open_yellow_box → 6 place_vial_in_box → 7 close_yellow_box → 8 return_yellow_box
```

## Quickstart

```bash
# 1. environment (venv recommended)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. generate + validate a small smoke dataset (~3 min on a laptop CPU)
python scripts/generate_dataset.py --smoke
python scripts/validate_dataset.py --dataset data/dataset/v1

# 3. run the tests
python -m pytest tests/ -q

# 4. full training pipeline (GPU machine)
./train_linux.sh                # or: train_windows.bat
```

## Training & inference

```bash
# Linux
./train_linux.sh --with-generate     # dataset → validate → export → model stages
NO_DEPS=1 ./train_linux.sh           # skip pip if deps already installed
DATASET=/data/ds DEVICE=cuda ./train_linux.sh

# Windows (Command Prompt or PowerShell)
train_windows.bat
```

Reproducibility: every training run records timestamp, git commit, dataset
path, device, and python version in `runs/train_<ts>_repro.txt`; generated
datasets are deterministic from (seed, generator version, config files) and
carry full provenance in `manifest.json` + per-sequence `meta.json`.

## Architecture (target)

```
camera → YOLO26* → RTMPose* → MediaPipe Hands* → OC-SORT*
       → synchronized perception → body-relative features
       → skeleton+object fusion → CTR-GCN* → TCN* → action probabilities
       → experiment FSM (experiment.yaml)
       → next-step | skipped | out-of-order | valid
       → offline voice + structured JSON logs
       → local recording + RTSP-to-IP stream + monitoring GUI
```

\* candidates from the master prompt's working hypothesis — each is subject to
the Phase 2.5 / 3.5 / 5.5 benchmark gates and may be replaced by a measured
better option. See `AGENT.md` decision log.

## Key files

- `MASTER_PROMPT.md` — authoritative spec & operating contract
- `AGENT.md` — current phase, decisions, requirement traceability, next action
- `AGENT_REVIEW.md` — per-phase review log (what worked, what failed, gates)
- `phase1.md … phase6.md` — phase docs
- `speed.md` / `precision.md` — performance & precision tracking
- `test.md` — test matrix
- `techstack.md` — actual technologies & versions in use

## Repository layout

```
config/     experiment.yaml, config.yaml, dataset.yaml
docs/       experiment.md, annotation_format.md, architecture.md
src/        sih26174 package (dataset now; perception/har/fsm/video/gui later)
scripts/    CLI entry points
tests/      pytest suite
data/       generated datasets (gitignored)
runs/       detector/ pose/ har/ fusion/ deployment/ (gitignored)
logs/       training & system logs (gitignored)
```
