#!/usr/bin/env bash
# =============================================================================
# SIH26174 — Training pipeline entry point (Linux)
# =============================================================================
# Usage:
#   chmod +x train_linux.sh
#   ./train_linux.sh                    # run all implemented stages
#   ./train_linux.sh --with-generate    # generate dataset first, then train
#   ./train_linux.sh --dry-run          # print what would run
#   DATASET=data/dataset DATASET_VERSION=v1 DEVICE=cuda ./train_linux.sh
#
# Environment variables (all optional):
#   DATASET          dataset root dir      (default: data/dataset)
#   DATASET_VERSION  dataset version       (default: v1)
#   DEVICE           auto|cuda|cpu         (default: auto)
#   SKIP_STAGES      comma list of stage numbers to skip, e.g. "3,4"
#
# Stages:
#   1 dataset validation        (implemented — Phase 1)
#   2 format export (YOLO/COCO) (implemented — Phase 1)
#   3 detector fine-tune        (Phase 2 — YOLO26 candidate)
#   4 pose fine-tune            (Phase 2 — RTMPose candidate)
#   5 HAR training              (Phase 3 — CTR-GCN candidate)
#   6 temporal refinement       (Phase 3 — TCN ablation)
#   7 deployment export         (Phase 5 — ONNX/TensorRT)
#
# Each stage logs to logs/train_<timestamp>_<stage>.log. Missing stage runners
# (phases not yet implemented) are reported as SKIP and the script exits 3
# (pipeline incomplete) — it never pretends a skipped stage succeeded.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"
REPO="$(pwd)"

WITH_GENERATE=0
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --with-generate) WITH_GENERATE=1 ;;
    --dry-run) DRY_RUN=1 ;;
  esac
done

DATASET="${DATASET:-data/dataset}"
DATASET_VERSION="${DATASET_VERSION:-v1}"
DEVICE="${DEVICE:-auto}"
DATASET_DIR="${REPO}/${DATASET}/${DATASET_VERSION}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${REPO}/logs"
mkdir -p "$LOG_DIR" runs/detector runs/pose runs/har runs/fusion runs/deployment
SUMMARY="${LOG_DIR}/train_${TS}_summary.log"

log()  { echo "[train] $*" | tee -a "$SUMMARY"; }

INCOMPLETE=0
run_stage() { # run_stage <no> <name> <runner_script> [args...]
  local no="$1" name="$2" runner="$3"
  shift 3
  case "${SKIP_STAGES:-}" in *"$no"*) log "SKIP stage $no ($name)"; return 0 ;; esac
  if [[ ! -f "scripts/${runner}.py" ]]; then
    log "SKIP stage $no ($name) — runner scripts/${runner}.py not implemented yet (see phase docs)"
    INCOMPLETE=1
    return 0
  fi
  log "stage $no: $name"
  local logf="${LOG_DIR}/train_${TS}_${no}_${name// /_}.log"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "  (dry-run) $PYBIN scripts/${runner}.py $*"
    return 0
  fi
  if ! "$PYBIN" "scripts/${runner}.py" "$@" > "$logf" 2>&1; then
    echo "[train] STAGE $no FAILED — last 40 log lines:" | tee -a "$SUMMARY"
    tail -40 "$logf" | tee -a "$SUMMARY"
    exit 1
  fi
  log "  done → $logf"
}

log "============================================================"
log " SIH26174 training pipeline — $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "============================================================"

# --- 1. environment validation ------------------------------------------------
# Uses the Python from PATH - activate your venv/conda env first, or set
# PYTHON=/path/to/python. Set NO_DEPS=1 to skip the pip install step.
if [[ -n "${PYTHON:-}" ]]; then
  PYBIN="$PYTHON"
else
  PYBIN="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$PYBIN" ]]; then log "FAIL: python3/python not found on PATH"; exit 1; fi
PYVER="$($PYBIN -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')"
log "python: $PYBIN ($PYVER)"
if [[ "$DRY_RUN" != "1" ]]; then
  "$PYBIN" -c "
import sys
ok = sys.version_info >= (3, 10)
status = 'OK' if ok else 'FAIL (need >= 3.10)'
print('[train] python version check: ' + status)
sys.exit(0 if ok else 1)
"
  if [[ "${NO_DEPS:-0}" == "1" ]]; then
    log "NO_DEPS=1 - skipping dependency install"
  elif "$PYBIN" -c "import numpy, cv2, yaml, sklearn, tqdm" 2>/dev/null; then
    log "dependencies already present - skipping pip install"
  else
    log "installing dependencies (requirements.txt + requirements-train.txt)..."
    "$PYBIN" -m pip install --quiet -r requirements.txt
    "$PYBIN" -m pip install --quiet -r requirements-train.txt
  fi
fi

# --- 2. GPU detection -----------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1 || echo 'unknown')"
  log "GPU: ${GPU_LINE}"
else
  log "GPU: none detected (CPU-only run — expect long training times)"
fi
log "device: $DEVICE"

# --- 3. config + dataset ----------------------------------------------------------
for f in config/experiment.yaml config/config.yaml config/dataset.yaml; do
  if [[ ! -f "$f" ]]; then log "FAIL: missing $f"; exit 1; fi
done
if [[ "$WITH_GENERATE" == "1" ]]; then
  log "generating dataset → $DATASET_DIR"
  if [[ "$DRY_RUN" != "1" ]]; then
    "$PYBIN" scripts/generate_dataset.py --config config/dataset.yaml --out "$DATASET_DIR" \
      | tee -a "$SUMMARY"
  fi
fi
if [[ ! -f "$DATASET_DIR/manifest.json" ]]; then
  log "FAIL: dataset manifest not found at $DATASET_DIR/manifest.json"
  log "      generate it first:  $PYBIN scripts/generate_dataset.py"
  exit 1
fi
log "dataset: $DATASET_DIR"

# --- 4. reproducibility record -------------------------------------------------------
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
{
  echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $GIT_COMMIT"
  echo "dataset: $DATASET_DIR"
  echo "device: $DEVICE"
  echo "python: $PYVER"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
  fi
} > "runs/train_${TS}_repro.txt"
tee -a "$SUMMARY" < "runs/train_${TS}_repro.txt"

# --- 5. stages -------------------------------------------------------------------------
run_stage 1 "dataset validation" validate_dataset --dataset "$DATASET_DIR" --report-json "${DATASET_DIR}/validation_report.json"
run_stage 2 "format export" export_coco --dataset "$DATASET_DIR"

# Phase 2+ runners appear as those phases land:
run_stage 3 "detector fine-tune" train_detector
run_stage 4 "pose fine-tune" train_pose
run_stage 5 "har training" train_har
run_stage 6 "temporal refinement" train_fusion
run_stage 7 "deployment export" export_models

# --- 6. summary ------------------------------------------------------------------------
if [[ "$INCOMPLETE" == "1" ]]; then
  log "RESULT: INCOMPLETE — implemented stages passed; remaining phases not yet implemented."
  log "summary: $SUMMARY"
  exit 3
fi
log "RESULT: SUCCESS — all stages complete."
log "summary: $SUMMARY"
exit 0
