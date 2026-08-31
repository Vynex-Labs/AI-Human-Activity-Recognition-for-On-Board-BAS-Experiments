#!/usr/bin/env python3
"""Generate the SIH26174 synthetic dataset (Phase 1).

Examples:
  python scripts/generate_dataset.py                      # full config
  python scripts/generate_dataset.py --smoke              # tiny CI subset
  python scripts/generate_dataset.py --seed 42 --per-combo 2
  python scripts/generate_dataset.py --out /data/sih26174/dataset/v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from sih26174.dataset.schema import sha256_str  # noqa: E402
from sih26174.dataset.synth.generate import generate_all  # noqa: E402
from sih26174.experiment import load_experiment  # noqa: E402


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
            timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SIH26174 synthetic dataset")
    ap.add_argument("--config", default=str(REPO / "config/dataset.yaml"))
    ap.add_argument("--experiment", default=str(REPO / "config/experiment.yaml"))
    ap.add_argument("--out", default=None, help="dataset root (default <repo>/<output.dataset_root>/<version>)")
    ap.add_argument("--smoke", action="store_true", help="tiny deterministic subset for CI")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--per-combo", type=int, default=None)
    ap.add_argument("--subjects", type=int, default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    config_sha = sha256_str(cfg_path.read_text(encoding="utf-8"))

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.per_combo is not None:
        cfg["per_combo"] = args.per_combo
    if args.subjects is not None:
        cfg.setdefault("subjects", {})["count"] = args.subjects

    exp = load_experiment(args.experiment)

    if args.smoke:
        sm = cfg.get("smoke", {})
        cfg["subjects"] = {**cfg.get("subjects", {}), "count": int(sm.get("subjects", 3))}
        cfg["per_combo"] = int(sm.get("per_combo", 1))
        cfg["scenarios_all"] = list(sm.get("scenarios", ["correct"]))
        cfg["speeds_all"] = [float(s) for s in sm.get("speeds", [1.0])]
        cfg["standby_clips"] = int(sm.get("standby_clips", 4))
        cfg["irrelevant_clips"] = int(sm.get("irrelevant_clips", 6))
        if sm.get("resolution"):
            cfg["resolution"] = list(sm["resolution"])
        # keep at least one subject per split
        cfg["splits"] = {"train": 1, "val": 1, "test": 1}
    else:
        cfg.setdefault("scenarios_all", [
            "correct", "skipped_step", "out_of_order", "repeated_step",
            "incomplete_step", "irrelevant_movement"])
        cfg.setdefault("speeds_all", [0.7, 1.0, 1.3])

    out_root = Path(args.out) if args.out else REPO / cfg.get("output", {}).get("dataset_root", "data/dataset")
    out_root = out_root / cfg.get("output", {}).get("version", "v1")
    if out_root.exists():
        print(f"NOTE: {out_root} already exists — regenerating (deterministic overwrite).")

    print(f"generating dataset → {out_root}")
    print(f"  subjects={cfg.get('subjects', {}).get('count')} "
          f"scenarios={cfg.get('scenarios_all')} speeds={cfg.get('speeds_all')} "
          f"res={cfg.get('resolution')} fps={cfg.get('fps')} seed={cfg.get('seed')}")
    summary = generate_all(
        cfg, exp, out_root,
        seed=int(cfg.get("seed", 0)),
        git_commit=_git_commit(),
        config_sha=config_sha,
    )
    print("-" * 64)
    print(f"DONE: {summary['sequences']} sequences, {summary['frames']} frames "
          f"in {summary['elapsed_s']}s")
    print(f"per-class: {summary['per_class']}")
    print(f"per-scenario: {summary['per_scenario']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
