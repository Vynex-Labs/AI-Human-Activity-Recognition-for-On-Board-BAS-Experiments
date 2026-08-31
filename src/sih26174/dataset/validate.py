"""Dataset validation tool (Phase 1).

Implements the mandatory dataset checks from MASTER_PROMPT.md §5:

  missing files          — every manifest sequence has video + annotations +
                           timeline + meta
  invalid annotations    — JSON parse, schema fields, value ranges
  duplicate samples      — same (subject, scenario, speed, seed) twice
  class imbalance        — per-class counts vs thresholds
  train/val/test leakage — subject sets disjoint across splits
  corrupted frames       — video decodes to end; no all-black frames
  invalid bounding boxes — within frame, w/h > 0
  invalid keypoints      — counts (17/21), ranges, visibility
  temporal annotation
                           errors — segment contiguity, ordering, frame count
                           vs video

Run: python scripts/validate_dataset.py --dataset data/dataset/v1
Exit code 0 = PASS, 1 = FAIL. Report: JSON + console summary.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ..experiment import Experiment
from .schema import (
    AnnotationError, N_HAND, N_POSE, read_json, read_jsonl, validate_bbox,
    validate_keypoints, validate_timeline,
)


@dataclass
class Report:
    dataset: str
    n_sequences: int = 0
    n_frames: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)
    per_class: dict[str, int] = field(default_factory=dict)
    per_scenario: dict[str, int] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def validate_dataset(dataset_dir: str | Path, experiment: Experiment,
                     min_class_count: int = 4, check_frames_every: int = 10) -> Report:
    dataset_dir = Path(dataset_dir)
    rep = Report(dataset=str(dataset_dir))
    t0 = time.time()

    # --- manifest ---------------------------------------------------------
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        rep.error(f"manifest.json missing at {manifest_path}")
        return rep
    try:
        manifest = read_json(manifest_path)
    except (json.JSONDecodeError, OSError) as e:
        rep.error(f"manifest.json unreadable: {e}")
        return rep

    classes_path = dataset_dir / "classes.json"
    if not classes_path.exists():
        rep.error("classes.json missing")
    har_classes = set(experiment.har_classes) | {experiment.unknown_label}
    det_classes = set(experiment.detection_classes)

    W, H = manifest.get("resolution", [640, 480])
    fps = manifest.get("fps", 30)

    # --- leakage: subjects disjoint across splits --------------------------
    splits: dict[str, list[str]] = manifest.get("splits", {})
    seen: dict[str, str] = {}
    leak = False
    for split, ids in splits.items():
        for sid in ids:
            if sid in seen and seen[sid] != split:
                rep.error(f"LEAKAGE: subject {sid} in both {seen[sid]} and {split}")
                leak = True
            seen[sid] = split
    rep.checks["split_leakage"] = "FAIL" if leak else "PASS"

    # --- per sequence -------------------------------------------------------
    seqs = manifest.get("sequences", [])
    if not seqs:
        rep.error("manifest lists no sequences")
        return rep

    key = lambda s: (s.get("subject"), s.get("scenario"), s.get("speed"), s.get("seed"))
    seen_keys: set = set()
    frame_total = 0

    for s in seqs:
        sid = s.get("id", "?")
        d = dataset_dir / s.get("dir", f"sequences/{sid}")
        video = d / "video.mp4"
        ann = d / "annotations.jsonl"
        tl = d / "timeline.json"
        meta = d / "meta.json"
        for f in (video, ann, tl, meta):
            if not f.exists():
                rep.error(f"{sid}: missing file {f.name}")
        if not video.exists() or not ann.exists() or not tl.exists():
            continue

        if key(s) in seen_keys:
            rep.error(f"{sid}: duplicate sample key {key(s)}")
        seen_keys.add(key(s))

        # timeline
        try:
            timeline = read_json(tl)
        except (json.JSONDecodeError, OSError) as e:
            rep.error(f"{sid}: timeline.json unreadable: {e}")
            continue

        # video decode check
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            rep.error(f"{sid}: video.mp4 cannot be opened (corrupted?)")
            continue
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if timeline.get("frames") != n_video:
            rep.error(f"{sid}: timeline frames={timeline.get('frames')} != video frames={n_video}")
        all_black = 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % check_frames_every == 0 and frame is not None:
                if int(frame.mean()) < 1.0:
                    all_black += 1
            idx += 1
        cap.release()
        if all_black:
            rep.error(f"{sid}: {all_black} all-black frames (corruption)")
        frame_total += n_video

        # timeline structure
        segs = timeline.get("segments", [])
        errs = validate_timeline(timeline, har_classes, W, H, frames_expected=n_video)
        for e in errs:
            rep.error(f"{sid}: {e}")
        for seg in segs:
            if seg.get("class") in har_classes:
                rep.per_class[seg["class"]] = rep.per_class.get(seg["class"], 0) + 1
        scenario = timeline.get("scenario") or s.get("scenario", "?")
        rep.per_scenario[scenario] = rep.per_scenario.get(scenario, 0) + 1
        rep.split_counts[timeline.get("split", "?")] = \
            rep.split_counts.get(timeline.get("split", "?"), 0) + 1
        for ev in timeline.get("events", []):
            if ev.get("type") not in ("skipped", "out_of_order", "repeated",
                                      "incomplete", "unknown", "low_confidence"):
                rep.error(f"{sid}: unknown event type {ev.get('type')!r}")

        # annotations (sampled structural validation: every 10th + first/last)
        try:
            records = read_jsonl(ann)
        except AnnotationError as e:
            rep.error(f"{sid}: {e}")
            continue
        if len(records) != n_video:
            rep.error(f"{sid}: annotations lines={len(records)} != video frames={n_video}")
        sample_idx = {0, len(records) - 1} | set(range(0, len(records), check_frames_every))
        for i in sorted(sample_idx):
            r = records[i]
            if r.get("frame") != i:
                rep.error(f"{sid}: annotation frame index mismatch at line {i}: {r.get('frame')}")
                continue
            p = r.get("person")
            try:
                if p is not None:
                    validate_bbox(p["bbox"], W, H, f"{sid} f{i} person.bbox")
                    validate_keypoints(p["pose"], N_POSE, W, H, f"{sid} f{i} pose")
                    if "left_hand" in p:
                        validate_keypoints(p["left_hand"], N_HAND, W, H, f"{sid} f{i} left_hand")
                    if "right_hand" in p:
                        validate_keypoints(p["right_hand"], N_HAND, W, H, f"{sid} f{i} right_hand")
                for o in r.get("objects", []):
                    oid = o.get("id")
                    ocls = o.get("class")
                    if o.get("visible", True):
                        validate_bbox(o["bbox"], W, H, f"{sid} f{i} obj[{oid}].bbox")
                    if ocls not in det_classes:
                        rep.error(f"{sid} f{i}: unknown object class {ocls!r}")
            except AnnotationError as e:
                rep.error(f"{sid}: {e}")
                if len(rep.errors) > 200:
                    rep.error(f"{sid}: … stopped after 200 errors")
                    return rep

    rep.n_sequences = len(seqs)
    rep.n_frames = frame_total
    rep.checks["missing_files"] = "PASS" if not any("missing file" in e for e in rep.errors) else "FAIL"
    rep.checks["corrupted_frames"] = "PASS" if not any("corrupt" in e or "all-black" in e for e in rep.errors) else "FAIL"
    rep.checks["duplicates"] = "PASS" if not any("duplicate" in e for e in rep.errors) else "FAIL"
    rep.checks["temporal"] = "PASS" if not any("segment" in e or "frame" in e for e in rep.errors) else "FAIL"

    # class imbalance
    if rep.per_class:
        missing = [c for c in experiment.har_classes if c not in rep.per_class]
        low = {c: n for c, n in rep.per_class.items() if n < min_class_count}
        if missing:
            rep.warn(f"classes with zero samples: {missing}")
        if low:
            rep.warn(f"low sample count (<{min_class_count}): {low}")
        rep.checks["class_balance"] = "WARN" if (missing or low) else "PASS"
    else:
        rep.checks["class_balance"] = "FAIL"
        rep.error("no class counts obtained")

    rep.elapsed_s = round(time.time() - t0, 1)
    return rep


def print_report(rep: Report) -> None:
    print("=" * 64)
    print(f"DATASET VALIDATION — {rep.dataset}")
    print("=" * 64)
    print(f"sequences: {rep.n_sequences}   frames: {rep.n_frames}   time: {rep.elapsed_s}s")
    for k, v in rep.checks.items():
        print(f"  check {k:<18} {v}")
    if rep.per_class:
        print("per-class samples:")
        for c, n in sorted(rep.per_class.items()):
            print(f"    {c:<24} {n}")
    if rep.per_scenario:
        print("per-scenario sequences:")
        for c, n in sorted(rep.per_scenario.items()):
            print(f"    {c:<24} {n}")
    if rep.split_counts:
        print(f"splits: {rep.split_counts}")
    for w in rep.warnings[:10]:
        print(f"  WARN: {w}")
    if rep.errors:
        print(f"\n  {len(rep.errors)} ERRORS (first 20):")
        for e in rep.errors[:20]:
            print(f"    ERROR: {e}")
    print("\nRESULT:", "PASS ✅" if rep.ok else "FAIL ❌")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Validate SIH26174 dataset")
    ap.add_argument("--dataset", default="data/dataset/v1")
    ap.add_argument("--experiment", default="config/experiment.yaml")
    ap.add_argument("--report-json", default=None, help="write JSON report here")
    ap.add_argument("--min-class-count", type=int, default=4)
    args = ap.parse_args(argv)

    from ..experiment import load_experiment
    experiment = load_experiment(args.experiment)
    rep = validate_dataset(args.dataset, experiment, min_class_count=args.min_class_count)
    print_report(rep)
    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "ok": rep.ok,
            "dataset": rep.dataset,
            "n_sequences": rep.n_sequences,
            "n_frames": rep.n_frames,
            "checks": rep.checks,
            "per_class": rep.per_class,
            "per_scenario": rep.per_scenario,
            "split_counts": rep.split_counts,
            "warnings": rep.warnings,
            "errors": rep.errors,
            "elapsed_s": rep.elapsed_s,
        }, indent=2))
        print(f"report written: {out}")
    return 0 if rep.ok else 1
