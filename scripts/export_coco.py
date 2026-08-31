#!/usr/bin/env python3
"""Export dataset v1 into model-consumable formats (Phase 1 → 2 handoff).

Outputs under <dataset>/converted/:
  detector/labels/<seqid>_<frame:06d>.txt   YOLO format: cls cx cy w h (normalized)
  detector/classes.json                     detection class order
  pose/<split>_pose.json                    COCO-style 17-keypoint annotations
  index_<split>.json                        per-split sequence index (video + frames)

The video files remain the single source of pixels (Phase 2's streaming video
dataset reads frames per index; no frame duplication on disk).

  python scripts/export_coco.py --dataset data/dataset/v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.dataset.schema import read_json, read_jsonl  # noqa: E402


def export(dataset_dir: Path, out_dir: Path | None = None) -> dict:
    manifest = read_json(dataset_dir / "manifest.json")
    classes = read_json(dataset_dir / "classes.json")
    det_classes = classes["detection"]
    cls_id = {c: i for i, c in enumerate(det_classes)}
    W, H = manifest["resolution"]
    out = out_dir or dataset_dir / "converted"
    (out / "detector" / "labels").mkdir(parents=True, exist_ok=True)
    (out / "pose").mkdir(parents=True, exist_ok=True)

    stats = {"frames": 0, "boxes": 0, "visible_keypoints": 0, "per_split": {}}
    index_by_split: dict[str, list[dict]] = {}
    seq_by_split: dict[str, list[dict]] = {}      # pose doc "images" (per seq)
    anns_by_split: dict[str, list[dict]] = {}

    for s in manifest["sequences"]:
        seq_dir = dataset_dir / s["dir"]
        records = read_jsonl(seq_dir / "annotations.jsonl")
        n = len(records)
        index_by_split.setdefault(s["split"], []).append({
            "seq_id": s["id"],
            "video": f"sequences/{s['id']}/video.mp4",
            "frames": n,
            "scenario": s.get("scenario"),
            "speed": s.get("speed"),
        })
        seq_id_local = len(seq_by_split.setdefault(s["split"], []))
        seq_by_split[s["split"]].append({
            "id": seq_id_local,
            "seq_id": s["id"],
            "video": f"sequences/{s['id']}/video.mp4",
            "n_frames": n,
            "width": W,
            "height": H,
        })
        stats["per_split"][s["split"]] = stats["per_split"].get(s["split"], 0) + n

        anns = anns_by_split.setdefault(s["split"], [])
        for i, r in enumerate(records):
            stats["frames"] += 1

            # --- YOLO detection labels ---
            lines = []
            for o in r.get("objects", []):
                if not o.get("visible", True) or o["class"] not in cls_id:
                    continue
                x, y, w, h = o["bbox"]
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                lines.append(f"{cls_id[o['class']]} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
            if lines:
                (out / "detector" / "labels" / f"{s['id']}_{i:06d}.txt").write_text(
                    "\n".join(lines) + "\n")
                stats["boxes"] += len(lines)

            # --- pose (COCO keypoints) ---
            p = r.get("person")
            if p is None or not p.get("pose"):
                continue
            kps = [float(v) for kp in p["pose"] for v in kp]  # flatten [x,y,v]×17
            vis = [1.0 if kps[j * 3 + 2] > 0.2 else 0.0 for j in range(17)]
            xs = [kps[j * 3] for j in range(17) if vis[j]]
            ys = [kps[j * 3 + 1] for j in range(17) if vis[j]]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys)) if xs else 0.0
            anns.append({
                "id": len(anns) + 1,
                "image_id": seq_id_local,
                "frame": i,
                "category_id": 1,
                "bbox": p["bbox"],
                "area": area,
                "num_keypoints": int(sum(vis)),
                "keypoints": kps,          # [x, y, v] × 17, COCO order
                "tracking_state": p.get("tracking_state", "confirmed"),
            })
            stats["visible_keypoints"] += int(sum(vis))

    for split, seqs in seq_by_split.items():
        doc = {
            "info": {
                "dataset": manifest.get("dataset_id", "SIH26174"),
                "split": split,
                "num_keypoints": 17,
                "keypoint_order": "COCO17",
                "note": "images = one entry per sequence; 'frame' locates the "
                        "frame inside that sequence's video",
            },
            "categories": [{"id": 1, "name": "person"}],
            "images": seqs,
            "annotations": anns_by_split.get(split, []),
        }
        (out / "pose" / f"{split}_pose.json").write_text(json.dumps(doc) + "\n")

    for split, idx in index_by_split.items():
        (out / f"index_{split}.json").write_text(json.dumps(idx, indent=1) + "\n")
    (out / "detector" / "classes.json").write_text(json.dumps(det_classes, indent=1) + "\n")
    (out / "export_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Export SIH26174 dataset to model formats")
    ap.add_argument("--dataset", default="data/dataset/v1")
    ap.add_argument("--out", default=None, help="output dir (default <dataset>/converted)")
    args = ap.parse_args()
    dataset_dir = Path(args.dataset)
    if not (dataset_dir / "manifest.json").exists():
        print(f"dataset manifest not found: {dataset_dir}", file=sys.stderr)
        return 1
    stats = export(dataset_dir, Path(args.out) if args.out else None)
    print("export complete:")
    print(f"  frames: {stats['frames']}  boxes: {stats['boxes']}  "
          f"visible keypoints: {stats['visible_keypoints']}")
    print(f"  per-split frames: {stats['per_split']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
