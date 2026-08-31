"""Annotation schema for SIH26174 dataset v1 (see docs/annotation_format.md).

Pure dataclasses + validation primitives. No I/O side effects here so the
generator and the validator can share one definition of "valid".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

N_POSE = 17          # COCO
N_HAND = 21          # MediaPipe Hands

# COCO 17 order
POSE_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
# MediaPipe 21 order: wrist, thumb(4), index(4), middle(4), ring(4), pinky(4)
HAND_NAMES = (
    ["wrist"]
    + [f"thumb_{i}" for i in range(4)]
    + [f"index_{i}" for i in range(4)]
    + [f"middle_{i}" for i in range(4)]
    + [f"ring_{i}" for i in range(4)]
    + [f"pinky_{i}" for i in range(4)]
)


class AnnotationError(ValueError):
    """Raised on structurally invalid annotations."""


@dataclass
class FrameAnnotation:
    frame: int
    t: float
    person: dict[str, Any] | None      # see docs/annotation_format.md
    objects: list[dict[str, Any]]

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "FrameAnnotation":
        return FrameAnnotation(
            frame=int(d["frame"]),
            t=float(d["t"]),
            person=d.get("person"),
            objects=d.get("objects", []),
        )


@dataclass
class ActionSegment:
    idx: int
    cls: str
    step: int | None
    start_frame: int
    end_frame: int          # exclusive
    complete: bool = True

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "class": self.cls,
            "step": self.step,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "complete": self.complete,
        }


@dataclass
class AnomalyEvent:
    type: str                # skipped | out_of_order | repeated | incomplete | unknown
    step: int | None = None
    at_frame: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "step": self.step, "at_frame": self.at_frame, "note": self.note}


# ---------------------------------------------------------------------------
# Validation primitives (shared by generate-time asserts and validate.py)
# ---------------------------------------------------------------------------

def validate_bbox(bbox: Any, width: int, height: int, where: str) -> tuple[int, int, int, int]:
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        raise AnnotationError(f"{where}: bbox must be [x,y,w,h], got {bbox!r}")
    x, y, w, h = (int(v) for v in bbox)
    if w <= 0 or h <= 0:
        raise AnnotationError(f"{where}: bbox w/h must be > 0, got {bbox!r}")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise AnnotationError(f"{where}: bbox {bbox!r} outside frame {width}x{height}")
    return x, y, w, h


def validate_keypoints(kps: Any, n: int, width: int, height: int, where: str) -> list[tuple[float, float, float]]:
    if not (isinstance(kps, (list, tuple)) and len(kps) == n):
        raise AnnotationError(f"{where}: expected {n} keypoints, got {len(kps) if hasattr(kps, '__len__') else kps!r}")
    out = []
    for i, kp in enumerate(kps):
        if not (isinstance(kp, (list, tuple)) and len(kp) == 3):
            raise AnnotationError(f"{where}[{i}]: keypoint must be [x,y,v], got {kp!r}")
        x, y, v = float(kp[0]), float(kp[1]), float(kp[2])
        if not (0.0 <= v <= 1.0):
            raise AnnotationError(f"{where}[{i}]: visibility {v} outside [0,1]")
        if v > 0.0 and not (-0.25 * width <= x <= 1.25 * width and -0.25 * height <= y <= 1.25 * height):
            # visible joints may be marginally outside the frame (clipped by
            # the body silhouette) — we allow 25% margin, more is corrupt.
            raise AnnotationError(f"{where}[{i}]: visible keypoint {kp!r} far outside frame")
        out.append((x, y, v))
    return out


def validate_timeline(timeline: dict[str, Any], har_classes: set[str],
                      width: int | None = None, height: int | None = None,
                      frames_expected: int | None = None) -> list[str]:
    """Validate timeline.json; returns list of error strings (empty = valid)."""
    errors: list[str] = []
    seq_id = timeline.get("seq_id", "<missing>")
    n = timeline.get("frames")
    if not isinstance(n, int) or n <= 0:
        errors.append(f"{seq_id}: 'frames' must be a positive int")
        return errors
    if frames_expected is not None and n != frames_expected:
        errors.append(f"{seq_id}: timeline frames={n} but video has {frames_expected}")
    segs = timeline.get("segments", [])
    if not segs:
        errors.append(f"{seq_id}: no segments")
    prev_end = 0
    for i, s in enumerate(segs):
        where = f"{seq_id}: segment[{i}]"
        if s.get("idx") != i:
            errors.append(f"{where}: idx mismatch ({s.get('idx')} != {i})")
        if s.get("class") not in har_classes:
            errors.append(f"{where}: unknown class '{s.get('class')}'")
        sf, ef = s.get("start_frame"), s.get("end_frame")
        if not (isinstance(sf, int) and isinstance(ef, int) and sf < ef):
            errors.append(f"{where}: invalid frame range {sf}..{ef}")
            continue
        if sf != prev_end:
            errors.append(f"{where}: gap/overlap — start {sf} != previous end {prev_end}")
        prev_end = ef
        if s.get("step") is not None and s.get("step") not in {s.get("step")}:
            errors.append(f"{where}: invalid step {s.get('step')}")
    if prev_end != n:
        errors.append(f"{seq_id}: segments end at {prev_end}, expected {n}")
    return errors


def validate_frame_annotation(fa: FrameAnnotation, width: int, height: int,
                              har_classes: set[str]) -> list[str]:
    """Structural validation of one frame record; returns error strings."""
    errors: list[str] = []
    where = f"frame {fa.frame}"
    try:
        if fa.person is not None:
            p = fa.person
            validate_bbox(p["bbox"], width, height, f"{where}.person.bbox")
            validate_keypoints(p["pose"], N_POSE, width, height, f"{where}.person.pose")
            if "left_hand" in p:
                validate_keypoints(p["left_hand"], N_HAND, width, height, f"{where}.person.left_hand")
            if "right_hand" in p:
                validate_keypoints(p["right_hand"], N_HAND, width, height, f"{where}.person.right_hand")
            if p.get("tracking_state") not in ("confirmed", "lost", "init", None):
                errors.append(f"{where}: invalid tracking_state {p.get('tracking_state')!r}")
        for o in fa.objects:
            where_o = f"{where}.object[{o.get('id')}]"
            if o.get("visible", True):
                validate_bbox(o["bbox"], width, height, f"{where_o}.bbox")
    except AnnotationError as e:
        errors.append(str(e))
    return errors


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_jsonl(path: Path, records: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(records) + ("\n" if records else ""))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise AnnotationError(f"{path}:{ln}: invalid JSON: {e}") from e
    return out


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
