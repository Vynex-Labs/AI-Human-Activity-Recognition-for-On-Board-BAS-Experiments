"""Dataset schema tests (Phase 1)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.dataset.schema import (  # noqa: E402
    AnnotationError, FrameAnnotation, ActionSegment, validate_bbox,
    validate_keypoints, validate_timeline,
)

HAR = {"standby", "pick_up_vial", "irrelevant"}


def test_frame_roundtrip():
    fa = FrameAnnotation(frame=3, t=0.1, person={"id": 1}, objects=[{"id": "x"}])
    d = __import__("json").loads(fa.to_json())
    fa2 = FrameAnnotation.from_dict(d)
    assert fa2.frame == 3 and fa2.person == {"id": 1} and fa2.objects == [{"id": "x"}]


def test_bbox_validation():
    assert validate_bbox([0, 0, 10, 10], 100, 100, "t") == (0, 0, 10, 10)
    with pytest.raises(AnnotationError):
        validate_bbox([95, 0, 10, 10], 100, 100, "t")   # outside
    with pytest.raises(AnnotationError):
        validate_bbox([0, 0, 0, 5], 100, 100, "t")      # zero width
    with pytest.raises(AnnotationError):
        validate_bbox([0, 0, 5], 100, 100, "t")         # malformed


def test_keypoint_validation():
    kps = [[10.0, 10.0, 1.0]] * 17
    assert len(validate_keypoints(kps, 17, 100, 100, "t")) == 17
    with pytest.raises(AnnotationError):
        validate_keypoints(kps[:16], 17, 100, 100, "t")
    with pytest.raises(AnnotationError):
        validate_keypoints(kps + [[10, 10, 1.5]], 18, 100, 100, "t")  # v > 1
    with pytest.raises(AnnotationError):
        validate_keypoints(kps + [[999, 999, 1.0]], 18, 100, 100, "t")  # far outside


def _tl(segments, frames, cls_ok=True):
    return {
        "seq_id": "T1", "frames": frames, "fps": 30,
        "segments": segments,
        "events": [],
    }


def test_timeline_valid():
    segs = [
        {"idx": 0, "class": "standby", "step": None, "start_frame": 0, "end_frame": 10, "complete": True},
        {"idx": 1, "class": "pick_up_vial", "step": 1, "start_frame": 10, "end_frame": 20, "complete": True},
    ]
    assert validate_timeline(_tl(segs, 20), HAR) == []


def test_timeline_detects_gap():
    segs = [
        {"idx": 0, "class": "standby", "step": None, "start_frame": 0, "end_frame": 10, "complete": True},
        {"idx": 1, "class": "pick_up_vial", "step": 1, "start_frame": 15, "end_frame": 25, "complete": True},
    ]
    errs = validate_timeline(_tl(segs, 25), HAR)
    assert any("gap" in e for e in errs)


def test_timeline_detects_bad_class():
    segs = [{"idx": 0, "class": "dance", "step": None, "start_frame": 0, "end_frame": 10, "complete": True}]
    errs = validate_timeline(_tl(segs, 10), HAR)
    assert any("unknown class" in e for e in errs)


def test_timeline_detects_truncation():
    segs = [{"idx": 0, "class": "standby", "step": None, "start_frame": 0, "end_frame": 10, "complete": True}]
    errs = validate_timeline(_tl(segs, 20), HAR)
    assert any("segments end at" in e for e in errs)


def test_segment_frames():
    s = ActionSegment(idx=0, cls="standby", step=None, start_frame=5, end_frame=50)
    assert s.frames == 45
