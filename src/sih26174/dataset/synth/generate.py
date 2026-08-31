"""Synthetic dataset generator (Phase 1).

Deterministic: (seed, generator version, dataset.yaml, experiment.yaml)
fully determines the output. Produces per sequence: video.mp4,
annotations.jsonl, timeline.json, meta.json; plus dataset-level
manifest.json and classes.json (see docs/annotation_format.md).

Scenario plans are built from the experiment model (config-driven):
  correct, skipped_step, out_of_order, repeated_step, incomplete_step,
  irrelevant_movement — see docs/experiment.md §6.

Design notes
------------
* The plan builder dry-runs SceneState through template events so every
  template precondition is validated BEFORE any frame is rendered.
* Synthesis replays the same events; state at synthesis time always matches
  the dry-run state (invariant checked implicitly by template re-validation).
* Short "standby" reposition segments are inserted between segments whose
  start/end poses differ by more than a threshold, so the body never
  teleports (matters for out-of-order / repeated scenarios).
* Incomplete steps are cut at `min_completion_fraction` (experiment.fsm) —
  later events are not applied and the box/vial stay mid-motion.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2

from ...experiment import Experiment
from ..schema import ActionSegment, AnomalyEvent, write_json, write_jsonl, sha256_file, sha256_str
from .motions import EVENTS, MotionError, template_for
from .renderer import render
from .scene import (
    BENCH_TOP, BOX_STOW_X, BOX_TOP, BOX_W, BOX_WORK_X, CHAMBER_X0, CHAMBER_X1,
    CHAMBER_Y0, CHAMBER_Y1, SCENE_H, SCENE_W, VIAL_H, VIAL_W, PERSON_HOME_X,
    BodyFrame, Camera, HandTarget, SceneState, Subject, solve_body,
)

GENERATOR_VERSION = "1.0.0"
INCOMPLETE_FRACTION_DEFAULT = 0.6


@dataclass
class Segment:
    cls: str
    step: int | None
    duration_s: float
    complete: bool = True
    anomaly: AnomalyEvent | None = None
    keyframes: object = None
    pre_state: SceneState | None = None
    _fps: int = 30

    def set_fps(self, fps: int) -> None:
        self._fps = fps

    @property
    def n_frames(self) -> int:
        if not self.complete:
            return max(5, int(round(self.duration_s * self._fps * INCOMPLETE_FRACTION_DEFAULT)))
        return max(3, int(round(self.duration_s * self._fps)))


@dataclass
class TransKF:
    """Keyframe for an inserted reposition (continuity) segment."""
    t: float
    root_x: float
    lean: float | None = None
    left: tuple | None = None
    right: tuple | None = None
    lid: float | None = None
    box_x: float | None = None
    events: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Plan building
# ---------------------------------------------------------------------------

class PlanBuilder:
    """Builds a list of Segments for a scenario, dry-running SceneState so
    all template preconditions are validated before rendering."""

    def __init__(self, exp: Experiment, rng: random.Random,
                 base_durations: dict[str, float], speed: float):
        self.exp = exp
        self.rng = rng
        self.base_durations = base_durations
        self.speed = speed
        self._state = SceneState()

    def _dur(self, cls: str) -> float:
        base = self.base_durations.get(cls, 3.0)
        return base * self.speed * self.rng.uniform(0.9, 1.1)

    def _seg(self, cls: str, step: int | None,
             anomaly: AnomalyEvent | None = None, complete: bool = True,
             pre_state: SceneState | None = None) -> Segment:
        if pre_state is not None:
            self._state = pre_state.copy()
        kfs = template_for(cls)(self._state, self.rng)
        # dry-run the state events so later templates see correct preconditions
        for k in kfs:
            for name in k.events:
                EVENTS[name](self._state)
        return Segment(cls=cls, step=step, duration_s=self._dur(cls),
                       complete=complete, anomaly=anomaly, keyframes=kfs,
                       pre_state=pre_state.copy() if pre_state is not None else None)

    def correct(self) -> list[Segment]:
        segs = [self._seg("standby", None)]
        for s in self.exp.steps:
            segs.append(self._seg(s.action, s.step))
        segs.append(self._seg("standby", None))
        return segs

    def skipped_step(self) -> list[Segment]:
        variant = self.rng.choice(["open_box", "return_box"])
        if variant == "open_box":
            # Box arrives pre-opened: Step 5 (open_yellow_box) not performed.
            pre = SceneState()
            pre.lid = 90.0
            segs = [self._seg("standby", None,
                              anomaly=AnomalyEvent("skipped", 5, 0, "box pre-opened; open motion not performed"),
                              pre_state=pre)]
            for s in self.exp.steps:
                if s.step == 5:
                    continue
                segs.append(self._seg(s.action, s.step))
        else:
            # Box never returned: Step 8 omitted.
            segs = [self._seg("standby", None,
                              anomaly=AnomalyEvent("skipped", 8, 0, "yellow box left in work area"))]
            for s in self.exp.steps:
                if s.step == 8:
                    continue
                segs.append(self._seg(s.action, s.step))
        segs.append(self._seg("standby", None))
        return segs

    def out_of_order(self) -> list[Segment]:
        # Box sequence (4-7) performed before chamber load (3): 1,2,4,5,6,7,3
        order = [1, 2, 4, 5, 6, 7, 3]
        segs = [self._seg("standby", None)]
        for n in order:
            s = self.exp.step_by_number(n)
            anomaly = None
            if n == 4:
                anomaly = AnomalyEvent(
                    "out_of_order", 4, 0,
                    f"expected step 3 ({self.exp.step_by_number(3).action}), detected step 4 ({s.action})")
            segs.append(self._seg(s.action, s.step, anomaly=anomaly))
        segs.append(self._seg("standby", None))
        return segs

    def repeated_step(self) -> list[Segment]:
        # Step 4 executed twice (box repositioned a second time).
        segs = [self._seg("standby", None)]
        for s in self.exp.steps:
            segs.append(self._seg(s.action, s.step))
            if s.step == 4:
                segs.append(self._seg("move_yellow_box", 4,
                                      anomaly=AnomalyEvent("repeated", 4, 0,
                                                           "move_yellow_box executed twice")))
        segs.append(self._seg("standby", None))
        return segs

    def incomplete_step(self) -> list[Segment]:
        last = self.exp.last_step
        segs = [self._seg("standby", None)]
        for s in self.exp.steps:
            if s.step == last.step:
                segs.append(self._seg(s.action, s.step, complete=False,
                                      anomaly=AnomalyEvent("incomplete", last.step, 0,
                                                           f"{last.action} abandoned before completion")))
            else:
                segs.append(self._seg(s.action, s.step))
        segs.append(self._seg("standby", None))
        return segs

    def irrelevant_movement(self) -> list[Segment]:
        segs = [self._seg("standby", None)]
        for s in self.exp.steps:
            segs.append(self._seg(s.action, s.step))
            if s.step in (3, 6):
                segs.append(self._seg("irrelevant", None))
        segs.append(self._seg("standby", None))
        return segs

    def short_clip(self, cls: str) -> list[Segment]:
        return [self._seg(cls, None)]


# ---------------------------------------------------------------------------
# Continuity: insert short standby "reposition" segments when consecutive
# segments would make the body teleport.
# ---------------------------------------------------------------------------

def _resolve(v, kf_root_x: float, side: str, subject: Subject) -> tuple[float, float, float]:
    if v is None:
        r = subject.rest_hand_at(kf_root_x, "left" if side == "L" else "right")
        return (r.x, r.y, r.open)
    return v


def _pose_at(seg: Segment, subject: Subject, end: bool) -> tuple[float, tuple, tuple]:
    kf = seg.keyframes[-1] if end else seg.keyframes[0]
    return kf.root_x, _resolve(kf.left, kf.root_x, "L", subject), _resolve(kf.right, kf.root_x, "R", subject)


def _pose_distance(a, b) -> float:
    d = abs(a[0] - b[0])
    for ha, hb in zip(a[1:3], b[1:3]):
        d = max(d, math.hypot(ha[0] - hb[0], ha[1] - hb[1]))
    return d


def insert_continuity(segs: list[Segment], subject: Subject, rng: random.Random,
                      speed: float, threshold: float = 0.18) -> list[Segment]:
    out: list[Segment] = [segs[0]]
    for nxt in segs[1:]:
        a = _pose_at(out[-1], subject, end=True)
        b = _pose_at(nxt, subject, end=False)
        if _pose_distance(a, b) > threshold:
            t = Segment(cls="standby", step=None,
                        duration_s=rng.uniform(0.6, 1.2) / max(speed, 1e-3),
                        keyframes=[
                            TransKF(0.0, a[0], None, a[1], a[2]),
                            TransKF(1.0, b[0], None, b[1], b[2]),
                        ])
            out.append(t)
        out.append(nxt)
    return out


# ---------------------------------------------------------------------------
# Frame synthesis
# ---------------------------------------------------------------------------

def _interp(values: list[tuple[float, float]], t: float) -> float:
    """Piecewise cosine interpolation over sorted (t, value) pairs."""
    if not values:
        return 0.0
    if t <= values[0][0]:
        return values[0][1]
    if t >= values[-1][0]:
        return values[-1][1]
    for i in range(len(values) - 1):
        t0, v0 = values[i]
        t1, v1 = values[i + 1]
        if t0 <= t <= t1:
            u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            e = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))
            return v0 + (v1 - v0) * e
    return values[-1][1]


def _build_channel(kfs, attr: str, default: float) -> list[tuple[float, float]]:
    vals = [(k.t, getattr(k, attr)) for k in kfs if getattr(k, attr, None) is not None]
    if not vals:
        return [(0.0, default)]
    if vals[0][0] > 0.0:
        vals = [(0.0, default)] + vals
    if vals[-1][0] < 1.0:
        vals = vals + [(1.0, vals[-1][1])]
    return vals


def _hand_channel(kfs, side: str, subject: Subject) -> list[tuple[float, tuple[float, float, float]]]:
    pts = []
    for k in kfs:
        v = k.left if side == "L" else k.right
        if v is None:
            v = _resolve(None, k.root_x, side, subject)
        pts.append((k.t, v))
    if pts[0][0] > 0.0:
        pts = [(0.0, _resolve(None, pts[0][1][0], side, subject))] + pts
    if pts[-1][0] < 1.0:
        pts = pts + [(1.0, pts[-1][1])]
    return pts


def _interp3(ch, t: float) -> tuple[float, float, float]:
    x = _interp([(a, b[0]) for a, b in ch], t)
    y = _interp([(a, b[1]) for a, b in ch], t)
    o = _interp([(a, b[2]) for a, b in ch], t)
    return x, y, o


def synthesize_sequence(
    seq_id: str, subject: Subject, segs: list[Segment], fps: int,
    resolution: tuple[int, int], cfg: dict, out_dir: Path,
    seed: int, git_commit: str, config_sha: str,
) -> tuple[dict, dict]:
    """Render one sequence to disk; returns (timeline, meta)."""
    rng = random.Random(seed)
    cam = Camera.sample(rng, resolution[0], resolution[1], cfg.get("camera", {}))
    state = SceneState()
    if segs and segs[0].pre_state is not None:
        state = segs[0].pre_state
        segs[0].pre_state = None

    out_dir.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_dir / "video.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, resolution)
    if not vw.isOpened():
        raise RuntimeError(f"VideoWriter failed for {out_dir}")

    tremor = float(cfg.get("motion", {}).get("tremor_px", 1.5))
    jsonl: list[str] = []
    frame_i = 0
    segment_records: list[ActionSegment] = []
    events_out: list[AnomalyEvent] = []
    applied_events: list[list] = []

    for seg_i, seg in enumerate(segs):
        n = seg.n_frames
        start_frame = frame_i
        if seg.anomaly is not None:
            events_out.append(AnomalyEvent(seg.anomaly.type, seg.anomaly.step,
                                           start_frame, seg.anomaly.note))

        is_trans = isinstance(seg.keyframes[0], TransKF)
        if not is_trans:
            # re-validate preconditions against the live state
            template_for(seg.cls)(state, rng)

        root_ch = _build_channel(seg.keyframes, "root_x", PERSON_HOME_X)
        lean_ch = _build_channel(seg.keyframes, "lean", 0.0)
        lid_ch = _build_channel(seg.keyframes, "lid", state.lid)
        box_ch = _build_channel(seg.keyframes, "box_x", state.box_x)
        l_ch = _hand_channel(seg.keyframes, "L", subject)
        r_ch = _hand_channel(seg.keyframes, "R", subject)
        ev_kfs: list[tuple[float, str]] = []
        if not is_trans:
            for k in seg.keyframes:
                for name in k.events:
                    ev_kfs.append((k.t, name))

        for j in range(n):
            t = 0.0 if n == 1 else j / (n - 1)
            while ev_kfs and ev_kfs[0][0] <= t + 1e-6:
                name = ev_kfs.pop(0)[1]
                EVENTS[name](state)
                applied_events.append([name, frame_i])
            root_x = _interp(root_ch, t)
            lean = _interp(lean_ch, t)
            state.lid = _interp(lid_ch, t)
            state.box_x = _interp(box_ch, t)
            lx, ly, lo = _interp3(l_ch, t)
            rx, ry, ro = _interp3(r_ch, t)
            body = solve_body(subject, root_x, lean,
                              HandTarget(lx, ly, lo), HandTarget(rx, ry, ro),
                              tremor, rng)
            img = render(cam, state, body, subject, frame_i, seed + frame_i)
            vw.write(img)
            jsonl.append(_annotation_record(frame_i, t, cam, state, body, fps).to_json())
            frame_i += 1

        segment_records.append(ActionSegment(
            idx=seg_i, cls=seg.cls, step=seg.step,
            start_frame=start_frame, end_frame=frame_i, complete=seg.complete))

    vw.release()

    timeline = {
        "seq_id": seq_id,
        "subject": subject.id,
        "split": subject.split,
        "scenario": None,   # caller fills
        "speed": None,      # caller fills
        "fps": fps,
        "frames": frame_i,
        "duration_s": round(frame_i / fps, 3),
        "segments": [s.to_dict() for s in segment_records],
        "events": [e.to_dict() for e in events_out],
        "final_object_state": state.snapshot(),
    }
    meta = {
        "seq_id": seq_id,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "git_commit": git_commit,
        "config_sha256": config_sha,
        "subject_params": {
            "height_scale": subject.s,
            "skin": list(subject.skin),
            "suit": list(subject.suit),
        },
        "camera": {
            "scale": round(cam.scale, 4),
            "rotate_deg": round(cam.rotate_deg, 3),
            "brightness": round(cam.brightness, 3),
            "contrast": round(cam.contrast, 3),
            "gamma": round(cam.gamma, 3),
        },
        "state_events": applied_events,
    }
    write_jsonl(out_dir / "annotations.jsonl", jsonl)
    write_json(out_dir / "timeline.json", timeline)
    write_json(out_dir / "meta.json", meta)
    return timeline, meta


def _annotation_record(frame_i: int, t: float, cam: Camera, state: SceneState,
                       body: BodyFrame, fps: int):
    def px(x, y):
        return cam.transform(x, y)

    def occl(wrist):
        wx, wy = wrist
        if state.lid > 30 and abs(wx - state.box_x) < 0.24 and BOX_TOP - 0.05 < wy < BENCH_TOP:
            return 0.45
        if CHAMBER_X0 + 0.15 < wx < CHAMBER_X1 - 0.15 and CHAMBER_Y0 < wy < CHAMBER_Y0 + 0.35:
            return 0.6
        return 1.0

    pose = []
    for i, (x, y, v) in enumerate(body.pose):
        v2 = v
        if i in (9, 10):
            v2 = v * occl(body.wrist_l if i == 9 else body.wrist_r)
        X, Y = px(x, y)
        pose.append([round(X, 1), round(Y, 1), round(v2, 2)])

    def hand(lms, wrist):
        o = occl(wrist) if wrist else 1.0
        out = []
        for i, (x, y, v) in enumerate(lms):
            v2 = v * (o if i <= 4 else min(1.0, o + 0.15))
            X, Y = px(x, y)
            out.append([round(X, 1), round(Y, 1), round(v2, 2)])
        return out

    xs = [p[0] for p in pose if p[2] > 0]
    ys = [p[1] for p in pose if p[2] > 0]
    if xs:
        x0, y0 = max(0, int(min(xs)) - 3), max(0, int(min(ys)) - 3)
        x1, y1 = min(cam.width, int(max(xs)) + 3), min(cam.height, int(max(ys)) + 3)
        person = {
            "id": 1, "visible": True,
            "bbox": [x0, y0, max(1, x1 - x0), max(1, y1 - y0)],
            "pose": pose,
            "left_hand": hand(body.left_hand, body.wrist_l),
            "right_hand": hand(body.right_hand, body.wrist_r),
            "tracking_state": "confirmed",
            "det_conf": 0.95,
        }
    else:
        person = None

    objects: list[dict] = []

    def obj(obj_id: str, cls: str, bbox, state_str: str, extra: dict | None = None) -> dict:
        d = {"id": obj_id, "class": cls, "visible": bbox is not None,
             "bbox": bbox, "state": state_str}
        if extra:
            d.update(extra)
        return d

    if state.vial_a == "rack":
        objects.append(obj("sample_vial_a", "sample_vial",
                           cam.rect(0.80 - VIAL_W / 2, BENCH_TOP - VIAL_H, 0.80 + VIAL_W / 2, BENCH_TOP), "rack"))
    elif state.vial_a == "in_hand" and body.wrist_r:
        d = _hand_dir(body)
        cx = body.wrist_r[0] + d[0] * 0.07
        cy = body.wrist_r[1] + d[1] * 0.07
        objects.append(obj("sample_vial_a", "sample_vial",
                           cam.rect(cx - VIAL_W / 2, cy - VIAL_H / 2, cx + VIAL_W / 2, cy + VIAL_H / 2), "in_hand"))
    else:
        objects.append(obj("sample_vial_a", "sample_vial", None, "chamber"))

    if state.vial_b == "rack":
        objects.append(obj("sample_vial_b", "sample_vial",
                           cam.rect(1.05 - VIAL_W / 2, BENCH_TOP - VIAL_H, 1.05 + VIAL_W / 2, BENCH_TOP), "rack"))
    elif state.vial_b == "in_hand" and body.wrist_r:
        d = _hand_dir(body)
        cx = body.wrist_r[0] + d[0] * 0.07
        cy = body.wrist_r[1] + d[1] * 0.07
        objects.append(obj("sample_vial_b", "sample_vial",
                           cam.rect(cx - VIAL_W / 2, cy - VIAL_H / 2, cx + VIAL_W / 2, cy + VIAL_H / 2), "in_hand"))
    else:
        objects.append(obj("sample_vial_b", "sample_vial", None, "in_box"))

    # yellow box — bbox must include the open lid
    bx = state.box_x
    ang = math.radians(state.lid)
    pts = [(bx - BOX_W / 2, BOX_TOP), (bx + BOX_W / 2, BENCH_TOP), (bx + BOX_W / 2, BOX_TOP),
           (bx + BOX_W / 2 - 0.50 * math.sin(ang), BOX_TOP - 0.50 * math.cos(ang))]
    xs = [cam.transform(p[0], p[1])[0] for p in pts]
    ys = [cam.transform(p[0], p[1])[1] for p in pts]
    X0, Y0 = max(0, int(min(xs))), max(0, int(min(ys)))
    X1, Y1 = min(cam.width, int(max(xs)) + 1), min(cam.height, int(max(ys)) + 1)
    box_state = ("stowed" if abs(bx - BOX_STOW_X) < 0.05
                 else "work" if abs(bx - BOX_WORK_X) < 0.05 else "moving")
    objects.append(obj("yellow_box", "yellow_box", [X0, Y0, max(1, X1 - X0), max(1, Y1 - Y0)],
                       box_state, {"lid_angle": round(state.lid, 1)}))
    objects.append(obj("chamber", "chamber",
                       cam.rect(CHAMBER_X0, CHAMBER_Y0, CHAMBER_X1, CHAMBER_Y1),
                       "filled" if state.chamber_filled else "empty"))
    objects.append(obj("bench_rack", "bench_rack",
                       cam.rect(0.02, 1.98, SCENE_W - 0.02, SCENE_H), "fixed"))

    from ..schema import FrameAnnotation
    return FrameAnnotation(frame=frame_i, t=round(t / 1.0, 4), person=person, objects=objects)


def _hand_dir(body: BodyFrame) -> tuple[float, float]:
    if body.wrist_r and body.elbow_r:
        dx = body.wrist_r[0] - body.elbow_r[0]
        dy = body.wrist_r[1] - body.elbow_r[1]
        n = math.hypot(dx, dy) or 1e-6
        return dx / n, dy / n
    return 0.0, -1.0


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def build_subjects(cfg: dict, seed: int, splits: dict) -> list[Subject]:
    rng = random.Random(seed * 7 + 1)
    subj_cfg = cfg.get("subjects", {})
    count = int(subj_cfg.get("count", 12))
    hs = subj_cfg.get("height_scale", [0.85, 1.10])
    skins = [tuple(c) for c in subj_cfg.get("skin_tones", [[74, 133, 176]])]
    suits = [tuple(c) for c in subj_cfg.get("suit_colors", [[90, 120, 190]])]
    n_train = int(splits.get("train", 8))
    n_val = int(splits.get("val", 2))
    out: list[Subject] = []
    for i in range(count):
        sub = Subject(seed, i, rng.uniform(*hs),
                      skins[rng.randrange(len(skins))],
                      suits[rng.randrange(len(suits))])
        sub.split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
        out.append(sub)
    return out


def _clamp_durations(segs: list[Segment], max_frames: int) -> None:
    total = sum(s.n_frames for s in segs)
    if total > max_frames:
        scale = (max_frames - 10) / total
        for s in segs:
            s.duration_s *= scale


def generate_all(cfg: dict, exp: Experiment, out_root: Path, seed: int,
                 git_commit: str, config_sha: str) -> dict:
    """Generate the full dataset. Returns summary dict."""
    W, H = (int(v) for v in cfg["resolution"])
    fps = int(cfg["fps"])
    subjects = build_subjects(cfg, seed, cfg.get("splits", {}))
    scenarios = cfg.get("scenarios_all", [
        "correct", "skipped_step", "out_of_order", "repeated_step",
        "incomplete_step", "irrelevant_movement"])
    speeds = [float(s) for s in cfg.get("speeds_all", [0.7, 1.0, 1.3])] or [1.0]
    base_durations = dict(cfg.get("motion", {}).get("base_durations_s", {}))
    max_frames = int(cfg.get("output", {}).get("max_seq_frames", 1200))
    per_combo = int(cfg.get("per_combo", 1))

    t_start = time.time()
    seq_records = []
    per_class: dict[str, int] = {c: 0 for c in exp.har_classes}
    per_scenario: dict[str, int] = {}
    total_frames = 0
    counter = 0

    def run_one(seq_id: str, subject: Subject, scenario: str, speed: float,
                segs: list[Segment]) -> None:
        nonlocal total_frames
        for s in segs:
            s.set_fps(fps)
        subject_rng = random.Random(seed + counter * 31 + 7)
        cont = insert_continuity(segs, subject, subject_rng, speed)
        for s in cont:
            s.set_fps(fps)
        _clamp_durations(cont, max_frames)
        seed_seq = seed * 100000 + counter * 101 + int(sha256_str(seq_id)[:8], 16) % 9973
        timeline, meta = synthesize_sequence(
            seq_id, subject, cont, fps, (W, H), cfg,
            out_root / "sequences" / seq_id, seed_seq, git_commit, config_sha)
        timeline["scenario"] = scenario
        timeline["speed"] = speed
        write_json(out_root / "sequences" / seq_id / "timeline.json", timeline)
        for seg in timeline["segments"]:
            per_class[seg["class"]] = per_class.get(seg["class"], 0) + 1
        per_scenario[scenario] = per_scenario.get(scenario, 0) + 1
        total_frames += timeline["frames"]
        seq_records.append({
            "id": seq_id,
            "dir": f"sequences/{seq_id}",
            "subject": subject.id,
            "split": subject.split,
            "scenario": scenario,
            "speed": speed,
            "frames": timeline["frames"],
            "seed": seed_seq,
            "actions": [s["class"] for s in timeline["segments"] if s["step"] is not None],
            "events": [e["type"] for e in timeline["events"]],
            "sha256_video": sha256_file(out_root / "sequences" / seq_id / "video.mp4"),
        })
        print(f"  [{len(seq_records):3d}] {seq_id}  frames={timeline['frames']}  "
              f"events={timeline['events'] and [e['type'] for e in timeline['events']] or '-'}")

    # main sequences: subject × scenario × speed × per_combo
    for subject in subjects:
        for scenario in scenarios:
            for speed in speeds:
                for _k in range(per_combo):
                    counter += 1
                    builder = PlanBuilder(exp, random.Random(seed + counter * 131),
                                          base_durations, speed)
                    segs = builder.correct() if scenario == "correct" else \
                        getattr(builder, scenario)()
                    seq_id = f"{subject.id}_{subject.split}_{scenario}_{counter:04d}"
                    run_one(seq_id, subject, scenario, speed, segs)

    # short background clips
    n_standby = int(cfg.get("standby_clips", 0))
    n_irr = int(cfg.get("irrelevant_clips", 0))
    for i in range(n_standby + n_irr):
        cls = "standby" if i < n_standby else "irrelevant"
        subject = subjects[i % len(subjects)]
        speed = speeds[i % len(speeds)]
        counter += 1
        builder = PlanBuilder(exp, random.Random(seed + counter * 131), base_durations, speed)
        segs = builder.short_clip(cls)
        seq_id = f"{subject.id}_{subject.split}_clip_{cls}_{counter:04d}"
        run_one(seq_id, subject, f"clip_{cls}", speed, segs)

    manifest = {
        "dataset_id": exp.exp_id,
        "version": cfg.get("output", {}).get("version", "v1"),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": {
            "name": "sih26174.synth",
            "version": GENERATOR_VERSION,
            "git_commit": git_commit,
            "seed": seed,
            "config_sha256": config_sha,
            "config_file": "config/dataset.yaml",
        },
        "experiment": {"id": exp.exp_id, "file": "config/experiment.yaml"},
        "resolution": [W, H],
        "fps": fps,
        "subjects": [{"id": s.id, "height_scale": round(s.s, 3), "split": s.split}
                     for s in subjects],
        "splits": {
            "train": [s.id for s in subjects if s.split == "train"],
            "val": [s.id for s in subjects if s.split == "val"],
            "test": [s.id for s in subjects if s.split == "test"],
        },
        "sequences": seq_records,
        "counts": {
            "sequences": len(seq_records),
            "frames": total_frames,
            "per_class": per_class,
            "per_scenario": per_scenario,
        },
    }
    write_json(out_root / "manifest.json", manifest)
    write_json(out_root / "classes.json", {
        "detection": exp.detection_classes,
        "har": exp.har_classes,
        "unknown": exp.unknown_label,
    })
    return {
        "sequences": len(seq_records),
        "frames": total_frames,
        "per_class": per_class,
        "per_scenario": per_scenario,
        "elapsed_s": round(time.time() - t_start, 1),
        "out_root": str(out_root),
    }
