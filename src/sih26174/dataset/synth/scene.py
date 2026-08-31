"""Synthetic scene model: layout, object state, 2D body solver, camera.

Coordinate system: scene meters. x: 0..4 (left→right), y: 0..3 (top→bottom).
The fixed-payload camera looks straight at the rack (front view); the 2D
projection is a per-sequence scale/rotate/translate about the scene center
plus photometric jitter. All values are deterministic given an RNG seed.

This is a *ground-truth generator*: what it draws is exactly what it
annotates, by construction.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

# --- scene layout (meters) ---------------------------------------------------
SCENE_W = 4.0
SCENE_H = 3.0
BENCH_TOP = 2.0
BENCH_BOTTOM = 2.14

CHAMBER_CX = 1.9
CHAMBER_X0, CHAMBER_X1 = 1.60, 2.20
CHAMBER_Y0, CHAMBER_Y1 = 1.45, 2.0
CHAMBER_MOUTH = (1.9, 1.52)

VIAL_A_POS = (0.80, 1.89)
VIAL_B_POS = (1.05, 1.89)
VIAL_W, VIAL_H = 0.09, 0.22

BOX_W, BOX_H = 0.50, 0.36
BOX_TOP = BENCH_TOP - BOX_H          # 1.64
BOX_STOW_X = 3.20
BOX_WORK_X = 2.55
BOX_WORK_X_ALT = 2.40                # small re-position (repeated-step variant)

PERSON_HOME_X = 1.55
PERSON_FEET_Y = 2.85


@dataclass
class SceneState:
    """Physical state of the scene; mutated by action keyframe events."""

    box_x: float = BOX_STOW_X
    lid: float = 0.0                 # degrees: 0 closed, 90 open
    vial_a: str = "rack"             # rack | in_hand | chamber
    vial_b: str = "rack"             # rack | in_hand | in_box
    chamber_filled: bool = False

    def copy(self) -> "SceneState":
        return SceneState(self.box_x, self.lid, self.vial_a, self.vial_b, self.chamber_filled)

    def snapshot(self) -> dict:
        return {
            "box_x": round(self.box_x, 3),
            "lid_angle": round(self.lid, 1),
            "vial_a": self.vial_a,
            "vial_b": self.vial_b,
            "chamber_filled": self.chamber_filled,
        }


# --- body model ---------------------------------------------------------------

@dataclass
class HandTarget:
    """Wrist target in scene meters + hand openness 0 (grip) .. 1 (open)."""
    x: float
    y: float
    open: float = 0.4


@dataclass
class BodyFrame:
    """Fully resolved body geometry for one frame (scene meters)."""
    root_x: float
    lean: float
    # 17 COCO keypoints as (x, y, v)
    pose: list[tuple[float, float, float]] = field(default_factory=list)
    left_hand: list[tuple[float, float, float]] = field(default_factory=list)
    right_hand: list[tuple[float, float, float]] = field(default_factory=list)
    # draw info
    wrist_l: tuple[float, float] | None = None
    wrist_r: tuple[float, float] | None = None
    elbow_l: tuple[float, float] | None = None
    elbow_r: tuple[float, float] | None = None
    shoulder_l: tuple[float, float] | None = None
    shoulder_r: tuple[float, float] | None = None
    hand_l_dir: tuple[float, float] | None = None   # palm direction (unit)
    hand_r_dir: tuple[float, float] | None = None
    open_l: float = 0.3
    open_r: float = 0.3
    head: tuple[float, float] | None = None


class Subject:
    """Synthetic crew-member identity (body size + appearance)."""

    def __init__(self, seed: int, index: int, height_scale: float,
                 skin: tuple[int, int, int], suit: tuple[int, int, int]):
        self.index = index
        self.id = f"S{index + 1:02d}"
        self.s = height_scale                    # 0.85..1.10
        self.skin = skin                          # BGR
        self.suit = suit                          # BGR
        # limb proportions (meters at s=1)
        self.arm_upper = 0.30 * self.s
        self.arm_fore = 0.28 * self.s
        self.shoulder_half = 0.17 * self.s
        self.hip_half = 0.10 * self.s
        self.torso = 0.30 * self.s
        self.leg_upper = 0.46 * self.s
        self.leg_lower = 0.47 * self.s
        self.head_r = 0.10 * self.s
        self.hip_y = PERSON_FEET_Y - (self.leg_upper + self.leg_lower)
        self.shoulder_y = self.hip_y - self.torso
        self._rng = random.Random(seed * 1000 + index)
        # appearance (BGR)
        _d = 0.78
        self.pose_colors = {
            "suit": suit,
            "suit_dark": tuple(int(c * _d) for c in suit),
            "skin": skin,
            "shoe": (45, 42, 40),
        }

    def rest_hand(self, side: str) -> HandTarget:
        dx = -self.shoulder_half * 0.95 if side == "right" else self.shoulder_half * 0.95
        x = PERSON_HOME_X + dx
        return HandTarget(x, self.hip_y + 0.14, 0.3)

    def rest_hand_at(self, root_x: float, side: str) -> HandTarget:
        dx = -self.shoulder_half * 0.95 if side == "right" else self.shoulder_half * 0.95
        return HandTarget(root_x + dx, self.hip_y + 0.14, 0.3)


def _ik_elbow(shoulder: tuple[float, float], target: tuple[float, float],
              l1: float, l2: float) -> tuple[float, float]:
    """2-bone IK; elbow biased downward (larger y)."""
    sx, sy = shoulder
    tx, ty = target
    dx, dy = tx - sx, ty - sy
    d = max(0.05, min(math.hypot(dx, dy), l1 + l2 - 1e-3))
    # scale target to be reachable (keeps annotations physically consistent)
    if d < math.hypot(dx, dy):
        f = d / max(math.hypot(dx, dy), 1e-6)
        tx, ty = sx + dx * f, sy + dy * f
    base = math.atan2(ty - sy, tx - sx)
    a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)))
    ang = math.acos(a)
    e1 = (sx + l1 * math.cos(base + ang), sy + l1 * math.sin(base + ang))
    e2 = (sx + l1 * math.cos(base - ang), sy + l1 * math.sin(base - ang))
    return e1 if e1[1] >= e2[1] else e2


def solve_body(subject: Subject, root_x: float, lean: float,
               hand_l: HandTarget | None, hand_r: HandTarget | None,
               tremor: float, rng: random.Random) -> BodyFrame:
    """Resolve a full 2D body frame (COCO 17 + 2×21 hand landmarks)."""
    s = subject.s
    hip_y = subject.hip_y
    sh_y = subject.shoulder_y + 0.02 * lean
    sh_x0 = root_x + lean
    head_c = (sh_x0, sh_y - 0.17 * s)
    nose = (sh_x0, sh_y - 0.21 * s)
    l_sh = (sh_x0 - subject.shoulder_half, sh_y)
    r_sh = (sh_x0 + subject.shoulder_half, sh_y)
    l_hip = (root_x - subject.hip_half, hip_y)
    r_hip = (root_x + subject.hip_half, hip_y)
    l_knee = (root_x - subject.hip_half, hip_y + subject.leg_upper)
    r_knee = (root_x + subject.hip_half, hip_y + subject.leg_upper)
    l_ank = (root_x - subject.hip_half * 1.1, hip_y + subject.leg_upper + subject.leg_lower)
    r_ank = (root_x + subject.hip_half * 1.1, hip_y + subject.leg_upper + subject.leg_lower)

    hl = hand_l or subject.rest_hand_at(root_x, "left")
    hr = hand_r or subject.rest_hand_at(root_x, "right")

    def wrist(shoulder, target):
        elbow = _ik_elbow(shoulder, (target.x, target.y), subject.arm_upper, subject.arm_fore)
        return elbow, (target.x, target.y)

    elbow_l, wrist_l = wrist(l_sh, hl)
    elbow_r, wrist_r = wrist(r_sh, hr)

    def jitter(p):
        return (p[0] + rng.uniform(-tremor, tremor) * 0.01,
                p[1] + rng.uniform(-tremor, tremor) * 0.01)

    V = 0.97
    pose = [
        jitter(nose),                                    # 0 nose
        (head_c[0] - 0.035 * s, head_c[1] - 0.01 * s, V),  # 1 L eye
        (head_c[0] + 0.035 * s, head_c[1] - 0.01 * s, V),  # 2 R eye
        (head_c[0] - 0.085 * s, head_c[1] + 0.01 * s, V),  # 3 L ear
        (head_c[0] + 0.085 * s, head_c[1] + 0.01 * s, V),  # 4 R ear
        l_sh, r_sh,                                     # 5,6 shoulders
        elbow_l, elbow_r,                               # 7,8 elbows
        wrist_l, wrist_r,                               # 9,10 wrists
        l_hip, r_hip,                                   # 11,12 hips
        l_knee, r_knee,                                 # 13,14 knees
        l_ank, r_ank,                                   # 15,16 ankles
    ]
    # (x, y) tuples become (x, y, v)
    pose = [
        (p[0] if len(p) == 2 else p[0], p[1] if len(p) == 2 else p[1],
         V if len(p) == 2 else p[2])
        for p in pose
    ]

    def _dir(elbow, wrist):
        dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
        n = math.hypot(dx, dy) or 1e-6
        return (dx / n, dy / n)

    bf = BodyFrame(
        root_x=root_x, lean=lean, pose=pose,
        wrist_l=wrist_l, wrist_r=wrist_r,
        elbow_l=elbow_l, elbow_r=elbow_r,
        shoulder_l=l_sh, shoulder_r=r_sh,
        hand_l_dir=_dir(elbow_l, wrist_l), hand_r_dir=_dir(elbow_r, wrist_r),
        open_l=hl.open, open_r=hr.open,
        head=head_c,
    )
    bf.left_hand = _hand_landmarks(subject, l_sh, elbow_l, wrist_l, hl, "left", tremor, rng)
    bf.right_hand = _hand_landmarks(subject, r_sh, elbow_r, wrist_r, hr, "right", tremor, rng)
    return bf


def _hand_landmarks(subject: Subject, shoulder, elbow, wrist,
                    target: HandTarget, side: str,
                    tremor: float, rng: random.Random) -> list[tuple[float, float, float]]:
    """21 MediaPipe-ordered landmarks: wrist + 5×4 finger phalanges."""
    ex, ey = elbow
    wx, wy = wrist
    dx, dy = wx - ex, wy - ey
    n = math.hypot(dx, dy) or 1e-6
    ux, uy = dx / n, dy / n                      # palm direction
    px, py = wx + ux * 0.045 * subject.s, wy + uy * 0.045 * subject.s   # palm center
    open_ = target.open
    base_ang = math.atan2(uy, ux)
    out: list[tuple[float, float, float]] = [(wx, wy, 0.95)]

    def finger(offset_ang: float, spread: float, length: float, start: int):
        ang = base_ang + offset_ang * (0.4 + 0.6 * open_)
        for i in range(1, 5):
            seg = length / 4.0 * (0.35 + 0.65 * open_)
            px_ = px + math.cos(ang) * seg * i
            py_ = py + math.sin(ang) * seg * i
            j = 0.004 * tremor
            out.append((px_ + rng.uniform(-j, j), py_ + rng.uniform(-j, j), 0.9))

    finger(-0.95, 1.0, 0.11 * subject.s, 1)     # thumb
    finger(-0.28, 1.0, 0.115 * subject.s, 5)    # index
    finger(-0.0, 1.0, 0.12 * subject.s, 9)      # middle
    finger(0.28, 1.0, 0.11 * subject.s, 13)     # ring
    finger(0.55, 1.0, 0.095 * subject.s, 17)    # pinky
    return out


# --- camera --------------------------------------------------------------------

@dataclass
class Camera:
    """Per-sequence fixed camera transform: scene → pixels."""
    width: int
    height: int
    scale: float = 1.0          # global zoom (distance variation)
    rotate_deg: float = 0.0     # small in-plane rotation (angle variation)
    brightness: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    noise_sigma: float = 4.0
    vignette: float = 0.08

    def _px_per_m(self) -> float:
        return self.width / SCENE_W

    def transform(self, x: float, y: float) -> tuple[float, float]:
        p = self._px_per_m()
        cx, cy = self.width / 2.0, self.height / 2.0
        X = (x * p) * self.scale + (self.width - self.width * self.scale) / 2.0
        Y = (y * p) * self.scale + (self.height - self.height * self.scale) / 2.0
        if self.rotate_deg:
            th = math.radians(self.rotate_deg)
            xr, yr = X - cx, Y - cy
            X = cx + xr * math.cos(th) - yr * math.sin(th)
            Y = cy + xr * math.sin(th) + yr * math.cos(th)
        return X, Y

    def rect(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
        """Scene rect → pixel bbox (axis-aligned, clipped to frame)."""
        pts = [self.transform(x0, y0), self.transform(x1, y0),
               self.transform(x0, y1), self.transform(x1, y1)]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        X0 = max(0, int(math.floor(min(xs))))
        Y0 = max(0, int(math.floor(min(ys))))
        X1 = min(self.width, int(math.ceil(max(xs))))
        Y1 = min(self.height, int(math.ceil(max(ys))))
        return (X0, Y0, max(1, X1 - X0), max(1, Y1 - Y0))

    @staticmethod
    def sample(rng: random.Random, width: int, height: int, cfg: dict) -> "Camera":
        return Camera(
            width=width, height=height,
            scale=rng.uniform(*cfg.get("scale_range", [0.95, 1.05])),
            rotate_deg=rng.uniform(*cfg.get("rotate_deg", [-3.0, 3.0])),
            brightness=rng.uniform(*cfg.get("brightness_jitter", [0.85, 1.15])),
            contrast=rng.uniform(*cfg.get("contrast_jitter", [0.9, 1.1])),
            gamma=rng.uniform(*cfg.get("gamma_jitter", [0.9, 1.1])),
            noise_sigma=float(cfg.get("noise_sigma", 4.0)),
            vignette=float(cfg.get("vignette", 0.08)),
        )
