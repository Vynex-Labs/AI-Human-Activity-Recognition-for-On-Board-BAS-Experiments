"""Keyframed motion templates for every HAR action class.

Each template is a list of Keyframes over t ∈ [0, 1]. The generator
interpolates channels (cosine easing), applies *events* at their t, and
carries SceneState between segments. Templates assert their state
preconditions so a bad plan fails loudly at generation time, not at
training time.

Channel values are scene meters; hand None = rest pose at the current root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .scene import (
    BOX_STOW_X, BOX_WORK_X, BOX_WORK_X_ALT, BOX_TOP, CHAMBER_MOUTH,
    PERSON_HOME_X, SCENE_W, VIAL_A_POS, VIAL_B_POS, SceneState,
)


class MotionError(RuntimeError):
    pass


@dataclass
class Keyframe:
    t: float
    root_x: float = PERSON_HOME_X
    lean: float = 0.0
    left: tuple[float, float, float] | None = None    # x, y, open  (None = rest)
    right: tuple[float, float, float] | None = None
    lid: float | None = None
    box_x: float | None = None
    events: list[str] = field(default_factory=list)


EVENTS: dict[str, Callable[[SceneState], None]] = {
    "vial_a_grasped": lambda st: st.__setattr__("vial_a", "in_hand"),
    "vial_a_inserted": lambda st: (st.__setattr__("vial_a", "chamber"), st.__setattr__("chamber_filled", True)),
    "vial_b_grasped": lambda st: st.__setattr__("vial_b", "in_hand"),
    "vial_b_placed": lambda st: st.__setattr__("vial_b", "in_box"),
    "lid_open": lambda st: st.__setattr__("lid", 90.0),
    "lid_closed": lambda st: st.__setattr__("lid", 0.0),
    "box_to_work": lambda st: st.__setattr__("box_x", BOX_WORK_X),
    "box_to_stow": lambda st: st.__setattr__("box_x", BOX_STOW_X),
    "box_reposition": lambda st: st.__setattr__("box_x", BOX_WORK_X_ALT),
}


def _box_grips(box_x: float):
    """(left-hand, right-hand) targets gripping box sides.
    left hand (image right) grips right edge; right hand (image left)
    grips left edge — consistent with the front-view convention."""
    gy = BOX_TOP + 0.20
    return (box_x + 0.25, gy, 0.25), (box_x - 0.25, gy, 0.25)


# ---------------------------------------------------------------------------
# Templates. Signature: (state, rng) -> list[Keyframe]
# ---------------------------------------------------------------------------

def standby(state: SceneState, rng) -> list[Keyframe]:
    hx = PERSON_HOME_X + rng.uniform(-0.15, 0.15)
    return [Keyframe(0.0, root_x=hx), Keyframe(0.5, root_x=PERSON_HOME_X + (hx - PERSON_HOME_X) * 0.2),
            Keyframe(1.0, root_x=hx)]


def irrelevant(state: SceneState, rng) -> list[Keyframe]:
    kind = rng.choice(["wave", "wipe", "pace"])
    if kind == "wave":
        x0 = PERSON_HOME_X - 0.25
        return [
            Keyframe(0.0),
            Keyframe(0.25, root_x=x0, left=(x0 + 0.25, 1.30, 0.9), right=(x0 - 0.25, 1.35, 0.9)),
            Keyframe(0.5, root_x=x0, left=(x0 + 0.35, 1.25, 0.9), right=(x0 - 0.30, 1.40, 0.9)),
            Keyframe(0.75, root_x=x0, left=(x0 + 0.25, 1.30, 0.9), right=(x0 - 0.25, 1.35, 0.9)),
            Keyframe(1.0),
        ]
    if kind == "wipe":
        x0 = 1.45
        return [
            Keyframe(0.0),
            Keyframe(0.25, root_x=x0, right=(x0 - 0.35, 1.95, 0.6)),
            Keyframe(0.4, root_x=x0, right=(x0 - 0.10, 1.95, 0.6)),
            Keyframe(0.55, root_x=x0, right=(x0 - 0.35, 1.97, 0.6)),
            Keyframe(0.7, root_x=x0, right=(x0 - 0.10, 1.95, 0.6)),
            Keyframe(0.85, root_x=x0, right=(x0 - 0.30, 1.95, 0.6)),
            Keyframe(1.0),
        ]
    # pace
    return [Keyframe(0.0), Keyframe(0.3, root_x=2.05), Keyframe(0.55, root_x=2.25),
            Keyframe(0.75, root_x=1.75), Keyframe(1.0)]


def pick_up_vial(state: SceneState, rng) -> list[Keyframe]:
    if state.vial_a != "rack":
        raise MotionError(f"pick_up_vial requires vial_a on rack, got {state.vial_a}")
    vx, vy = VIAL_A_POS
    return [
        Keyframe(0.0),
        Keyframe(0.30, root_x=1.15, lean=0.03, right=(vx + 0.15, vy + 0.10, 0.9)),
        Keyframe(0.45, root_x=1.05, lean=0.05, right=(vx + 0.02, vy - 0.03, 0.4)),
        Keyframe(0.55, root_x=1.05, lean=0.05, right=(vx - 0.03, vy - 0.04, 0.15), events=["vial_a_grasped"]),
        Keyframe(0.75, root_x=1.15, lean=0.02, right=(vx + 0.15, vy - 0.32, 0.15)),
        Keyframe(1.0, root_x=1.25, lean=0.0, right=(1.0, vy - 0.40, 0.2)),
    ]


def move_vial_to_chamber(state: SceneState, rng) -> list[Keyframe]:
    if state.vial_a != "in_hand":
        raise MotionError(f"move_vial_to_chamber requires holding vial A, got {state.vial_a}")
    mx, my = CHAMBER_MOUTH
    return [
        Keyframe(0.0, root_x=1.25, right=(1.0, VIAL_A_POS[1] - 0.40, 0.2)),
        Keyframe(0.50, root_x=1.70, right=(1.6, my + 0.02, 0.25)),
        Keyframe(1.0, root_x=1.92, right=(mx, my - 0.08, 0.3)),
    ]


def insert_vial(state: SceneState, rng) -> list[Keyframe]:
    if state.vial_a != "in_hand":
        raise MotionError(f"insert_vial requires holding vial A, got {state.vial_a}")
    mx, my = CHAMBER_MOUTH
    return [
        Keyframe(0.0, root_x=1.92, right=(mx, my - 0.08, 0.3)),
        Keyframe(0.40, root_x=1.92, right=(mx, my + 0.16, 0.45)),
        Keyframe(0.60, root_x=1.92, right=(mx, my + 0.20, 0.65), events=["vial_a_inserted"]),
        Keyframe(1.0, root_x=1.85, right=(1.75, my + 0.02, 0.5)),
    ]


def _move_box_to(state: SceneState, rng, target_x: float, event: str) -> list[Keyframe]:
    x0 = state.box_x
    l0, r0 = _box_grips(x0)
    l1, r1 = _box_grips(target_x)
    mid = (x0 + target_x) / 2.0
    lm, rm = _box_grips(mid)
    root0 = 2.30 if x0 > BOX_WORK_X else 2.55
    root1 = 2.60 if target_x > BOX_WORK_X else 2.85
    return [
        Keyframe(0.0, root_x=root0),
        Keyframe(0.25, root_x=(root0 + root1) / 2, right=r0),
        Keyframe(0.40, root_x=(root0 + root1) / 2, left=l0, right=r0),
        Keyframe(0.55, root_x=(root0 + root1) / 2, left=lm, right=rm, box_x=mid, events=[event]),
        Keyframe(1.0, root_x=root1, left=l1, right=r1, box_x=target_x),
    ]


def move_yellow_box(state: SceneState, rng) -> list[Keyframe]:
    """Move the box from stowage to the work area. A second call with the
    box already at work becomes a small re-position (repeated-step variant)."""
    if state.box_x == BOX_WORK_X:
        return _move_box_to(state, rng, BOX_WORK_X_ALT, "box_reposition")
    return _move_box_to(state, rng, BOX_WORK_X, "box_to_work")


def open_yellow_box(state: SceneState, rng) -> list[Keyframe]:
    if abs(state.box_x - BOX_WORK_X) > 0.35:
        raise MotionError(f"open_yellow_box requires box at work area, got x={state.box_x:.2f}")
    if state.lid > 45:
        raise MotionError("open_yellow_box requires closed lid")
    lx, ly = state.box_x + 0.12, BOX_TOP - 0.02
    return [
        Keyframe(0.0, root_x=2.60),
        Keyframe(0.35, root_x=2.60, right=(lx, ly, 0.8)),
        Keyframe(0.55, root_x=2.60, right=(lx, ly - 0.10, 0.9), lid=45.0),
        Keyframe(0.85, root_x=2.60, right=(lx + 0.02, ly - 0.28, 0.9), lid=90.0, events=["lid_open"]),
        Keyframe(1.0, root_x=2.60, right=(lx + 0.15, ly - 0.18, 0.6)),
    ]


def place_vial_in_box(state: SceneState, rng) -> list[Keyframe]:
    if state.vial_b != "rack":
        raise MotionError(f"place_vial_in_box requires vial B on rack, got {state.vial_b}")
    if state.lid < 45:
        raise MotionError("place_vial_in_box requires open lid")
    bx = state.box_x
    vx, vy = VIAL_B_POS
    cx = bx
    cy = BOX_TOP + 0.10
    return [
        Keyframe(0.0, root_x=2.60),
        Keyframe(0.20, root_x=1.60, right=(1.45, 1.80, 0.3)),
        Keyframe(0.35, root_x=1.25, lean=0.04, right=(vx + 0.15, vy + 0.10, 0.9)),
        Keyframe(0.45, root_x=1.25, lean=0.05, right=(vx - 0.02, vy - 0.03, 0.4)),
        Keyframe(0.52, root_x=1.25, lean=0.05, right=(vx - 0.05, vy - 0.04, 0.15), events=["vial_b_grasped"]),
        Keyframe(0.60, root_x=1.60, lean=0.0, right=(1.55, vy - 0.35, 0.15)),
        Keyframe(0.78, root_x=2.45, right=(cx, cy - 0.05, 0.5)),
        Keyframe(0.88, root_x=2.45, right=(cx, cy + 0.08, 0.8), events=["vial_b_placed"]),
        Keyframe(1.0, root_x=2.55, right=(cx - 0.15, cy - 0.12, 0.5)),
    ]


def close_yellow_box(state: SceneState, rng) -> list[Keyframe]:
    if state.lid < 45:
        raise MotionError("close_yellow_box requires open lid")
    bx = state.box_x
    lx, ly = bx + 0.12, BOX_TOP - 0.02
    return [
        Keyframe(0.0, root_x=2.55),
        Keyframe(0.30, root_x=2.60, right=(lx + 0.10, ly - 0.20, 0.7)),
        Keyframe(0.50, root_x=2.60, right=(lx, ly - 0.28, 0.8), lid=55.0),
        Keyframe(0.85, root_x=2.60, right=(lx, ly - 0.04, 0.7), lid=0.0, events=["lid_closed"]),
        Keyframe(1.0, root_x=2.60, right=(lx + 0.18, ly + 0.10, 0.4)),
    ]


def return_yellow_box(state: SceneState, rng) -> list[Keyframe]:
    if abs(state.box_x - BOX_WORK_X) > 0.35 and abs(state.box_x - BOX_WORK_X_ALT) > 0.35:
        raise MotionError(f"return_yellow_box requires box at work area, got x={state.box_x:.2f}")
    return _move_box_to(state, rng, BOX_STOW_X, "box_to_stow")


TEMPLATES: dict[str, Callable] = {
    "standby": standby,
    "irrelevant": irrelevant,
    "pick_up_vial": pick_up_vial,
    "move_vial_to_chamber": move_vial_to_chamber,
    "insert_vial": insert_vial,
    "move_yellow_box": move_yellow_box,
    "open_yellow_box": open_yellow_box,
    "place_vial_in_box": place_vial_in_box,
    "close_yellow_box": close_yellow_box,
    "return_yellow_box": return_yellow_box,
}


def template_for(action: str) -> Callable:
    if action not in TEMPLATES:
        raise MotionError(f"no motion template for '{action}'")
    return TEMPLATES[action]
