"""Synthetic generator logic tests (Phase 1) — no rendering, plan/state level."""
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.dataset.synth.motions import MotionError, TEMPLATES  # noqa: E402
from sih26174.dataset.synth.scene import (  # noqa: E402
    BOX_STOW_X, SCENE_H, SCENE_W, SceneState, Subject, solve_body,
)
from sih26174.experiment import load_experiment  # noqa: E402
from sih26174.dataset.synth.generate import PlanBuilder, insert_continuity  # noqa: E402

EXP = load_experiment(REPO / "config/experiment.yaml")

BASE = {
    "standby": 4.0, "pick_up_vial": 3.5, "move_vial_to_chamber": 4.0,
    "insert_vial": 3.0, "move_yellow_box": 5.0, "open_yellow_box": 2.5,
    "place_vial_in_box": 6.0, "close_yellow_box": 2.5, "return_yellow_box": 5.0,
    "irrelevant": 4.0,
}
SUBJECT = Subject(1, 0, 0.97, (40, 60, 90), (90, 120, 190))


def _builder(seed=7):
    return PlanBuilder(EXP, random.Random(seed), dict(BASE), 1.0)


def test_all_templates_present():
    for cls in EXP.har_classes:
        assert cls in TEMPLATES


def test_canonical_plan_final_state():
    b = _builder()
    segs = b.correct()
    st = b._state
    assert st.vial_a == "chamber"
    assert st.vial_b == "in_box"
    assert st.chamber_filled
    assert abs(st.box_x - BOX_STOW_X) < 1e-6
    assert st.lid == 0.0
    for s in segs:
        assert s.keyframes and s.duration_s > 0


@pytest.mark.parametrize("scenario", [
    "skipped_step", "out_of_order", "repeated_step", "incomplete_step",
    "irrelevant_movement"])
def test_scenario_plans_build(scenario):
    # several seeds to exercise both RNG branches (e.g. skipped_step variants)
    for seed in (1, 2, 3, 4):
        b = PlanBuilder(EXP, random.Random(seed), dict(BASE), 1.0)
        segs = getattr(b, scenario)()
        assert len(segs) >= 3
        assert all(s.keyframes for s in segs)


def test_repeated_plan_moves_box_twice():
    b = _builder()
    segs = b.repeated_step()
    moves = [s for s in segs if s.cls == "move_yellow_box"]
    assert len(moves) == 2
    assert moves[1].anomaly and moves[1].anomaly.type == "repeated"
    assert abs(b._state.box_x - BOX_STOW_X) < 1e-6  # ends stowed


def test_incomplete_plan_marks_abandonment():
    b = _builder()
    segs = b.incomplete_step()
    inc = [s for s in segs if not s.complete]
    assert len(inc) == 1
    assert inc[0].anomaly and inc[0].anomaly.type == "incomplete"
    assert inc[0].step == EXP.last_step.step


def test_precondition_violations_raise():
    st = SceneState()
    with pytest.raises(MotionError):
        TEMPLATES["move_vial_to_chamber"](st, random.Random(1))  # not holding vial
    st2 = SceneState()
    with pytest.raises(MotionError):
        TEMPLATES["open_yellow_box"](st2, random.Random(1))      # box at stowage
    from sih26174.dataset.synth.scene import BOX_WORK_X
    st3 = SceneState()
    st3.box_x = BOX_WORK_X
    with pytest.raises(MotionError):
        TEMPLATES["place_vial_in_box"](st3, random.Random(1))    # lid closed


def test_solve_body_ranges():
    body = solve_body(SUBJECT, 1.5, 0.02, None, None, 1.5, random.Random(0))
    assert len(body.pose) == 17
    assert len(body.left_hand) == 21
    assert len(body.right_hand) == 21
    for x, y, v in body.pose:
        assert -0.5 * SCENE_W <= x <= 1.5 * SCENE_W
        assert -0.5 * SCENE_H <= y <= 1.5 * SCENE_H
        assert 0.0 <= v <= 1.0


def test_continuity_inserts_transition():
    b = _builder()
    segs = [b._seg("standby", None), b._seg("move_yellow_box", 4)]
    out = insert_continuity(segs, SUBJECT, random.Random(0), 1.0)
    # standby ends at home, move_box starts at root 2.3 → transition needed
    assert len(out) == 3
    assert out[1].cls == "standby"
    assert out[1].step is None


def test_continuity_not_needed_for_matched_poses():
    b = _builder()
    segs = [b._seg("pick_up_vial", 1), b._seg("move_vial_to_chamber", 2)]
    out = insert_continuity(segs, SUBJECT, random.Random(0), 1.0)
    # pick_up ends exactly where move_vial starts → no transition
    assert len(out) == 2
