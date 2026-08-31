"""Experiment model tests (Phase 1)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.experiment import ExperimentError, load_experiment  # noqa: E402

EXP_YAML = REPO / "config/experiment.yaml"


@pytest.fixture(scope="module")
def exp():
    return load_experiment(EXP_YAML)


def test_loads_and_validates(exp):
    assert exp.exp_id == "SIH26174-BAS01"
    assert len(exp.steps) == 8
    assert [s.step for s in exp.steps] == list(range(1, 9))
    # master prompt's fixed example: step 4 = move yellow box
    assert exp.step_by_number(4).action == "move_yellow_box"


def test_vocabulary(exp):
    assert "standby" in exp.har_classes
    assert "irrelevant" in exp.har_classes
    assert exp.unknown_label not in exp.har_classes
    assert len(exp.detection_classes) == 5


def test_transitions(exp):
    assert exp.first_step.action == "pick_up_vial"
    assert exp.last_step.action == "return_yellow_box"
    assert exp.next_step(3).action == "move_yellow_box"
    assert exp.next_step(8) is None
    assert exp.prev_step(2).action == "pick_up_vial"
    assert exp.step_number_of("open_yellow_box") == 5
    assert exp.canonical_plan() == [
        "pick_up_vial", "move_vial_to_chamber", "insert_vial", "move_yellow_box",
        "open_yellow_box", "place_vial_in_box", "close_yellow_box", "return_yellow_box",
    ]


def test_missing_file_raises():
    with pytest.raises(ExperimentError):
        load_experiment(REPO / "config/does_not_exist.yaml")


def test_broken_definition_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(EXP_YAML.read_text().replace('action: "pick_up_vial"', 'action: "nope"'))
    with pytest.raises(ExperimentError):
        load_experiment(bad)


def test_voice_strings_present(exp):
    for s in exp.steps:
        assert s.voice_complete
        assert s.max_duration_s > s.min_duration_s
