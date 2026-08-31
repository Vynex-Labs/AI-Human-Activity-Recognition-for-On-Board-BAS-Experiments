"""End-to-end micro-dataset tests (Phase 1).

Generates a tiny real dataset in tmp, validates it, and checks
determinism. Keep this fast (< ~60 s) — it runs in CI.
"""
import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.dataset.validate import validate_dataset  # noqa: E402
from sih26174.dataset.synth.generate import generate_all  # noqa: E402
from sih26174.dataset.schema import sha256_file  # noqa: E402
from sih26174.experiment import load_experiment  # noqa: E402

EXP = load_experiment(REPO / "config/experiment.yaml")


def _micro_cfg():
    cfg = yaml.safe_load((REPO / "config/dataset.yaml").read_text())
    cfg["resolution"] = [160, 120]
    cfg["subjects"] = {**cfg["subjects"], "count": 3}
    cfg["per_combo"] = 1
    cfg["scenarios_all"] = ["correct", "skipped_step", "out_of_order"]
    cfg["speeds_all"] = [1.0]
    cfg["standby_clips"] = 1
    cfg["irrelevant_clips"] = 1
    cfg["splits"] = {"train": 1, "val": 1, "test": 1}
    # short durations → few frames
    bd = {
        "standby": 0.8, "pick_up_vial": 1.0, "move_vial_to_chamber": 1.0,
        "insert_vial": 0.8, "move_yellow_box": 1.2, "open_yellow_box": 0.8,
        "place_vial_in_box": 1.6, "close_yellow_box": 0.8, "return_yellow_box": 1.2,
        "irrelevant": 1.0,
    }
    cfg["motion"] = {**cfg.get("motion", {}), "base_durations_s": bd}
    cfg["output"] = {**cfg.get("output", {}), "max_seq_frames": 400}
    return cfg


@pytest.fixture(scope="module")
def micro_dataset(tmp_path_factory):
    """Generate two identical micro datasets (determinism) + one corrupted."""
    root_a = tmp_path_factory.mktemp("ds_a") / "v1"
    root_b = tmp_path_factory.mktemp("ds_b") / "v1"
    cfg = _micro_cfg()
    sha = "test-config-sha"
    s1 = generate_all(copy.deepcopy(cfg), EXP, root_a, seed=424242,
                      git_commit="test", config_sha=sha)
    s2 = generate_all(copy.deepcopy(cfg), EXP, root_b, seed=424242,
                      git_commit="test", config_sha=sha)
    return root_a, root_b, s1


def test_generation_summary(micro_dataset):
    root_a, _, s = micro_dataset
    assert s["sequences"] >= 9  # 3 subjects × 3 scenarios + 2 clips
    assert (root_a / "manifest.json").exists()
    assert (root_a / "classes.json").exists()


def test_validation_passes(micro_dataset):
    root_a, _, _ = micro_dataset
    rep = validate_dataset(root_a, EXP, min_class_count=1)
    assert rep.ok, f"validation errors: {rep.errors[:10]}"
    assert rep.n_sequences >= 9
    # every HAR class has samples except possibly none (micro covers all steps)
    for cls in EXP.canonical_plan():
        assert cls in rep.per_class, f"missing class {cls}"


def test_determinism(micro_dataset):
    root_a, root_b, _ = micro_dataset
    ma = json.loads((root_a / "manifest.json").read_text())
    mb = json.loads((root_b / "manifest.json").read_text())
    assert ma["counts"] == mb["counts"]
    # per-sequence video hashes identical
    for sa, sb in zip(ma["sequences"], mb["sequences"]):
        assert sa["id"] == sb["id"]
        va = sha256_file(root_a / sa["dir"] / "video.mp4")
        vb = sha256_file(root_b / sb["dir"] / "video.mp4")
        assert va == vb, f"video mismatch for {sa['id']}"
        # annotations identical
        aa = (root_a / sa["dir"] / "annotations.jsonl").read_text()
        ab = (root_b / sb["dir"] / "annotations.jsonl").read_text()
        assert aa == ab


def test_validator_detects_corrupt_annotation(micro_dataset, tmp_path):
    root_a, _, _ = micro_dataset
    bad_root = tmp_path / "bad"
    import shutil
    shutil.copytree(root_a, bad_root)
    # break one annotation: bbox outside frame
    seq_dir = bad_root / "sequences" / "S01_train_correct_0001"
    if not seq_dir.exists():
        seq_dir = next(bad_root.glob("sequences/*correct*"))
    ann = seq_dir / "annotations.jsonl"
    lines = ann.read_text().splitlines()
    rec = json.loads(lines[50])
    if rec["person"] is not None:
        rec["person"]["bbox"] = [9999, 0, 50, 50]
        lines[50] = json.dumps(rec)
        ann.write_text("\n".join(lines) + "\n")
        rep = validate_dataset(bad_root, EXP, min_class_count=1)
        assert not rep.ok
        assert any("outside frame" in e for e in rep.errors)


def test_validator_detects_leakage(micro_dataset, tmp_path):
    root_a, _, _ = micro_dataset
    bad_root = tmp_path / "leak"
    import shutil
    shutil.copytree(root_a, bad_root)
    m = json.loads((bad_root / "manifest.json").read_text())
    # put a train subject into test as well
    m["splits"]["test"].append(m["splits"]["train"][0])
    (bad_root / "manifest.json").write_text(json.dumps(m))
    rep = validate_dataset(bad_root, EXP, min_class_count=1)
    assert not rep.ok
    assert any("LEAKAGE" in e for e in rep.errors)
