"""Config loading tests (Phase 1)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.config import ConfigError, load_config  # noqa: E402


def test_load_default_config():
    cfg = load_config(REPO)
    assert cfg.paths.dataset_dir.name == "dataset"
    assert cfg.get("hardware", "device") in ("auto", "cuda", "cpu")
    assert cfg.get("precision", "inference_primary") == "fp16"


def test_env_override(monkeypatch):
    monkeypatch.setenv("SIH26174_PATHS_DATA_ROOT", "/tmp/custom_data")
    cfg = load_config(REPO)
    assert cfg.paths.data_root == Path("/tmp/custom_data")


def test_env_override_int(monkeypatch):
    monkeypatch.setenv("SIH26174_APP_GUI_PORT", "9999")
    cfg = load_config(REPO)
    assert cfg.get("app", "gui", "port") == 9999


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_missing_section_raises(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text("paths: {data_root: x}\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path)
