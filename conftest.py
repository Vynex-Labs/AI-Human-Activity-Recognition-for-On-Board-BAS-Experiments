"""Pytest root config: make src/ importable as sih26174.*"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
