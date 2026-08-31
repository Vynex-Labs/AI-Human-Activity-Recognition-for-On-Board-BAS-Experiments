#!/usr/bin/env python3
"""Validate the SIH26174 dataset (Phase 1).

  python scripts/validate_dataset.py --dataset data/dataset/v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sih26174.dataset.validate import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
