"""Tests of scripts/preprocessing/, on synthetic data. The modules import each other by name, as when a script runs
from that folder. Tests that need a package of the preprocessing extra (pyproject.toml) are skipped when it is not
installed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "preprocessing"))
