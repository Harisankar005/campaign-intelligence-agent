"""Shared pytest configuration and synthetic dataset discovery for offline CI."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HACKATHON_DATASET_DIR = REPO_ROOT / "dataset"
HAS_HACKATHON_DATASET = (HACKATHON_DATASET_DIR / "marketing_requests.csv").is_file()
SYNTHETIC_DATASET_DIR = REPO_ROOT / "examples" / "synthetic_dataset"


def get_available_dataset_dir() -> Path:
    """Return the original dataset directory if present locally, else the synthetic dataset."""
    return HACKATHON_DATASET_DIR if HAS_HACKATHON_DATASET else SYNTHETIC_DATASET_DIR


skip_without_hackathon_dataset = pytest.mark.skipif(
    not HAS_HACKATHON_DATASET,
    reason="Requires original private HackerRank dataset/ (not redistributed in public repo)",
)
