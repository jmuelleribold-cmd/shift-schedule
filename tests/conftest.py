"""The tests run on the skill as it is in this repository, or on the copy that SKILL_FOLDER names."""
import os
import sys
from pathlib import Path

import pytest

SKILL = Path(os.environ.get("SKILL_FOLDER") or Path(__file__).resolve().parents[1] / "skills" / "shift-schedule")
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "scripts" / "app")]


@pytest.fixture(scope="session")
def skill() -> Path:
    return SKILL


@pytest.fixture(scope="session")
def parts():
    """The skill's own modules that need no solver."""
    from shiftskill import handover, project, words
    return handover, project, words
