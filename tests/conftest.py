"""Shared fixtures.

``tests/test_febio.py`` has asked for a ``work`` directory since the first
commit and there has never been a fixture to supply it, so its three tests
have been erroring out at setup rather than running.  They are the ones that
check the plugin against FEBio's built-in Mooney-Rivlin, the AIM against the
0D solution, and -- the one that matters most here -- that a prestressed
mixture really is in equilibrium.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture
def work(tmp_path: Path) -> Path:
    """A scratch directory for FEBio input and output.

    ``PRESTRESS_TEST_WORK`` keeps the files somewhere inspectable when a
    failure needs looking at; otherwise pytest's own tmp_path is used and
    cleaned up with the usual rotation.
    """
    root = os.environ.get("PRESTRESS_TEST_WORK")
    d = Path(root) / tmp_path.name if root else tmp_path
    d.mkdir(parents=True, exist_ok=True)
    return d
