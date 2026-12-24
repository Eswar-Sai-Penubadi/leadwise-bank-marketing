"""Verify the installed environment against the macOS snapshot."""

from importlib.metadata import version
from pathlib import Path


def test_locked_macos_environment():
    import sys
    import pytest

    if sys.platform != "darwin" or sys.version_info[:2] != (3, 13):
        pytest.skip("The installed-package snapshot targets macOS, Python 3.13.")
    snapshot = Path(__file__).resolve().parents[1] / "requirements.lock"
    for line in snapshot.read_text().splitlines():
        name, expected = line.split("==")
        assert version(name) == expected, name
