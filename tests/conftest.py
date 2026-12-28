"""Pytest configuration adding automatic phase1 / phase2 / shared markers by test module.

Usage:
    pytest -m phase2                 # Run only Phase 2 gate-racing tests (fast)
    pytest -m "phase2 or shared"     # Run Phase 2 + shared core/car/telemetry/app tests
    pytest -m phase1                 # Run only Phase 1 lane-racing tests
    pytest                           # Run the full regression suite
"""

from __future__ import annotations

from pathlib import Path

import pytest

_PHASE1_FILES = {
    "test_autonomy.py",
    "test_characterize.py",
    "test_performance.py",
    "test_simulator.py",
}

_SHARED_FILES = {
    "test_app.py",
    "test_car.py",
    "test_core_contracts.py",
    "test_telemetry.py",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply phase1 / phase2 / shared markers automatically unless already explicitly marked."""
    for item in items:
        existing = {m.name for m in item.iter_markers()}
        if existing & {"phase1", "phase2", "shared"}:
            continue

        fname = Path(str(item.fspath)).name
        if fname.startswith(("test_gate", "test_phase2", "test_race")):
            item.add_marker(pytest.mark.phase2)
        elif fname in _PHASE1_FILES:
            item.add_marker(pytest.mark.phase1)
        elif fname in _SHARED_FILES:
            item.add_marker(pytest.mark.shared)
