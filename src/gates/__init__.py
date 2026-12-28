"""Phase 2 ArUco racing gate specification and 1:1 printable generator package (M7)."""

from __future__ import annotations

from typing import Any

from src.gates.spec import (
    DEFAULT_GATE_SPEC_PATH,
    MARKER_SLOTS,
    ArucoStandard,
    GateArenaSpec,
    GateDefinition,
    GateGeometry,
    GateMarkerPlacement,
    GateRole,
    GateSide,
    MarkerPosition,
    load_gate_spec,
    save_gate_spec,
)

_PRINTABLE_EXPORTS = {
    "A4_LANDSCAPE_MM",
    "A4_PORTRAIT_MM",
    "generate_print_pack",
    "mm_to_px",
    "render_aruco_marker_patch",
    "render_gate_cutout_sheet",
    "render_gate_markers_sheet",
    "render_special_extras_sheet",
}


def __getattr__(name: str) -> Any:
    """Lazy-load printable helpers so `python -m src.gates.printable` runs without runpy warnings."""
    if name in _PRINTABLE_EXPORTS:
        from src.gates import printable

        return getattr(printable, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "A4_LANDSCAPE_MM",
    "A4_PORTRAIT_MM",
    "ArucoStandard",
    "DEFAULT_GATE_SPEC_PATH",
    "GateArenaSpec",
    "GateDefinition",
    "GateGeometry",
    "GateMarkerPlacement",
    "GateRole",
    "GateSide",
    "MARKER_SLOTS",
    "MarkerPosition",
    "generate_print_pack",
    "load_gate_spec",
    "mm_to_px",
    "render_aruco_marker_patch",
    "render_gate_cutout_sheet",
    "render_gate_markers_sheet",
    "render_special_extras_sheet",
    "save_gate_spec",
]
