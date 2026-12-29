"""Physical gate geometry, ArUco marker ID standard, and YAML loader for Phase 2 (M7.1).

Gate local 3D coordinate convention (meters):
    - Origin (0, 0, 0): floor center of the gate opening.
    - +X: right pillar when facing the gate in the forward racing direction (+Y).
    - +Y: forward racing travel direction passing through the gate.
    - +Z: vertically upward from the arena floor.

Marker facing normals:
    - Front markers face -Y (visible to a car approaching from the front along +Y).
    - Back markers face +Y (visible to a car looking back after overshooting or approaching from behind).

Deterministic ArUco ID scheme (DICT_4X4_100, 5 unique IDs per gate = 50 gate IDs):
    For gate_number g in 1..N (base = (g - 1) * 5):
        base + 0 : front  left_pillar  (x = -pillar_cx)
        base + 1 : front  top_lintel   (x = 0)
        base + 2 : front  right_pillar (x = +pillar_cx)
        base + 3 : back   left_pillar  (x = -pillar_cx)
        base + 4 : back   right_pillar (x = +pillar_cx)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import yaml

GateSide = Literal["front", "back"]
MarkerPosition = Literal["left_pillar", "top_lintel", "right_pillar"]
GateRole = Literal["start", "checkpoint", "finish"]

MARKER_SLOTS: tuple[tuple[GateSide, MarkerPosition], ...] = (
    ("front", "left_pillar"),
    ("front", "top_lintel"),
    ("front", "right_pillar"),
    ("back", "left_pillar"),
    ("back", "right_pillar"),
)

DEFAULT_GATE_SPEC_PATH = Path("configs/gate_spec.yaml")


@dataclass(frozen=True)
class GateGeometry:
    """Physical 1:1 dimensions of a single cardboard/foamboard slot-fit racing gate."""

    inner_width_mm: float = 170.0
    inner_height_mm: float = 100.0
    pillar_width_mm: float = 34.0
    lintel_height_mm: float = 38.0
    chamfer_mm: float = 24.0
    material_thickness_mm: float = 3.0
    foot_width_mm: float = 70.0
    foot_height_mm: float = 32.0
    foot_slot_depth_mm: float = 16.0

    def __post_init__(self) -> None:
        if self.inner_width_mm <= 0 or self.inner_height_mm <= 0:
            raise ValueError("Gate inner opening dimensions must be positive.")
        if self.pillar_width_mm <= 0 or self.lintel_height_mm <= 0:
            raise ValueError("Gate pillar width and lintel height must be positive.")
        if self.chamfer_mm < 0 or self.chamfer_mm >= min(self.pillar_width_mm + self.inner_width_mm * 0.25, self.lintel_height_mm + self.inner_height_mm * 0.25):
            raise ValueError(f"Invalid chamfer_mm={self.chamfer_mm}.")
        if self.material_thickness_mm <= 0:
            raise ValueError("material_thickness_mm must be positive.")
        if self.foot_slot_depth_mm <= 0 or self.foot_slot_depth_mm >= self.foot_height_mm:
            raise ValueError("foot_slot_depth_mm must lie strictly within (0, foot_height_mm).")

    @property
    def outer_width_mm(self) -> float:
        return self.inner_width_mm + 2.0 * self.pillar_width_mm

    @property
    def outer_height_mm(self) -> float:
        return self.inner_height_mm + self.lintel_height_mm

    @property
    def pillar_center_x_mm(self) -> float:
        return 0.5 * self.inner_width_mm + 0.5 * self.pillar_width_mm

    @property
    def lintel_center_z_mm(self) -> float:
        return self.inner_height_mm + 0.5 * self.lintel_height_mm

    @property
    def inner_width_m(self) -> float:
        return self.inner_width_mm / 1000.0

    @property
    def inner_height_m(self) -> float:
        return self.inner_height_mm / 1000.0

    @property
    def outer_width_m(self) -> float:
        return self.outer_width_mm / 1000.0

    @property
    def outer_height_m(self) -> float:
        return self.outer_height_mm / 1000.0


@dataclass(frozen=True)
class ArucoStandard:
    """ArUco dictionary, marker sizing, and reserved utility IDs."""

    dictionary_name: str = "DICT_4X4_100"
    border_bits: int = 1
    quiet_zone_mm: float = 4.0
    pillar_marker_size_mm: float = 26.0
    pillar_marker_center_z_mm: float = 52.0
    lintel_marker_size_mm: float = 30.0
    traffic_light_anchor_id: int = 60
    rival_car_1_id: int = 70
    rival_car_2_id: int = 71

    def __post_init__(self) -> None:
        if not hasattr(cv2.aruco, self.dictionary_name):
            raise ValueError(f"Unsupported OpenCV ArUco dictionary: {self.dictionary_name!r}")
        if self.pillar_marker_size_mm <= 0 or self.lintel_marker_size_mm <= 0:
            raise ValueError("Marker sizes must be positive.")
        if self.quiet_zone_mm < 0:
            raise ValueError("quiet_zone_mm must be non-negative.")

    @property
    def dictionary_id(self) -> int:
        return int(getattr(cv2.aruco, self.dictionary_name))

    def get_dictionary(self) -> cv2.aruco.Dictionary:
        return cv2.aruco.getPredefinedDictionary(self.dictionary_id)


@dataclass(frozen=True)
class GateMarkerPlacement:
    """Single ArUco marker placement on a gate with exact 3D local coordinates for M8/M9."""

    marker_id: int
    gate_number: int
    side: GateSide
    position: MarkerPosition
    size_mm: float
    quiet_zone_mm: float
    center_x_mm: float
    center_y_mm: float
    center_z_mm: float
    normal_xyz: tuple[float, float, float]

    @property
    def size_m(self) -> float:
        return self.size_mm / 1000.0

    @property
    def sticker_outer_size_mm(self) -> float:
        return self.size_mm + 2.0 * self.quiet_zone_mm

    @property
    def center_3d_m(self) -> tuple[float, float, float]:
        return (self.center_x_mm / 1000.0, self.center_y_mm / 1000.0, self.center_z_mm / 1000.0)

    def corners_3d_local_m(self) -> tuple[tuple[float, float, float], ...]:
        """Return the 4 ArUco outer black-square corners in OpenCV clockwise order (TL, TR, BR, BL)
        when looking directly at the marker face, expressed in gate-local meters.

        Directly usable as objectPoints for cv2.solvePnP and 3D quad vertices in the M8 renderer.
        """
        half = 0.5 * self.size_m
        cx, cy, cz = self.center_3d_m
        # Viewer looking at FRONT (-Y normal) sees +X to their right and +Z up.
        # Viewer looking at BACK (+Y normal) sees -X to their right and +Z up.
        right_sign = 1.0 if self.side == "front" else -1.0
        dx = right_sign * half
        return (
            (cx - dx, cy, cz + half),  # Top-Left
            (cx + dx, cy, cz + half),  # Top-Right
            (cx + dx, cy, cz - half),  # Bottom-Right
            (cx - dx, cy, cz - half),  # Bottom-Left
        )


@dataclass(frozen=True)
class GateDefinition:
    """Complete definition of one numbered racing gate (1..10)."""

    gate_number: int
    role: GateRole
    markers: tuple[GateMarkerPlacement, ...]

    def markers_for_side(self, side: GateSide) -> tuple[GateMarkerPlacement, ...]:
        return tuple(m for m in self.markers if m.side == side)

    def marker_at(self, side: GateSide, position: MarkerPosition) -> GateMarkerPlacement:
        for m in self.markers:
            if m.side == side and m.position == position:
                return m
        raise KeyError(f"Gate {self.gate_number} has no marker at ({side}, {position}).")


@dataclass(frozen=True)
class GateArenaSpec:
    """Complete Phase 2 arena, geometry, marker, and special-gate specification."""

    arena_width_m: float = 2.0
    arena_height_m: float = 2.0
    gate_count: int = 10
    min_gate_spacing_m: float = 0.40
    max_gate_spacing_m: float = 0.85
    geometry: GateGeometry = GateGeometry()
    aruco: ArucoStandard = ArucoStandard()
    start_gate_number: int = 1
    finish_gate_number: int = 10
    finish_flag_width_mm: float = 52.0
    finish_flag_height_mm: float = 34.0
    finish_flag_cols: int = 6
    finish_flag_rows: int = 4

    def __post_init__(self) -> None:
        if self.arena_width_m <= 0 or self.arena_height_m <= 0:
            raise ValueError("Arena dimensions must be positive.")
        if self.gate_count < 2:
            raise ValueError("gate_count must be at least 2 (start + finish).")
        if not (1 <= self.start_gate_number <= self.gate_count):
            raise ValueError("start_gate_number out of range.")
        if not (1 <= self.finish_gate_number <= self.gate_count):
            raise ValueError("finish_gate_number out of range.")

        # Validate markers fit physically on pillar and lintel including quiet zone
        pillar_sticker = self.aruco.pillar_marker_size_mm + 2.0 * self.aruco.quiet_zone_mm
        if pillar_sticker > self.geometry.pillar_width_mm + 1e-6:
            raise ValueError(
                f"Pillar sticker ({pillar_sticker:.1f} mm) exceeds pillar width ({self.geometry.pillar_width_mm:.1f} mm)."
            )
        lintel_sticker = self.aruco.lintel_marker_size_mm + 2.0 * self.aruco.quiet_zone_mm
        if lintel_sticker > self.geometry.lintel_height_mm + 1e-6:
            raise ValueError(
                f"Lintel sticker ({lintel_sticker:.1f} mm) exceeds lintel height ({self.geometry.lintel_height_mm:.1f} mm)."
            )
        # Validate pillar marker clears the interlocking stabilizer foot
        pillar_bottom = self.aruco.pillar_marker_center_z_mm - 0.5 * pillar_sticker
        if pillar_bottom < self.geometry.foot_height_mm:
            raise ValueError(
                f"Pillar marker bottom ({pillar_bottom:.1f} mm) overlaps base foot ({self.geometry.foot_height_mm:.1f} mm)."
            )

        # Validate ArUco dictionary capacity and no collision with reserved IDs
        max_gate_id = self.gate_count * len(MARKER_SLOTS) - 1
        dict_count = len(self.aruco.get_dictionary().bytesList)
        reserved = self.reserved_ids()
        all_ids = list(range(max_gate_id + 1)) + list(reserved.values())
        if max(all_ids) >= dict_count:
            raise ValueError(
                f"Marker ID {max(all_ids)} exceeds dictionary {self.aruco.dictionary_name} capacity ({dict_count})."
            )
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Reserved ArUco IDs collide with gate marker IDs or each other.")

    def reserved_ids(self) -> dict[str, int]:
        return {
            "traffic_light_anchor": self.aruco.traffic_light_anchor_id,
            "rival_car_1": self.aruco.rival_car_1_id,
            "rival_car_2": self.aruco.rival_car_2_id,
        }

    def build_gates(self) -> tuple[GateDefinition, ...]:
        """Generate all sequential GateDefinition objects with exact 3D marker placements."""
        g = self.geometry
        a = self.aruco
        half_t = 0.5 * g.material_thickness_mm
        gates: list[GateDefinition] = []

        for gate_num in range(1, self.gate_count + 1):
            if gate_num == self.start_gate_number:
                role: GateRole = "start"
            elif gate_num == self.finish_gate_number:
                role = "finish"
            else:
                role = "checkpoint"

            base_id = (gate_num - 1) * len(MARKER_SLOTS)
            placements: list[GateMarkerPlacement] = []
            for slot_idx, (side, pos) in enumerate(MARKER_SLOTS):
                marker_id = base_id + slot_idx
                cy = -half_t if side == "front" else half_t
                normal = (0.0, -1.0, 0.0) if side == "front" else (0.0, 1.0, 0.0)

                if pos == "left_pillar":
                    cx, cz, sz = -g.pillar_center_x_mm, a.pillar_marker_center_z_mm, a.pillar_marker_size_mm
                elif pos == "right_pillar":
                    cx, cz, sz = g.pillar_center_x_mm, a.pillar_marker_center_z_mm, a.pillar_marker_size_mm
                else:  # top_lintel
                    cx, cz, sz = 0.0, g.lintel_center_z_mm, a.lintel_marker_size_mm

                placements.append(
                    GateMarkerPlacement(
                        marker_id=marker_id,
                        gate_number=gate_num,
                        side=side,
                        position=pos,
                        size_mm=sz,
                        quiet_zone_mm=a.quiet_zone_mm,
                        center_x_mm=cx,
                        center_y_mm=cy,
                        center_z_mm=cz,
                        normal_xyz=normal,
                    )
                )

            gates.append(GateDefinition(gate_number=gate_num, role=role, markers=tuple(placements)))

        return tuple(gates)

    def marker_lookup_table(self) -> dict[int, GateMarkerPlacement]:
        """Return a fast dict mapping ArUco marker_id -> GateMarkerPlacement for perception."""
        table: dict[int, GateMarkerPlacement] = {}
        for gate in self.build_gates():
            for placement in gate.markers:
                table[placement.marker_id] = placement
        return table

    def lookup_marker_id(self, marker_id: int) -> GateMarkerPlacement | None:
        """Resolve a detected ArUco marker ID to its GateMarkerPlacement, or None if not a gate marker."""
        return self.marker_lookup_table().get(int(marker_id))


def load_gate_spec(path: str | Path = DEFAULT_GATE_SPEC_PATH) -> GateArenaSpec:
    """Load GateArenaSpec from YAML (falling back to defaults for omitted optional keys)."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    arena = data.get("arena", {})
    geom_raw = data.get("geometry", {})
    aruco_raw = data.get("aruco", {})
    reserved_raw = aruco_raw.get("reserved_ids", {})
    special = data.get("special_gates", {})

    geometry = GateGeometry(
        inner_width_mm=float(geom_raw.get("inner_width_mm", 170.0)),
        inner_height_mm=float(geom_raw.get("inner_height_mm", 100.0)),
        pillar_width_mm=float(geom_raw.get("pillar_width_mm", 34.0)),
        lintel_height_mm=float(geom_raw.get("lintel_height_mm", 38.0)),
        chamfer_mm=float(geom_raw.get("chamfer_mm", 24.0)),
        material_thickness_mm=float(geom_raw.get("material_thickness_mm", 3.0)),
        foot_width_mm=float(geom_raw.get("foot_width_mm", 70.0)),
        foot_height_mm=float(geom_raw.get("foot_height_mm", 32.0)),
        foot_slot_depth_mm=float(geom_raw.get("foot_slot_depth_mm", 16.0)),
    )
    aruco = ArucoStandard(
        dictionary_name=str(aruco_raw.get("dictionary", "DICT_4X4_100")),
        border_bits=int(aruco_raw.get("border_bits", 1)),
        quiet_zone_mm=float(aruco_raw.get("quiet_zone_mm", 4.0)),
        pillar_marker_size_mm=float(aruco_raw.get("pillar_marker_size_mm", 26.0)),
        pillar_marker_center_z_mm=float(aruco_raw.get("pillar_marker_center_z_mm", 52.0)),
        lintel_marker_size_mm=float(aruco_raw.get("lintel_marker_size_mm", 30.0)),
        traffic_light_anchor_id=int(reserved_raw.get("traffic_light_anchor", 60)),
        rival_car_1_id=int(reserved_raw.get("rival_car_1", 70)),
        rival_car_2_id=int(reserved_raw.get("rival_car_2", 71)),
    )
    return GateArenaSpec(
        arena_width_m=float(arena.get("width_m", 2.0)),
        arena_height_m=float(arena.get("height_m", 2.0)),
        gate_count=int(arena.get("gate_count", 10)),
        min_gate_spacing_m=float(arena.get("min_gate_spacing_m", 0.40)),
        max_gate_spacing_m=float(arena.get("max_gate_spacing_m", 0.85)),
        geometry=geometry,
        aruco=aruco,
        start_gate_number=int(special.get("start_gate_number", 1)),
        finish_gate_number=int(special.get("finish_gate_number", 10)),
        finish_flag_width_mm=float(special.get("finish_flag_width_mm", 52.0)),
        finish_flag_height_mm=float(special.get("finish_flag_height_mm", 34.0)),
        finish_flag_cols=int(special.get("finish_flag_cols", 6)),
        finish_flag_rows=int(special.get("finish_flag_rows", 4)),
    )


def save_gate_spec(path: str | Path, spec: GateArenaSpec) -> None:
    """Persist GateArenaSpec to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g = spec.geometry
    a = spec.aruco
    payload = {
        "arena": {
            "width_m": spec.arena_width_m,
            "height_m": spec.arena_height_m,
            "gate_count": spec.gate_count,
            "min_gate_spacing_m": spec.min_gate_spacing_m,
            "max_gate_spacing_m": spec.max_gate_spacing_m,
        },
        "geometry": {
            "inner_width_mm": g.inner_width_mm,
            "inner_height_mm": g.inner_height_mm,
            "pillar_width_mm": g.pillar_width_mm,
            "lintel_height_mm": g.lintel_height_mm,
            "chamfer_mm": g.chamfer_mm,
            "material_thickness_mm": g.material_thickness_mm,
            "foot_width_mm": g.foot_width_mm,
            "foot_height_mm": g.foot_height_mm,
            "foot_slot_depth_mm": g.foot_slot_depth_mm,
        },
        "aruco": {
            "dictionary": a.dictionary_name,
            "border_bits": a.border_bits,
            "quiet_zone_mm": a.quiet_zone_mm,
            "pillar_marker_size_mm": a.pillar_marker_size_mm,
            "pillar_marker_center_z_mm": a.pillar_marker_center_z_mm,
            "lintel_marker_size_mm": a.lintel_marker_size_mm,
            "markers_per_gate": len(MARKER_SLOTS),
            "reserved_ids": {
                "traffic_light_anchor": a.traffic_light_anchor_id,
                "rival_car_1": a.rival_car_1_id,
                "rival_car_2": a.rival_car_2_id,
            },
        },
        "special_gates": {
            "start_gate_number": spec.start_gate_number,
            "finish_gate_number": spec.finish_gate_number,
            "finish_flag_width_mm": spec.finish_flag_width_mm,
            "finish_flag_height_mm": spec.finish_flag_height_mm,
            "finish_flag_cols": spec.finish_flag_cols,
            "finish_flag_rows": spec.finish_flag_rows,
        },
    }
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
