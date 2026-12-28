"""Unit & OpenCV ArUco readability tests for M7 Gate Standard and Printable Generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.gates import (
    A4_LANDSCAPE_MM,
    A4_PORTRAIT_MM,
    DEFAULT_GATE_SPEC_PATH,
    ArucoStandard,
    GateArenaSpec,
    GateGeometry,
    generate_print_pack,
    load_gate_spec,
    mm_to_px,
    render_aruco_marker_patch,
    render_gate_cutout_sheet,
    save_gate_spec,
)


def test_default_gate_spec_yaml_loads_and_fits_a4_landscape() -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    assert spec.arena_width_m == pytest.approx(2.0)
    assert spec.arena_height_m == pytest.approx(2.0)
    assert spec.gate_count == 10
    assert spec.aruco.dictionary_name == "DICT_4X4_100"

    # Physical gate outer silhouette must fit comfortably inside A4 Landscape (297 x 210 mm)
    assert spec.geometry.outer_width_mm <= A4_LANDSCAPE_MM[0] - 10.0
    assert spec.geometry.outer_height_mm <= A4_LANDSCAPE_MM[1] - 15.0
    assert 200.0 <= spec.geometry.inner_width_mm <= 240.0
    assert 140.0 <= spec.geometry.inner_height_mm <= 165.0


def test_all_50_gate_markers_unique_and_3d_corners_accurate() -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    gates = spec.build_gates()
    assert len(gates) == 10
    assert gates[0].role == "start"
    assert gates[-1].role == "finish"
    assert all(g.role == "checkpoint" for g in gates[1:-1])

    lookup = spec.marker_lookup_table()
    assert len(lookup) == 50
    assert set(lookup.keys()) == set(range(50))

    # Reserved IDs must not collide with any gate marker
    reserved = set(spec.reserved_ids().values())
    assert reserved.isdisjoint(lookup.keys())

    # Verify Gate #4 front (3 markers) & back (2 pillar markers) geometry and solvePnP corner ordering
    g4 = gates[3]
    assert len(g4.markers_for_side("front")) == 3
    assert len(g4.markers_for_side("back")) == 2
    front_top = g4.marker_at("front", "top_lintel")
    back_left = g4.marker_at("back", "left_pillar")
    back_right = g4.marker_at("back", "right_pillar")
    assert front_top.marker_id == 16
    assert back_left.marker_id == 18
    assert back_right.marker_id == 19
    with pytest.raises(KeyError):
        g4.marker_at("back", "top_lintel")
    assert front_top.normal_xyz == (0.0, -1.0, 0.0)
    assert back_left.normal_xyz == (0.0, 1.0, 0.0)
    assert spec.lookup_marker_id(16) == front_top
    assert spec.lookup_marker_id(999) is None

    # Front top marker: TL=(-half, y, cz+half), TR=(+half, y, cz+half), BR=(+half, y, cz-half), BL=(-half, y, cz-half)
    tl, tr, br, bl = front_top.corners_3d_local_m()
    assert tr[0] - tl[0] == pytest.approx(front_top.size_m)
    assert tl[2] - bl[2] == pytest.approx(front_top.size_m)
    assert tl[1] == pytest.approx(br[1])

    # Back pillar marker faces +Y, so viewer's right is -X
    b_tl, b_tr, b_br, b_bl = back_left.corners_3d_local_m()
    assert b_tl[0] - b_tr[0] == pytest.approx(back_left.size_m)
    assert b_tl[2] - b_bl[2] == pytest.approx(back_left.size_m)


def test_gate_spec_validation_rejects_physical_conflicts() -> None:
    # Pillar marker + quiet zone wider than pillar
    with pytest.raises(ValueError, match="exceeds pillar width"):
        GateArenaSpec(
            geometry=GateGeometry(pillar_width_mm=30.0),
            aruco=ArucoStandard(pillar_marker_size_mm=26.0, quiet_zone_mm=4.0),
        )

    # Pillar marker overlapping the base stabilizer foot
    with pytest.raises(ValueError, match="overlaps base foot"):
        GateArenaSpec(
            geometry=GateGeometry(foot_height_mm=40.0),
            aruco=ArucoStandard(pillar_marker_size_mm=26.0, quiet_zone_mm=4.0, pillar_marker_center_z_mm=50.0),
        )

    # Reserved ID colliding with gate marker ID range (0..59)
    with pytest.raises(ValueError, match="collide"):
        GateArenaSpec(aruco=ArucoStandard(traffic_light_anchor_id=12))

    # Unsupported ArUco dictionary name
    with pytest.raises(ValueError, match="Unsupported"):
        ArucoStandard(dictionary_name="DICT_NON_EXISTENT")


def test_gate_spec_yaml_round_trip(tmp_path: Path) -> None:
    original = GateArenaSpec(
        geometry=GateGeometry(inner_width_mm=220.0, material_thickness_mm=2.5),
    )
    out = tmp_path / "custom_gate_spec.yaml"
    save_gate_spec(out, original)
    reloaded = load_gate_spec(out)
    assert reloaded == original


def test_cutout_sheet_exact_a4_landscape_dimensions() -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    dpi = 150
    sheet = render_gate_cutout_sheet(spec, dpi=dpi)
    assert sheet.shape == (mm_to_px(A4_LANDSCAPE_MM[1], dpi), mm_to_px(A4_LANDSCAPE_MM[0], dpi), 3)


def test_print_pack_generates_valid_pdf_and_all_53_aruco_markers_decode(tmp_path: Path) -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    dpi = 150
    outputs = generate_print_pack(spec, tmp_path, dpi=dpi, build_pdf=True)

    png_files = outputs["png_files"]
    assert isinstance(png_files, list)
    # 1 cutout template + 5 marker sheets (2 gates each) + 1 special extras sheet = 7 A4 sheets
    assert len(png_files) == 7
    assert all(p.exists() for p in png_files)

    pdf_file = outputs["pdf_file"]
    assert isinstance(pdf_file, Path)
    assert pdf_file.exists()
    assert pdf_file.read_bytes().startswith(b"%PDF-")

    # Verify portrait sheet dimensions
    first_marker_img = cv2.imread(str(png_files[1]))
    assert first_marker_img is not None
    assert first_marker_img.shape == (mm_to_px(A4_PORTRAIT_MM[1], dpi), mm_to_px(A4_PORTRAIT_MM[0], dpi), 3)

    # Scan ALL marker sheets + extras sheet with OpenCV ArucoDetector and confirm every single ID decodes!
    detector = cv2.aruco.ArucoDetector(spec.aruco.get_dictionary(), cv2.aruco.DetectorParameters())
    detected_ids: set[int] = set()
    for sheet_path in png_files[1:]:
        img = cv2.imread(str(sheet_path))
        assert img is not None
        _, ids, _ = detector.detectMarkers(img)
        assert ids is not None, f"No ArUco markers detected on {sheet_path.name}"
        detected_ids.update(int(x) for x in ids.flatten())

    expected_ids = set(range(50)) | set(spec.reserved_ids().values())
    assert detected_ids == expected_ids


def test_render_aruco_marker_patch_preserves_white_quiet_zone() -> None:
    aruco_std = ArucoStandard()
    patch = render_aruco_marker_patch(7, aruco_std, marker_size_px=64, quiet_zone_px=10)
    assert patch.shape == (84, 84, 3)
    # Top, bottom, left, right quiet-zone borders must be pure white (255)
    assert int(np.min(patch[:10, :, :])) == 255
    assert int(np.min(patch[-10:, :, :])) == 255
    assert int(np.min(patch[:, :10, :])) == 255
    assert int(np.min(patch[:, -10:, :])) == 255
