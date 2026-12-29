# M7: Physical Gate Standard & 1:1 Printable ArUco Generator

## 1. Plan
- **Goal**: Define a single-source-of-truth physical, 3D-coordinate, and ArUco marker specification for the 10 sequential racing gates (`2×2 m` arena) and build a 1:1 physical-scale A4 printable PNG + multi-page PDF generator ready for cardboard/foamboard construction.
- **Contracts**:
  - `configs/gate_spec.yaml` -> `GateArenaSpec` (`GateGeometry`, `ArucoStandard`, `GateDefinition`, `GateMarkerPlacement`).
  - Local 3D gate frame (meters): origin `(0, 0, 0)` at floor center of opening; `+X` right pillar; `+Y` forward through gate; `+Z` upward.
  - `GateMarkerPlacement.corners_3d_local_m()` returns clockwise `(TL, TR, BR, BL)` 3D points directly usable by `cv2.solvePnP` (M9) and 3D gate texturing (M8).
  - ArUco dictionary: `DICT_4X4_100` (identical 4×4 bit grid & `maxCorrectionBits=1` as `DICT_4X4_50`, with 100 IDs):
    - Gates `1..10`: 5 unique IDs per gate (`base = (g - 1) * 5`: front L/TOP/R = `base + 0..2`, back pillars L/R = `base + 3..4`, total IDs `0..49`) — keeping the wide 20.4 cm pillar baseline on both faces for accurate `solvePnP` localization & arena mapping while eliminating redundant back-lintel stickers.
    - Reserved utility IDs: `60` = Gate 1 smartphone traffic-light anchor, `70` / `71` = Phase 2B rival cars.
  - `generate_print_pack(spec, output_dir, dpi=300, build_pdf=True)` -> 7 exact-scale A4 PNG sheets + combined `gate_print_pack_A4.pdf`.
- **Files**: `configs/gate_spec.yaml`, `src/gates/spec.py`, `src/gates/printable.py`, `src/gates/__init__.py`, `tests/test_gates.py`.
- **Subtasks**:
  - [x] **7.1** Define 10-gate physical geometry (`170×100 mm` opening, `238×138 mm` outer arch fitting 1:1 on A4 Landscape, `34 mm` pillars, `38 mm` lintel, `70×32 mm` slot-fit feet) and deterministic `DICT_4X4_100` ID + 3D corner standard.
  - [x] **7.2** Build 1:1 A4 printable generator (`py -m src.gates.printable`) producing cutout template + feet + 100 mm ruler, 5 front/back marker & badge sheets (Gates 1–10), special extras sheet (Gate 10 checkered finish flags + Gate 1 traffic-light anchor + Phase 2B rival car markers), and combined multi-page A4 PDF.
- **Done Criteria & Edge Cases**:
  - Physical conflict validation rejects markers wider than pillars/lintel, overlapping base feet, or colliding reserved IDs.
  - OpenCV `cv2.aruco.ArucoDetector` decodes 100% of all 53 rendered ArUco IDs (`0..49, 60, 70, 71`) directly from the generated A4 sheets with zero misses.
  - Visual check confirms crisp ASCII labels, clean white quiet zones, and exact A4 millimeter aspect ratio.

## 2. Result & Verification
- **Built**:
  - `configs/gate_spec.yaml` & `src/gates/spec.py`: Complete validated arena, geometry, and 3D ArUco marker contract shared across M7/M8/M9.
  - `src/gates/printable.py`: Zero-extra-dependency (OpenCV + Pillow) CLI generating 7 A4 sheets at 300 DPI plus `gate_print_pack_A4.pdf` (with `--slot-mm` override for cardboard/Bristol thickness and a 100 mm scale ruler on every sheet).
- **Tests**: `pytest tests/test_gates.py -v` -> **`7 passed`** (including full OpenCV `ArucoDetector` scan decoding all 53 generated markers and PDF header validation).
- **CLI Verification**: `py -m src.gates.printable --output data/gates_printable --dpi 300` -> cleanly produced 7 A4 PNGs + `data/gates_printable/gate_print_pack_A4.pdf` with zero warnings and visually verified layouts.
