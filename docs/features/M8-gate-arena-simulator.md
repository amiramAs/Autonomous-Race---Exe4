# M8: 2x2 m Gate-Arena 3D FPV Simulator

## 1. Plan
- **Goal**: Build a high-realism, physics- and optics-accurate 3D FPV simulator for 10 sequential double-sided ArUco racing gates (`configs/gate_spec.yaml`) inside a `4x4 m` indoor room (`2x2 m` gate region), integrated with a top-level Track/Gates switcher in the Unified Web Control Center and split Phase 1 / Phase 2 pytest markers.
- **Contracts**:
  - `GateArenaSimulator` implements `VideoSource` (`read() -> Frame | None`) and `CarActuator` (`send(ControlCommand)` with `speed in [-100, 100]`), exposing `step()` -> `(Frame | None, GateGroundTruth)` and `render_top_down(size)`.
  - Uses `src.gates.spec.GateArenaSpec` as the single source of truth for 1:1 gate geometry, `DICT_4X4_100` ArUco IDs (`0..49`, `#60` traffic-light anchor, `#70/#71` M10 rival tags), and Gate 10 checkered finish flags.
  - Pytest markers in `pyproject.toml` + `tests/conftest.py`: `phase1`, `phase2`, `shared` so `pytest -m phase2` runs Phase 2 tests rapidly without running all Phase 1 track tests.
- **Files**:
  - `pyproject.toml`, `tests/conftest.py` (pytest phase markers)
  - `src/simulator/gate_arena.py` (arena world, floor themes, layout generator `standard`/`hard`, room props, traffic light model, `GateGroundTruth`)
  - `src/simulator/gate_renderer.py` (circular glowing neon portals & cyberpunk racing arena, double-sided `DICT_4X4_100` ArUco homography with strict backface culling, floor energy pads, holographic banners, cast floor shadows, phone traffic light + top `#60`, 3D depth-aware blur, `(k1, k2)` distortion, speed-scaled 3-axis jitter, RTSP/H.264 artifacts, top-down minimap, and realistic 3D mini-SUV rival car visuals)
  - `src/simulator/gate_env.py` (`GateArenaSimulator`, realism presets `clean`/`realistic`/`stress`, `0.50 m/s` forward / `0.38 m/s` reverse kinematics, wheel scrub / trim / battery / delay jitter, ghost gate-pillar collision flag, rigid `4x4 m` walls & `>2.5x2.5 m` props)
  - `src/simulator/manual_gates.py` (interactive High-DPI manual CLI with reverse & live controls)
  - `src/simulator/__init__.py` (exports)
  - `src/app/engine.py`, `src/app/server.py`, `src/app/static/{index.html,app.js,styles.css}` (top Track vs. Gate Arena switcher supporting Autonomous, Manual, and Recording modes)
  - `tests/test_gate_arena.py`, `tests/test_app.py` (Phase 2 unit, physics, layout, ArUco+solvePnP, and Web UI tests)
- **Subtasks**:
  - [x] Add `phase1`/`phase2`/`shared` pytest markers (`pyproject.toml`, `tests/conftest.py`).
  - [x] Implement `gate_arena.py`: `2x2 m` sequential 10-gate layout generator (`standard` guaranteed FOV/unobstructed visibility + `hard` tight turns), `4x4 m` room props outside `2.5x2.5 m`, traffic light state machine, `GateGroundTruth`.
  - [x] Implement `gate_renderer.py`: circular glowing neon portals in a cyberpunk racing arena (upgraded from early cardboard arches), electric-cyan front / magenta back / gold Gate 10 finish styling, floor contact energy pads, double-sided ArUco markers, cast shadows, phone traffic light with top `#60`, `lab_tiles`/`dark_parquet`/`white_surface` floors, 3D depth blur, `(k1, k2)` distortion, speed-scaled zero-when-stationary camera jitter, RTSP artifacts, glare, and top-down minimap with realistic car sprites.
  - [x] Implement `gate_env.py` + `manual_gates.py`: `GateArenaSimulator` with `clean`/`realistic`/`stress` physics+optics presets, ghost gate collision flagging, rigid `4x4 m` wall & prop collisions, sequential forward-only gate pass & false-start GT.
  - [x] Add Track Mode / Gate Arena Mode top header switcher in `src/app/` (Autonomous, Manual & Recording modes + floor/difficulty/realism/seed/traffic-light/delay controls).
  - [x] Write and run Phase 2 tests (`pytest -m phase2`) including real `cv2.aruco` + `cv2.solvePnP` verification on `realistic` frames.
- **Done Criteria & Edge Cases**:
  - `standard` generator succeeds across 20+ seeds with 0 overlaps, `[0.40, 0.85] m` spacing, and unobstructed FOV from Gate `i` to Gate `i+1`.
  - Real `cv2.aruco.ArucoDetector(DICT_4X4_100)` + `cv2.solvePnP` reliably detects gate front/back markers and `#60` traffic-light anchor on `realistic` frames with zero front/back bleed-through.
  - Ghost pillars flag `gate_collision` without blocking the car; `4x4 m` walls and `>2.5x2.5 m` props physically block the car.
  - Forward-only sequential crossing advances `target_gate` `1 -> 10`; crossing Gate 1 before green flags `false_start=True`.
  - Web UI top switcher cleanly isolates Track Mode (Part 1) and Gate Arena Mode (Part 2) without breaking Phase 1 tests.

## 2. Result & Verification
- **Built**:
  - `src/simulator/gate_arena.py`: deterministic `standard`/`hard` 10-gate layout generator inside `2x2 m` (within `4x4 m` room), neon-cyan/azure gate palette, Gate 1 smartphone traffic light with top ArUco `#60`, rigid `>2.5x2.5 m` room props, and `GateGroundTruth`.
  - `src/simulator/gate_renderer.py`: circular/semicircular futuristic neon racing portals with double glowing rings, floor energy pads, chevron accents, Gate 10 finish styling, cast floor shadows, double-sided `DICT_4X4_100` ArUco homography with strict backface culling, 3D depth-aware blur, `(k1, k2)` radial distortion, speed-scaled 3-axis vibration jitter (zero when stationary), RTSP/H.264 artifacts, 3 floor themes (`lab_tiles`/`dark_parquet`/`white_surface`), top-down minimap with realistic car sprites, and M10 3D mini-SUV `other_cars` rendering.
  - `src/simulator/gate_env.py` & `src/simulator/manual_gates.py`: `GateArenaSimulator` (`VideoSource` + `CarActuator`) with `clean`/`realistic`/`stress` presets (`0.50 m/s` forward / `0.38 m/s` reverse, wheel scrub, trim drift, battery scale, delay jitter), ghost gate pillars, rigid `4x4 m` walls & props, and sequential forward-only gate crossing + false-start detection.
  - `src/app/`: top header `Track Mode (Part 1)` / `Gate Arena (Part 2)` switcher isolating Phase 1 tracks from Phase 2 Gate Arena (full Autonomous, Manual & Recording support integrated in M9) + `pyproject.toml` / `tests/conftest.py` phase markers.
- **Tests**:
  - `pytest tests/test_gate_arena.py -v` -> **`19 passed`** (layout visibility/bounds across seeds, hard blind turn, `clean`/`realistic` ArUco + `solvePnP` at 40 cm & 85 cm, sequential pass/false-start, ghost pillars vs. rigid walls/props, traffic light countdown & turn scrub, all floor themes/realism profiles, stationary-zero speed-scaled jitter).
  - `pytest -m phase2 -v` -> **`54 passed`** (full Phase 2 suite: M7 + M8 + M9 + M10–M11 + Web UI).
