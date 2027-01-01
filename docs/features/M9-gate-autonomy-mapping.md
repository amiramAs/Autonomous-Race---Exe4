# M9: Gate Perception, Live 2D Mapping, Traffic Light, Autonomy & Arcade Overlay

## 1. Plan
- **Goal**: Build end-to-end Phase 2A autonomous sequential 10-gate racing with real-time ArUco `solvePnP` perception, live 2D ArUco Landmark SLAM mapping (`gates_map.csv` + bottom-right overlay minimap), smartphone traffic-light detection & `/traffic-light` web page, forward-biased gate navigation with map-assisted reverse-search fallback, and an arcade gate-pass HUD overlay — working seamlessly in both the M8 simulator and physical RC car modes.
- **Contracts**:
  - `GatePerception.process(frame, target_gate) -> GatePerceptionState`: detects all visible `DICT_4X4_100` gate markers (front & back, target + background), runs upright-disambiguated multi-marker `solvePnP` (`88 deg` HFOV default or optional `configs/camera_calibration.yaml`), and detects Gate 1 traffic light (`red`/`yellow`/`green`/`unknown`) anchored by ArUco `#60` with 3-frame green debounce.
  - `GateArenaMapper`: ego-start world frame `(0, 0, 0 deg)` fusing delay-aware kinematic odometry with front/back `solvePnP` observations to localize the car and build/refine the 2D gate map (including distant background gates). Exports `gates_map.csv` (`gate_id, first_seen_time, last_updated_time, x_m, y_m, yaw_deg, observations, passed_time`).
  - `GateNavigationController`: `WAIT_GREEN -> APPROACH_GATE -> COMMIT_PASS -> SEARCH_REVERSE -> FINISH`; forward-biased whenever target gate is visible, short `COMMIT_PASS` on close visual exit, and map-assisted reverse/3-point search reserved strictly for lost line-of-sight or rear-gate sightings.
  - `GateOverlayRenderer`: arcade HUD with 10-gate progress strip, AR gate reticles, animated `+GATE k/10` pass burst + split time, compact bottom-left steering/throttle gauges, and live translucent bottom-right 2D discovered-gate minimap.
- **Files**:
  - `src/autonomy/gate_perception.py`
  - `src/autonomy/gate_mapper.py`
  - `src/autonomy/gate_controller.py`
  - `src/autonomy/gate_benchmark.py`
  - `src/autonomy/__init__.py`
  - `src/telemetry/gate_overlay.py`, `src/telemetry/recorder.py`, `src/telemetry/__init__.py`
  - `src/app/engine.py`, `src/app/server.py`, `src/app/static/{index.html,app.js,traffic_light.html}`
  - `tests/test_gate_autonomy.py`, `tests/test_app.py`
- **Subtasks**:
  - [x] Implement `gate_perception.py` (ArUco + upright multi-marker `solvePnP` + `#60`-anchored traffic light detector).
  - [x] Implement `gate_mapper.py` (live 2D ArUco Landmark SLAM + `gates_map.csv` writer).
  - [x] Implement `gate_controller.py` (forward-biased Smith-predicted gate approach, multi-cue `COMMIT_PASS`, map-assisted `SEARCH_REVERSE`).
  - [x] Implement `gate_overlay.py` + `RaceRecorder` `gates_map.csv` support (arcade burst + bottom-right live 2D minimap).
  - [x] Integrate Autonomous + Recording modes for Gate Arena and `/traffic-light` smartphone page into `src/app/`.
  - [x] Add `gate_benchmark.py` and Phase 2 tests (`pytest -m phase2`) verifying passive SLAM accuracy, traffic light, 10/10 gate completion, and Web UI.
- **Done Criteria & Edge Cases**:
  - Passive SLAM gate map accuracy verified within realistic bounds against simulator GT across multiple gates.
  - Traffic light holds cleanly on RED/YELLOW (zero false starts) and releases within <= 0.3s after GREEN.
  - Closed-loop autonomous runs pass all 10/10 sequential gates on randomized `standard` and `hard` `realistic` layouts, exporting valid `gates_map.csv` alongside `commands.csv`.
  - `/traffic-light` serves a clean standalone smartphone page with ArUco `#60` at top; Web UI supports Autonomous Gate Arena across Simulator, Real Car, and Recording modes.

## 2. Result & Verification
- **Built**:
  - `src/autonomy/gate_perception.py`: `DICT_4X4_100` gate detector with upright-disambiguated multi-marker `solvePnP` (`88 deg` HFOV default + optional `configs/camera_calibration.yaml`), 2D/3D ArUco hallucination & single-marker yaw stabilization filters, front/back separation, background gate detection, and `#60`-anchored affine hue-gated Red/Yellow/Green traffic-light classifier with anti-bloom gamma fallback & 3-frame green debounce (zero green-into-yellow bleed).
  - `src/autonomy/gate_mapper.py` & `src/telemetry/recorder.py`: live ego-start `(0, 0, 0)` 2D ArUco Landmark SLAM fusing delay-aware odometry (with full `360°` turn preservation, real-car steering deadband, and stall pause) with multi-frame candidate confirmation, covisibility anchoring, passed-gate locking, live rival car 2D projection, and `gates_map.csv` export (`gate_id, first_seen_time, last_updated_time, x_m, y_m, yaw_deg, observations, passed_time`) alongside `commands.csv`.
  - `src/autonomy/gate_controller.py` & `src/autonomy/gate_benchmark.py`: forward-biased Smith-predicted `GateNavigationController` (`WAIT_GREEN -> APPROACH_GATE -> COMMIT_PASS -> SEARCH_REVERSE -> STUCK_RECOVERY -> FINISH`) preferring tight forward turns over reverse, with continuous clear-of-FOV `COMMIT_PASS`, tight-curve close-exit & next-gate pass confirmation, and anti-vertigo map-assisted `SEARCH_REVERSE`.
  - `src/telemetry/gate_overlay.py` & `src/telemetry/assets/*.png`: Stage-1 PC racing-game HUD with translucent neon portal aura (`1 cm` downward offset matching physical sticker height), animated inward chevrons (`>>> <<<`), holographic gate header banner, curved neon racing guidance beam + rotating target reticle, green gate-pass screen flash (`+GATE k/10`) + persistent `FINISH` banner, and realistic sprite-based live 2D SLAM minimap (`gate_arch_top.png`, `gate_finish_top.png`, `start_pad_top.png`, `map_floor_tile.png` at 35% opacity + live rival car sprite).
  - `src/app/`: enabled Gate Arena Autonomous, Manual, and Recording modes for Simulator & Real Car (with `Wait for Traffic Light (#60)` toggle for no-phone practice), plus standalone offline-capable smartphone `/traffic-light` page (embedded SVG `#60` fallback, `CAM GRAY` `#c0c0c0` anti-bloom mode, random `2–8 s` Red + `1 s` Orange countdown, Wake Lock, clean fullscreen mode) and `/api/traffic-light/anchor.png`.
- **Tests & Benchmarks**:
  - `py -m src.autonomy.gate_benchmark` (`realistic`, `lab_tiles`, `0.50 m/s` physics, compact `170×100 mm` neon portals, auto traffic light):
    - `standard` seeds `42, 7, 99`: **10/10** finish on all 3 (`26.7–28.2 s`, `0` false starts, `0` pillar hits, `10/10` mapped, `12.0–46.6 cm` mean map error, `0` reverse frames).
    - `hard` seeds `42, 7`: **10/10** finish on both (`27.6–36.1 s`, `0` false starts, `0` pillar hits, `10/10` mapped, `9.9 cm` mean map error on seed 7, active reverse-search engaged cleanly on blind turns).
  - `pytest tests/test_gate_autonomy.py -v`: **`18 passed`** (multi-marker `solvePnP`, `#60` affine hue-gated light + gamma fallback, passive SLAM + `gates_map.csv`, closed-loop 10/10 race, active reverse search, Stage-1 HUD & sprite minimap, hallucination filters, covisibility & 360° SLAM turns, tight-curve pass confirmation).
  - `pytest -m phase2 -v`: **`54 passed`** (full Phase 2 suite: M7 + M8 + M9 + M10–M11 + Web UI).
- **Notes / Limits**:
  - Live physical car run with the 10 built cardboard gates and phone traffic light (`9.6`) remains ready for lab verification.
