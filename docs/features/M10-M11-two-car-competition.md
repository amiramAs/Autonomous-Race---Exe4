# M10 & M11: Multi-Process 2-Car Gate Competition, Collision Recovery & Dual Real-Car Setup

## 1. Plan
- **Goal**: Build Phase 2B head-to-head 2-car ArUco gate racing with 3 decoupled OS processes (1 shared Simulator Server + 2 independent Car Clients with zero inter-car communication), realistic 3D modeling of the physical yellow/colored SUV FPV RC car, hybrid rival detection + lateral overtaking + asymmetric stuck recovery, live `/race` spectator dashboard, and dual real-car execution (2 PCs or Android USB `adb forward` relay).
- **Contracts**:
  - `TwoCarArenaWorld` (`src/race/sim_world.py`): side-by-side starting grid (`±6 cm` at `40 cm` ahead of Gate 1), rigid car-to-car 2D collision with push-out & momentum stall, ghost gate pillars, rigid `4x4 m` walls & `>2.5x2.5 m` props, per-car independent `GateGroundTruth`, race scoreboard, winner, and `race_summary.json`.
  - `sim_server.py`: FastAPI server (`port 8090`) exposing `/api/car/{id}/frame.jpg`, `/api/car/{id}/cmd`, `/api/car/{id}/overlay` (optional client HUD feedback for spectator view), `/api/race/status`, `/race` live spectator dashboard, and `/stream/car/{1|2}.mjpg` + `/stream/minimap.mjpg`.
  - `car_client.py`: completely independent autonomous car process supporting `--source sim` (connecting ONLY to its own car endpoint) and `--source real` (`--car-ip`, `--rtsp-url`, `--udp-port`, `--car-config`), `--race-mode`, `--speed-pct`, `--record`.
  - `GatePerception`: adds `RivalObservation` (ArUco `#70/#71` bonus + markerless visual detection of black roof camera pod + colored car body in lower-center corridor) and optical-flow motion score.
  - `GateNavigationController`: `--race-mode` adds competitive speed, proactive lateral offset inside the 17 cm gate opening when rival blocks center, and `STUCK_RECOVERY` (optical-flow / marker-stagnation trigger -> asymmetric reverse + lateral offset + randomized backoff `0.35-0.85 s`).
  - `tools/android_car_relay.py`: zero-dependency Python relay for Android Termux + `adb forward` forwarding Car #2 RTSP & UDP over USB to `127.0.0.1` without `172.16.11.1` subnet conflict.
- **Files**:
  - `src/simulator/gate_renderer.py` (realistic 3D mini-SUV + black FPV roof pod + lens barrel + curved antenna + shadow + optional `#70/#71`)
  - `src/autonomy/gate_perception.py`, `src/autonomy/gate_controller.py`, `src/telemetry/gate_overlay.py`
  - `src/race/{__init__.py,sim_world.py,sim_server.py,car_client.py,launch.py}`, `src/race/static/race.html`
  - `src/app/static/index.html` (quick link to `/race` spectator dashboard)
  - `tools/android_car_relay.py`, `tools/start_android_relay.ps1`
  - `tests/test_race_competition.py`
- **Subtasks**:
  - [x] Upgrade 3D `RivalCarVisual` rendering to match physical mini-SUV + black FPV roof camera pod + lens + antenna + floor shadow.
  - [x] Add hybrid `RivalObservation` + frame-motion stagnation detector to `GatePerception`, plus `race_mode` overtaking & asymmetric `STUCK_RECOVERY` to `GateNavigationController` and HUD alerts to `GateOverlayRenderer`.
  - [x] Implement `src/race/sim_world.py`, `src/race/sim_server.py`, `src/race/static/race.html`, `src/race/car_client.py`, and `src/race/launch.py`.
  - [x] Implement `tools/android_car_relay.py` + `tools/start_android_relay.ps1` for dual physical car execution via Android USB.
  - [x] Write and run Phase 2 tests (`tests/test_race_competition.py`) verifying car-to-car collisions, hybrid rival detection, stuck deadlock breaking, `/race` server API, full 2-car race completion, and localhost relay forwarding.
- **Done Criteria & Edge Cases**:
  - Two cars colliding head-on or jamming inside the same gate physically block/push each other, trigger asymmetric `STUCK_RECOVERY` with different randomized backoffs, break the deadlock, and finish the race.
  - Visual rival detector identifies rival car both WITH and WITHOUT `#70/#71` ArUco stickers.
  - All 3 processes run cleanly as independent OS processes (or via FastAPI `TestClient` in unit tests) with zero inter-car communication and valid `race_summary.json` + per-car `gates_map.csv`.

## 2. Result & Verification
- **Built**:
  - `src/simulator/gate_renderer.py`: upgraded `RivalCarVisual` 3D model from real car photos (yellow/red mini-SUV hull & cabin, tinted windows, headlights/taillights, 4 tires, matte-black FPV roof camera pod, protruding lens barrel, curved wire antenna, floor shadow, and optional `#70/#71` pod tags).
  - `src/autonomy/gate_perception.py`, `gate_controller.py`, `src/telemetry/gate_overlay.py`: hybrid rival detection (ArUco `#70/#71` + markerless dark-pod/colored-SUV visual detector), optical-flow/stagnation stuck detector, `--race-mode` competitive cruise speed + lateral overtaking inside the `17 cm` gate opening + asymmetric `STUCK_RECOVERY` with randomized backoff (`0.38–0.82 s`), and `RIVAL` / `STUCK_RECOVERY` HUD badges.
  - `src/race/`: `TwoCarArenaWorld` (`sim_world.py`), standalone FastAPI `sim_server.py` + live 3-column `/race` spectator dashboard (`static/race.html`), decoupled `car_client.py` (`--source sim` & `--source real` with per-car recording), and 1-click 3-process OS `launch.py`.
  - `tools/android_car_relay.py` & `tools/start_android_relay.ps1`: zero-dependency Android Termux + `adb forward` RTSP/UDP USB pass-through relay for running 2 physical `172.16.11.1` cars from 1 PC.
- **Tests**:
  - `pytest tests/test_race_competition.py -v` -> **`7 passed`** (car-to-car rigid collision, hybrid rival detection with & without stickers, head-on gate-jam `STUCK_RECOVERY`, full 2-car 10-gate race with `race_summary.json`, `/race` server endpoints, and localhost USB relay pass-through).
  - Regression check on M9 autonomy & Web UI tests -> passing.
- **Notes / Limits**:
  - Live physical 2-car race demo (`11.3`) remains ready once physical gates and the 2nd car are on hand.
