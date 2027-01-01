# M10 & M11: Multi-Process 2-Car Gate Competition, Collision Recovery & Dual Real-Car Setup

## 1. Plan
- **Goal**: Build Phase 2B head-to-head 2-car ArUco gate racing with 3 decoupled OS processes (1 shared Simulator Server + 2 independent Car Clients with zero inter-car communication), realistic 3D modeling of the physical yellow/colored SUV FPV RC car, hybrid rival detection + lateral overtaking + asymmetric stuck recovery, live `/race` spectator dashboard, and dual real-car execution (2 PCs or Android USB `adb forward` relay).
- **Contracts**:
  - `TwoCarArenaWorld` (`src/race/sim_world.py`): side-by-side starting grid (`±6 cm` at `40 cm` ahead of Gate 1), rigid car-to-car 2D collision with push-out & momentum stall, ghost gate pillars, rigid `4x4 m` walls & `>2.5x2.5 m` props, per-car independent `GateGroundTruth`, race scoreboard, winner, and `race_summary.json`.
  - `sim_server.py`: lock-free FastAPI server (`port 8090`, micro-locks never held during rendering) exposing `/api/car/{id}/frame.jpg`, `/api/car/{id}/cmd`, `/api/car/{id}/overlay` (optional client HUD feedback for spectator view), `/api/race/status`, `/api/race/control`, `/api/race/shutdown`, `/race` live spectator dashboard, and `/stream/car/{1|2}.mjpg` + `/stream/minimap.mjpg`. Auto-stops to a clean `STOPPED` screen after Gate 10 finish with instant Start restart.
  - `car_client.py`: completely independent autonomous car process using persistent keep-alive HTTP (`SimServerCarLink`), supporting `--source sim` (connecting ONLY to its own car endpoint) and `--source real` (`--car-ip`, `--rtsp-url`, `--rtsp-transport`, `--udp-port`, `--car-config`), `--race-mode`, `--speed-pct`, `--record-dir`, and automatic exit after Gate 10 finish.
  - `GatePerception`: adds `RivalObservation` (ArUco `#70/#71` bonus + markerless visual detection of black roof camera pod + colored car body in lower-center corridor with warm wood-parquet floor rejection) and optical-flow motion score.
  - `GateNavigationController`: `--race-mode` adds competitive speed, proactive overtaking (`5.2 cm` lateral offset inside the `17 cm` gate opening; `13.2 cm` passing swing in open arena with `0.45 s` lane hold and `1.16×` speed boost), and `STUCK_RECOVERY` (optical-flow / marker-stagnation trigger -> asymmetric reverse + lateral offset + randomized backoff `0.38–0.82 s`).
  - `tools/android_car_relay.py` + `configs/car2_usb_relay.yaml`: zero-dependency Python relay for Android Termux + `adb forward` forwarding Car #2 RTSP (over TCP) & UDP over USB to `127.0.0.1` without `172.16.11.1` subnet conflict; integrated into the Unified Web Control Center via the decoupled `PC WiFi` / `USB Relay` transport selector and `2-Car Competition Mode` toggle (`Car 1 / Car 2`).
- **Files**:
  - `src/simulator/gate_renderer.py` (realistic 3D mini-SUV + black FPV roof pod + lens barrel + curved antenna + shadow + optional `#70/#71`)
  - `src/autonomy/gate_perception.py`, `src/autonomy/gate_mapper.py`, `src/autonomy/gate_controller.py`, `src/telemetry/gate_overlay.py`
  - `src/race/{__init__.py,sim_world.py,sim_server.py,car_client.py,launch.py}`, `src/race/static/race.html`
  - `src/app/{engine.py,server.py,static/index.html,static/app.js}`, `configs/car2_usb_relay.yaml` (Web UI `2-Car Competition Mode`, `Car 1 / Car 2`, decoupled `PC WiFi` / `USB Relay` transport, and dynamic `/race` spectator link)
  - `tools/android_car_relay.py`, `tools/start_android_relay.ps1`
  - `tests/test_race_competition.py`, `tests/test_app.py`
- **Subtasks**:
  - [x] Upgrade 3D `RivalCarVisual` rendering to match physical mini-SUV + black FPV roof camera pod + lens + antenna + floor shadow.
  - [x] Add hybrid `RivalObservation` + frame-motion stagnation detector to `GatePerception`, live rival 2D projection to `GateArenaMapper`, `race_mode` overtaking (open-arena swing + hold + boost + 17 cm gate offset) & asymmetric `STUCK_RECOVERY` to `GateNavigationController`, and HUD alerts + rival minimap sprite to `GateOverlayRenderer`.
  - [x] Implement `src/race/sim_world.py`, lock-free `src/race/sim_server.py`, `src/race/static/race.html`, persistent keep-alive `src/race/car_client.py`, and 1-command 3-process `src/race/launch.py` (with auto-stop/auto-exit on finish).
  - [x] Implement `tools/android_car_relay.py`, `tools/start_android_relay.ps1`, `configs/car2_usb_relay.yaml`, and Web Control Center `PC WiFi` / `USB Relay` decoupled transport + `2-Car Competition Mode` controls.
  - [x] Write and run Phase 2 tests (`tests/test_race_competition.py`, `tests/test_app.py`) verifying car-to-car collisions, hybrid rival detection, overtaking hold/boost, stuck deadlock breaking, `/race` server API, full 2-car race completion, localhost relay forwarding, and USB transport isolation.
- **Done Criteria & Edge Cases**:
  - Two cars colliding head-on or jamming inside the same gate physically block/push each other, trigger asymmetric `STUCK_RECOVERY` with different randomized backoffs, break the deadlock, and finish the race.
  - Visual rival detector identifies rival car both WITH and WITHOUT `#70/#71` ArUco stickers while rejecting warm wood floor reflections.
  - All 3 processes run cleanly as independent OS processes (or via FastAPI `TestClient` in unit tests) with zero inter-car communication and valid `race_summary.json` + per-car `gates_map.csv`.
  - Selecting `USB Relay` transport in Web UI always routes to `127.0.0.1:23459` + TCP RTSP while letting the user choose any physical car calibration preset without PC WiFi auto-override.

## 2. Result & Verification
- **Built**:
  - `src/simulator/gate_renderer.py`: upgraded `RivalCarVisual` 3D model from real car photos (yellow/red mini-SUV hull & cabin, tinted windows, headlights/taillights, 4 tires, matte-black FPV roof camera pod, protruding lens barrel, curved wire antenna, floor shadow, and optional `#70/#71` pod tags).
  - `src/autonomy/gate_perception.py`, `gate_mapper.py`, `gate_controller.py`, `src/telemetry/gate_overlay.py`: hybrid rival detection (ArUco `#70/#71` + markerless dark-pod/colored-SUV visual detector), live rival projection on 2D SLAM minimap, optical-flow/stagnation stuck detector, `--race-mode` competitive cruise speed + side-by-side overtaking (`5.2 cm` inside the `17 cm` gate opening, `13.2 cm` open-arena swing with `0.45 s` lane hold & `1.16×` boost) + asymmetric `STUCK_RECOVERY` with randomized backoff (`0.38–0.82 s`), and `RIVAL` / `STUCK_RECOVERY` HUD badges.
  - `src/race/`: `TwoCarArenaWorld` (`sim_world.py`), lock-free FastAPI `sim_server.py` + live 3-column `/race` spectator dashboard (`static/race.html`) with post-finish `STOPPED` screen & instant restart, decoupled keep-alive `car_client.py` (`--source sim` & `--source real` with per-car recording & auto-exit on finish), and 1-command 3-process OS `launch.py`.
  - `tools/android_car_relay.py`, `tools/start_android_relay.ps1`, `configs/car2_usb_relay.yaml`, & `src/app/`: zero-dependency Android Termux + `adb forward` RTSP(TCP)/UDP USB pass-through relay (~3–10 ms added latency) plus Web Control Center `PC WiFi` / `USB Relay` transport switcher and `2-Car Competition Mode` (`Car 1 / Car 2`).
- **Tests**:
  - `pytest tests/test_race_competition.py -v` -> **`8 passed`** (car-to-car rigid collision, hybrid rival detection with & without `#70/#71` stickers, head-on gate-jam `STUCK_RECOVERY`, full 2-car 10-gate race with `race_summary.json`, `/race` server endpoints, localhost USB relay pass-through, and overtaking hold + speed boost).
  - `pytest tests/test_app.py -v` -> **`22 passed`** (including `USB Relay` transport decoupling & `2-Car Competition Mode` toggles).
- **Notes / Limits**:
  - Live physical 2-car race demo (`11.3`) remains ready once physical gates and the 2nd car are on hand.
