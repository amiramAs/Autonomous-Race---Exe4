# Project Roadmap & Tasks — Autonomous Race (I2SE Ex4 + Final Project)

This document tracks the full step-by-step execution plan aligned with the lecturer's specification, clearly separated into **Phase 1 (Core Ex4 Requirements)** and **Phase 2 (Final Project Extensions)**.

Every feature follows the lean 5-stage cycle defined in [`feature-workflow`](.agents/skills/feature-workflow/SKILL.md): **Plan -> Build -> Tests -> Docs -> Commit**.

---

## References & Guiding Constraints

- **Assignment Spec**: [Ex4: The Amazing Race](https://docs.google.com/document/d/14_jicoe6Cy0URttLHZS8wWPrPN0YX39p)
- **Sample FPV Videos**: [Drive Folder 1](https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k) | [Drive Folder 2](https://drive.google.com/drive/folders/1zMIV-rVv_wuREcIlwvaJFOS4YzLVBvpX?usp=sharing)
- **Physical Car Starter Repo**: [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master) (RTSP video + UDP heartbeat control)
- **Tech Stack**: Python 3, OpenCV, NumPy, `pytest`, lightweight Web UI (FastAPI/Flask). All docs & UI in English.
- **Effort Split (Lecturer Guidance)**: ~75% simulator, computer vision & testing strategy | ~25% physical RC car integration.
- **Phase 1 Scope Boundaries**: Single car on track, minimum pass = 1 full lap in < 1 minute without leaving the lane, goal = maximize laps/minute. **No encryption/cybersecurity** (toy scope — divide & conquer), **no human-in-the-loop**, **KISS**.

### Component Architecture (`src/`)

```text
core (Shared Contracts: Frame, LaneState, ControlCommand [speed -100..100], VideoSource, CarActuator)
  │
  ├── gates       (Phase 2 M7: 10-Gate Physical Spec, DICT_4X4_100 IDs, 1:1 A4 Printable Pack)
  ├── simulator   (Component 1 / M8: Phase 1 Tracks + Phase 2 2×2 m Neon Gate Arena & 3D Renderer)
  ├── autonomy    (Component 2 / M9: Phase 1 Lane CV + Pure Pursuit | Phase 2 ArUco solvePnP, 2D SLAM, Traffic Light, Gate Controller)
  ├── telemetry   (Component 3 / M9.5: Phase 1 & Phase 2 Neon/Stage-1 HUD Overlays, Minimap Sprites, MP4/CSV/gates_map Recorder)
  ├── car         (Component 4 / M6: WiFi FFmpeg RTSP Reader + ~20Hz Bidirectional UDP Heartbeat + Calibration & WiFi SSID Matching)
  ├── race        (Phase 2 M10–M11: 3-Process 2-Car Sim Server, /race Spectator Dashboard, Decoupled Car Clients & Launcher)
  └── app         (Component 5: Unified Web Control Center [Track & Gate Arena], /traffic-light Phone Page, PC WiFi / USB Relay Transport)

tools/            (Phase 2 M11.2: Zero-dependency Android Termux USB Pass-Through Relay via adb forward)
```

---

## Phase 1 — Core Ex4 Requirements (Single Car, Max Laps/Min)

### M0 — Repository Setup, SRS & Core Contracts *(To-Do #1, #2)*
- [x] **0.1** Update `README.md`: problem definition, scope boundaries (single car, no security, KISS), component overview, and quickstart structure.
- [x] **0.2** Write `docs/SRS.md`: functional & non-functional requirements, operating modes (sim, passive, real, web app), data contracts (`Frame`, `LaneState`, `ControlCommand(wheel, speed)`, CSV `<time, frame, wheel, speed>`), and acceptance metrics.
- [x] **0.3** Inspect sample FPV videos (stored locally in `data/`, gitignored): check resolution, FPS, camera angle, black road & dashed white line appearance, and motion blur / corrupted frame characteristics.
- [x] **0.4** Scaffold repository (`src/`, `tests/`, `configs/`, `docs/`) with core contracts in `src/core/` and baseline `pytest` setup.

### M1 — Simulator Technical Review & Implementation *(Component 1 | To-Do #3, #4 | Car Gate)*
- [x] **1.1** Technical review (`docs/simulator-review.md`): concise comparison of 3–4 FPV simulator options (lightweight custom Python simulator vs. existing platforms) evaluated on visual fidelity to real FPV videos, speed, and KISS usability.
- [x] **1.2** Track & RC car physics engine: swappable track configs with selectable surface themes (`dark_mat`, `pink_board`, `white_board`), RC kinematic/dynamic model (`wheel`, `speed`, no reverse needed, inertia & command latency).
- [x] **1.3** FPV camera renderer, Ground Truth API & manual driving: camera pose/FOV tuned to match sample FPV videos + per-frame Ground Truth (lateral offset, heading error, speed, off-track flag, lap counter) + interactive manual keyboard driving mode (`WASD`/arrows).
- [x] **1.4** Optional realism perturbations & headless fast mode: configurable blur/lighting/dropped frames for robustness testing + headless fast-forward mode for parameter tuning/training and automated tests.

### M2 — Overlay, Recording & Passive Runner *(Component 3 | To-Do #6, part of #9 | Car Gate)*
- [x] **2.1** Real-time Overlay renderer: draw detected lane centerline (yellow), `Wheel` % indicator (e.g., 50% straight, 55% slightly right), `Speed` % gauge, FPS, and frame-quality badge.
- [x] **2.2** Standardized race recorder: save `original.mp4`, `overlay.mp4`, and `commands.csv` (`<time, frame, wheel, speed>`) synchronized to the original video frame rate.
- [x] **2.3** Passive Video Runner: run perception + control + overlay/recorder over real FPV video files (open-loop, no actuator) and print a summary report (FPS, rejected-frame %, command smoothness).

### M3 — Autonomous Driving Algorithm: Perception + Control *(Component 2 | To-Do #5, #7)*
- [x] **3.1** Frame Quality Gate: lightweight detector inside `perception` to reject black/corrupted or severely blurred frames and trigger safe control hold/decay.
- [x] **3.2** Vision / Lane Perception: detect both dashed centerline and solid left/right borders via surface-agnostic contrast (works on `dark_mat`, `pink_board`, and `white_board`) and display borders in Overlay.
- [x] **3.3** Control Loop: Pure Pursuit steering + curvature-adaptive dynamic speed control maximizing laps/min with zero off-track events.
- [x] **3.4** Training & Benchmark Suite: repeatable benchmark across all 3 simulator tracks × 3 themes and real FPV videos (`py -m src.autonomy.benchmark`).

### Preliminary Gate — Unlock Physical RC Car
- [x] **G1** Live real-time demo of Overlay (yellow centerline + cyan borders + `wheel` & `speed` %) on lecturer's real FPV videos (`py -m src.telemetry.passive`).
- [x] **G2** Full autonomous lap demo on the realistic FPV simulator without leaving the lane (`py -m src.autonomy.demo_sim`).

### M4 — Physical Car Driver, KISS Web App & Post-Calibration Optimization *(Components 4 & 5 | Guidelines #4–5, Req #2, To-Do #7)*
- [x] **4.1** Physical RC car adapter (`src/car/`): low-latency FFmpeg RTSP reader (with OpenCV fallback, no buffer lag) + ~20Hz UDP heartbeat control sender (based on `naomital/my-car-control`) + automatic fail-safe stop on exit/disconnect.
- [x] **4.2** Sim-to-Real calibration & simulator physics alignment: per-car steering trim, deadzone, throttle scaling, `weak_in_turns` corner boost, and WiFi SSID auto-matching (`configs/car_calibration.yaml`, `configs/cars/*.yaml`, `src/car/wifi.py`) + latency/system-ID tools (`src/car/calibrate.py`, `src/car/measure_delay.py`, `src/car/characterize.py`) + `CarPhysicsConfig` & strict `13 cm` (`>1` wheel) simulator aligned to Benaya's lab car (`0.85 m/s`, `21.5°`, `240 ms`).
- [x] **4.3** Unified KISS Web Control Center (`src/app/`, PC & Smartphone): single zero-CDN browser dashboard unifying Simulator, Real Car, and Recording modes with Start / Stop / Emergency Stop, Autonomous/Manual switching + touch D-pad, live Overlay on/off toggle, Simulator track/theme/delay selectors, live steering & throttle calibration + WiFi auto-match, video playback picker, and synchronized race recording (`original.mp4`, `overlay.mp4`, `commands.csv`).
- [x] **4.4** Automatic controller optimization (post-real-car calibration): automated parameter optimizer (`src/autonomy/optimize.py`) and multi-car delay-compensated Pure Pursuit (Smith Predictor + border guard) tuning saved in `configs/controller.yaml` and verified across multiple physical lab cars.
- [x] **4.5** Overhead Webcam Live Preview & Synchronized Recording (`src/telemetry/webcam_source.py`, `src/app/`): browser-controlled USB webcam `VideoSource` with Windows DirectShow device-name discovery, compact side-by-side live preview pane, synchronized raw `overhead.mp4` recording alongside car artifacts, and automatic synced overhead replay in Recording mode (Phase 2 F1 ready).

### M5 — Testing Strategy, Races, Class Demo & Summary *(To-Do #8, #9, #10, #11)*
- [x] **5.1** Testing strategy & automated suite (`docs/testing-strategy.md` + `tests/`): `112` automated `pytest` tests across 8 modules covering unit contracts, multi-track sim regressions, bad-frame/glare injection, UDP/RTSP fail-safes, and automated FPS/latency budgets (`tests/test_performance.py`).
- [x] **5.2** Recorded race sessions: `274` complete synchronized triplets (`original.mp4`, `overlay.mp4`, `commands.csv`, plus `113` with synced `overhead.mp4`) captured across simulator and physical track runs.
- [x] **5.3** Live recorded class/TA demo: completed autonomous full lap in `< 1 minute` without leaving the lane on the live track.
- [x] **5.4** Results & conclusion (`docs/results.md` + final `README.md` update): full 9-iteration evolution log, benchmark summary, physical fleet characterization, Sim-to-Real gap analysis, and takeaways.

---

## Phase 2 — Final Project: Sequential ArUco Gate Racing & 2-Car Competition

> Built on `part2/gate-racing` on top of Phase 1 (`v1.0-part1`) core contracts (`src/core`, `src/car`, `src/telemetry`, `src/app`) without breaking Phase 1 lane-racing mode.
>
> **Arena & Format**: 10 numbered miniature racing gates with unique double-sided **ArUco** markers placed sequentially in a `2×2 m` arena (Gate 1 with smartphone traffic light, Gate 10 with checkered finish flags), progressing from **Single-Car (Phase 2A)** to **2-Car Head-to-Head Competition (Phase 2B)**.

---

### Phase 2A — Single-Car 10-Gate ArUco Racing (Sim + Physical Car)

#### M6 — Reverse Driving & Control Contract Extension
- [x] **6.1** Extend `ControlCommand.speed` to `[-100, 100]` (`src/core/models.py`), add reverse kinematics to `src/simulator/physics.py`, and add reverse throttle byte mapping (`< 0x80`, `throttle_min_reverse` / `throttle_max_reverse`) in `src/car/protocol.py` and `src/car/calibration.py`.
- [x] **6.2** Enable reverse driving (`S`/`Down` & touch D-pad) in manual simulator driving, the Unified Web Control Center (`src/app/`), and live car calibration (`src/car/calibrate.py`), with unit and physics tests.

#### M7 — Physical Gate Standard & Printable ArUco Generator
- [x] **7.1** Define the 10-gate physical & marker spec (`configs/gate_spec.yaml`, `src/gates/spec.py`): `2×2 m` arena, compact `170×100 mm` inner opening (`238×138 mm` outer arch fitting 1:1 on A4 Landscape, `34 mm` pillars, `38 mm` lintel, `24 mm` chamfer, `3 mm` material thickness, `70×32 mm` slot-fit feet), `DICT_4X4_100` unique IDs (`5` per gate: `3` front L/TOP/R + `2` back pillars L/R = IDs `0..49`, plus reserved IDs `60` traffic-light anchor & `70/71` rival cars), Gate 1 traffic-light mount, and Gate 10 checkered finish flags.
- [x] **7.2** Build a 1:1 physical-scale A4 printable ArUco marker & gate cutout template generator (`src/gates/printable.py`, 7 PNG sheets + combined `gate_print_pack_A4.pdf` with 100 mm scale verification ruler) verified by automated OpenCV `ArucoDetector` tests (`tests/test_gates.py`).

#### M8 — 2×2 m Gate-Arena FPV Simulator
- [x] **8.1** Gate-arena world & random sequential layout generator (`src/simulator/gate_arena.py`): randomly place 10 gates in `2×2 m` (inside a `4×4 m` indoor room with rigid props outside `2.5×2.5 m`) supporting `standard` (guaranteed FOV visibility & turn-radius drivability) and `hard` (tight blind turns) difficulties, with zero physical gate overlaps.
- [x] **8.2** 3D FPV gate renderer & Ground Truth API (`src/simulator/gate_renderer.py`, `src/simulator/gate_env.py`, `src/simulator/manual_gates.py`): circular glowing neon portals in a cyberpunk racing arena with real scannable double-sided `DICT_4X4_100` ArUco markers, checkered finish flags on Gate 10, virtual Gate 1 smartphone traffic light (Red/Yellow/Green + top `#60`), `3` floor themes (`lab_tiles`, `dark_parquet`, `white_surface`), `3` realism profiles (`clean`, `realistic`, `stress`), speed-scaled camera jitter, ghost gate pillars vs. rigid walls/props, and `GateGroundTruth` (target gate, pass events, split times, false start, collisions).

#### M9 — Gate Perception, Live 2D Mapping, Traffic Light, Active-Search Autonomy & Neon/Stage-1 HUD Overlay
- [x] **9.1** ArUco gate perception module (`src/autonomy/gate_perception.py`): real-time `cv2.aruco` detection + upright-disambiguated multi-marker `solvePnP` 3D pose estimation (`88°` HFOV default or optional `configs/camera_calibration.yaml`), 2D/3D hallucination & single-marker yaw stabilization guards, front-vs-back disambiguation, and sequential target gate tracking (`1 -> 10`).
- [x] **9.2** Live 2D arena & gate mapping (`src/autonomy/gate_mapper.py` — ArUco Landmark SLAM): fuse delay-aware kinematic odometry (with real-car deadband/stall pause and full `360°` turn preservation) with multi-frame confirmed `solvePnP` updates, covisibility anchoring, passed-gate locking, live rival car 2D projection, and `gates_map.csv` export.
- [x] **9.3** Traffic light module (`src/app/static/traffic_light.html`, `src/autonomy/gate_perception.py`): standalone offline-capable smartphone `/traffic-light` page (embedded SVG `#60` fallback, `CAM GRAY` `#c0c0c0` anti-bloom mode, random `2–8 s` Red + `1 s` Orange countdown, Wake Lock & clean fullscreen mode) + hue-gated affine `#60` lamp detector with anti-bloom gamma fallback & 3-frame green debounce (works identically on virtual simulator light and physical phone).
- [x] **9.4** Gate-navigation & map-assisted active-search controller (`src/autonomy/gate_controller.py`): `WAIT_GREEN -> APPROACH_GATE -> COMMIT_PASS -> SEARCH_REVERSE -> STUCK_RECOVERY -> FINISH`; forward-biased Smith-predicted alignment preferring tight forward turns over reverse, continuous clear-of-FOV `COMMIT_PASS` + tight-curve close-exit & next-gate recovery confirmation, anti-vertigo map-assisted reverse search, and Web Control Center `Wait for Traffic Light (#60)` toggle.
- [x] **9.5** Stage-1 PC racing-game & neon AR overlay (`src/telemetry/gate_overlay.py`): translucent neon portal aura (`1 cm` downward offset matching physical sticker height), animated inward chevrons, holographic gate header banner, curved neon racing guidance beam + rotating target reticle, green gate-pass screen flash (`+GATE k/10 ✓`) & persistent `FINISH` banner, split timers, gate progress strip, and realistic sprite-based live 2D SLAM minimap (`src/telemetry/assets/*.png` + live rival car sprite).
- [ ] **9.6** Phase 2A verification & live physical demo: automated simulator benchmark across randomized `standard`/`hard` 10-gate layouts (`src/autonomy/gate_benchmark.py`, 10/10 completion + SLAM accuracy verified) + live physical car run through the 10 built cardboard gates with smartphone traffic light.

---

### Phase 2B — Two-Car Head-to-Head Competition

#### M10 — Multi-Process 2-Car Simulator Architecture
- [x] **10.1** Standalone simulator server process (`src/race/sim_world.py`, `src/race/sim_server.py`, `src/race/static/race.html`): lock-free HTTP read/write server managing 2 independent cars in the shared `2×2 m` gate arena (rigid car-to-car & wall/prop collision physics, realistic 3D yellow/red mini-SUV + matte-black FPV roof camera pod + antenna rendering, independent per-car FPV endpoints, live `/race` 3-column spectator dashboard, shared race timer, auto-stop on Gate 10 finish with instant restart, scoreboard & `race_summary.json`).
- [x] **10.2** Decoupled autonomous car client processes (`src/race/car_client.py`, `src/race/launch.py`): run 2 completely separate autonomous OS processes with persistent keep-alive HTTP connecting only to their own FPV stream and command endpoint (zero inter-car communication), with per-car independent recording (`original.mp4`, `overlay.mp4`, `commands.csv`, `gates_map.csv`), auto-exit on finish, and 1-command 3-process launcher.

#### M11 — Gate-Blockage Recovery & Physical 2-Car Networking
- [x] **11.1** Collision & gate-blockage recovery (`src/autonomy/gate_perception.py`, `src/autonomy/gate_controller.py`, `src/telemetry/gate_overlay.py`): hybrid rival detection (bonus ArUco `#70/#71` + markerless dark-pod & colored-SUV visual detector with wood-floor rejection), rival 2D projection on live SLAM minimap, proactive overtaking (`5.2 cm` side-by-side lane inside the `17 cm` gate opening + `13.2 cm` passing swing with `0.45 s` lane hold & `1.16×` speed boost in open arena), and frame-motion + marker-stagnation stuck detection triggering asymmetric `STUCK_RECOVERY` with randomized backoff (`0.38–0.82 s`).
- [x] **11.2** Dual physical car execution setup (`src/race/car_client.py`, `src/app/`, `configs/car2_usb_relay.yaml`, `tools/android_car_relay.py`, `tools/start_android_relay.ps1`): supports running 2 real RC cars on separate WiFi APs (both at `172.16.11.1`) via either 2 PCs (`--car-ip`/`--rtsp-url`/`--udp-port`) or the zero-dependency Android Termux USB pass-through relay (`adb forward` for RTSP over TCP + UDP bridge without IP subnet conflicts), plus Web Control Center `2-Car Competition Mode` toggle (`Car 1 / Car 2`) and decoupled `PC WiFi` / `USB Relay` transport selector.
- [ ] **11.3** Phase 2B verification & live competition demo: automated 2-car collision, hybrid rival detection, overtaking hold/boost, deadlock-breaking, `/race` API, localhost USB relay & full 2-car race tests passing (`tests/test_race_competition.py`) + live physical 2-car race demo (pending physical gates & 2nd car).

---

### Phase 2C — Optional Future Extension *(Deferred / Low Priority)*

#### M12 — Two-Car Race on Phase 1 Lane Track
- [ ] **12.1** *(Optional)* Adapt the multi-process 2-car simulator and overtaking/recovery behavior to race on the existing Phase 1 lane tracks (`c_circuit`, `lab_c_sharp`, `gp_serpentine`).
