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
core (Shared Contracts: Frame, LaneState, ControlCommand, VideoSource, CarActuator)
  │
  ├── simulator   (Component 1: Track, Car Physics, FPV Renderer, Ground Truth, Fast Mode)
  ├── autonomy    (Component 2: perception [Frame Gate + Lane CV] -> control [Wheel & Speed])
  ├── telemetry   (Component 3: Real-time Overlay + Original/Overlay Video + CSV Recorder)
  ├── car         (Component 4: WiFi RTSP Latest-Frame Reader + UDP Heartbeat + Calibration)
  └── app         (Component 5: Mode Orchestrator [sim/passive/real] + KISS Smartphone Web UI)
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
- [x] **4.1** Physical RC car adapter (`src/car/`): threaded latest-frame RTSP reader (no buffer lag) + ~20Hz UDP heartbeat control sender (based on `naomital/my-car-control`) + automatic fail-safe stop on exit/disconnect.
- [ ] **4.2** Sim-to-Real calibration & simulator physics alignment: per-car steering trim, deadzone, and throttle scaling in YAML/JSON + measure real RC car max speed, turning radius, and command latency to align `CarPhysicsConfig` with the physical car.
- [ ] **4.3** KISS Smartphone Web App (`src/app/`): mobile-friendly web UI showing live video + overlay, Start / Stop / Emergency Stop buttons, mode selector (`sim` / `passive` / `real`), and basic telemetry for non-CS students.
- [ ] **4.4** Automatic controller optimization (post-real-car calibration): run automated parameter optimization on the reality-calibrated simulator (across all tracks with latency/noise and lateral safety margins) to maximize laps/minute, save tuned controller config, and verify measurable lap-time gain on the physical car.
- [x] **4.5** Unified Web Control Center GUI (`src/app/`): single browser-based dashboard (PC & smartphone) unifying Simulator, Real Car, and Recording modes with Autonomous/Manual switching, live Overlay on/off toggle, Simulator track & theme selectors, video playback picker, and race recording (`original.mp4`, `overlay.mp4`, `commands.csv`).
- [x] **4.6** Overhead Webcam Live Preview & Synchronized Recording (`src/telemetry/webcam_source.py`, `src/app/`): browser-controlled USB webcam `VideoSource` with live preview, synchronized raw `overhead.mp4` recording alongside car artifacts, and automatic synced overhead replay in Recording mode (Phase 2 F1 ready).

### M5 — Testing Strategy, Races, Class Demo & Summary *(To-Do #8, #9, #10, #11)*
- [ ] **5.1** Testing strategy & automated suite (`docs/testing-strategy.md` + `tests/`): unit tests, multi-track sim regressions, bad-frame injection tests, and FPS/latency checks.
- [ ] **5.2** Recorded race sessions: run simulator and physical track races saving all three required artifacts (`original.mp4`, `overlay.mp4`, `commands.csv`).
- [ ] **5.3** Live recorded class/TA demo: complete at least 1 full lap in < 1 minute without leaving the lane, and push for maximum laps/minute.
- [ ] **5.4** Results & conclusion (`docs/results.md` + final `README.md` update): benchmark summary, Sim-to-Real gap analysis, and takeaways.

---

## Phase 2 — Final Project Extensions

> Built as modular layers on top of Phase 1 contracts without breaking core Ex4 racing mode.

### F1 — Overhead Camera Control (Without Onboard FPV Camera)
- [ ] **F1.1** Overhead camera calibration & perspective homography (Bird's-Eye View of the track).
- [ ] **F1.2** Top-down vehicle pose detection (`x, y, heading` via marker/ArUco or color/shape) and track centerline extraction.
- [ ] **F1.3** Overhead camera view in simulator + `OverheadPerception` plugging into the existing `ControlCommand` & `CarActuator` pipeline.
- [ ] **F1.4** Overhead-mode Overlay and end-to-end tests in simulator and on the physical track.

### F2 — Traffic Lights (Phone App or Arduino), Traffic Signs & Crosswalks
- [ ] **F2.1** Controllable physical/virtual traffic light (phone web app or Arduino) + simulator support for traffic lights, signs (Stop / Slow / Speed Limit), and crosswalks.
- [ ] **F2.2** Real-time visual detection module for traffic lights (Red/Yellow/Green), traffic signs, and crosswalks.
- [ ] **F2.3** Traffic-Rules Behavior Planner layered above base controller: smooth stop at stop line/crosswalk, slow down on yellow/sign, resume on green.
- [ ] **F2.4** Scenario tests in simulator and physical track (sudden red light, crosswalk + sign combinations).

### F3 — Obstacle & Other-Vehicle Avoidance and Overtaking
- [ ] **F3.1** Add static obstacles and dynamic NPC vehicles to the simulator.
- [ ] **F3.2** Obstacle & vehicle detection with free-space / distance estimation (from FPV and/or overhead camera).
- [ ] **F3.3** Local Avoidance & Overtaking Planner: safe lane-offset overtaking maneuver, smooth return to lane, and emergency brake when blocked.
- [ ] **F3.4** Edge-case tests in simulator and physical track (obstacle on curve, slow car ahead, full blockage).
