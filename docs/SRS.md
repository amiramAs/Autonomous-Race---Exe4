# Software Requirements Specification (SRS)
## Autonomous Race: Real-Time Autonomous Control of a Mini FPV RC Car

**Version:** 1.0  
**Course:** I2SE — Exercise 4 (The Amazing Race) + Final Project Foundation  
**Primary Stack:** Python 3, OpenCV, NumPy, FastAPI, `pytest`  
**Documentation & UI Language:** English

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional, non-functional, interface, and verification requirements for an autonomous driving framework controlling a mini WiFi FPV RC car on a closed race track. It serves as the authoritative baseline for **Phase 1 (Core Ex4 Assignment)** and establishes clean extension seams for **Phase 2 (Final Project Extensions)**.

### 1.2 Problem Statement
Given a real-time first-person-view (FPV) video stream from a mini RC car driving on a dark road marked with a dashed white centerline, compute real-time steering (`wheel`) and throttle (`speed`) commands autonomously (no human in the loop) to maximize the number of laps completed in **1 minute** without leaving the lane.

### 1.3 Scope Boundaries
- **In Scope (Phase 1 — Core Ex4):**
  - Single autonomous RC car on a track (no other cars, obstacles, traffic lights, or pedestrians).
  - Realistic FPV simulator matching sample RC car footage (~75% of engineering focus).
  - Passive open-loop evaluation mode on real recorded FPV videos.
  - Real-time perception (road/centerline detection + bad-frame rejection) and control loop.
  - Real-time visual overlay and synchronized race recording (`original.mp4`, `overlay.mp4`, `commands.csv`).
  - Physical WiFi RC car control adapter (RTSP video + UDP heartbeat) with per-car calibration.
  - Simple smartphone-friendly web interface (KISS) accessible to non-CS students.
- **Planned Extensions (Phase 2 — Post-Ex4 Final Project):**
  - `F1`: Overhead camera control (operating without the onboard FPV camera).
  - `F2`: Traffic lights (smartphone web app or Arduino), traffic signs, and crosswalks.
  - `F3`: Static obstacle and dynamic vehicle avoidance/overtaking.
- **Explicitly Out of Scope:**
  - Network encryption, authentication, or MITM/cybersecurity hardening on the RC car WiFi link.
  - Manual human-in-the-loop steering during timed autonomous runs (emergency stop is allowed).
  - Reverse driving during normal racing (forward throttle `0–100%` is sufficient).

### 1.4 Definitions & Units
| Term | Definition |
| --- | --- |
| **FPV** | First-Person View video from the roof-mounted WiFi camera on the RC car. |
| **Wheel (%)** | Normalized steering command in `[0.0, 100.0]`: `0.0` = full left, `50.0` = straight forward, `100.0` = full right (e.g., `55.0` = slightly right). |
| **Speed (%)** | Normalized forward throttle command in `[0.0, 100.0]`: `0.0` = full stop, `100.0` = maximum forward speed. |
| **Passive Mode** | Open-loop execution on a pre-recorded FPV video: perception, control, overlay, and CSV recording run without commanding any physical or simulated car. |
| **Ground Truth (GT)** | Exact vehicle/lane state exposed by the simulator (lateral offset, heading error, speed, off-track status, lap count) for training and benchmarking. |

---

## 2. System Overview & Operating Modes

The system consists of five decoupled components connected by shared contracts in `src/core/`:

```text
┌───────────────────┐     Frame     ┌──────────────────────────────┐   ControlCommand
│   VideoSource     │──────────────►│     autonomy (Component 2)   │──────────┬───────►┌────────────────┐
│ - Simulator (C1)  │               │  perception ──► control      │          │        │  CarActuator   │
│ - MP4 File        │               │  (LaneState)                 │          │        │ - Sim Physics  │
│ - Car RTSP (C4)   │               └──────────────┬───────────────┘          │        │ - Passive NoOp │
│ - Overhead (F1)   │                              │ LaneState                │        │ - Car UDP (C4) │
└───────────────────┘                              ▼                          ▼        └────────────────┘
                                    ┌──────────────────────────────────────────┐
                                    │       telemetry (Component 3)            │
                                    │  Overlay Renderer + Video/CSV Recorder   │
                                    └──────────────────────┬───────────────────┘
                                                           │ Live Stream + Status
                                                           ▼
                                    ┌──────────────────────────────────────────┐
                                    │   app (Component 5: Runner + Web UI)     │
                                    └──────────────────────────────────────────┘
```

### Supported Operating Modes
1. **Simulator Mode (`sim`)**: Closed-loop autonomous driving inside the FPV simulator, with optional headless fast-forward mode for training/tuning and regression tests.
2. **Passive Video Mode (`passive`)**: Open-loop processing of real FPV video files to verify centerline detection, bad-frame rejection, overlay rendering, and CSV output prior to physical testing.
3. **Real Car Mode (`real`)**: Closed-loop live control of the WiFi FPV RC car over RTSP (video) and UDP (commands).
4. **Web App Mode (`web`)**: Browser/smartphone UI wrapping the above modes with Start, Stop, Emergency Stop, mode selection, and live annotated video stream.

---

## 3. Functional Requirements (Phase 1 — Core Ex4)

### 3.1 Simulator (`src/simulator/`)
- **FR-SIM-01 (Swappable Tracks & Visual Surface Themes)**: The simulator shall load configurable closed-loop track layouts (straightaways, gentle curves, sharp turns) and support selectable visual surface themes matching real-world test setups:
  - `dark_mat`: dark charcoal road with dashed white centerline, solid white borders, curbs, and mat decor.
  - `pink_board`: light pink flat board with black solid borders and a black dashed centerline.
  - `white_board`: light white flat board/paper with black solid borders and a black dashed centerline.
- **FR-SIM-02 (RC Car Physics)**: The simulator shall model forward motion and steering from `ControlCommand(wheel, speed)` including inertia, turning radius limits, and configurable command latency. No reverse gear is required.
- **FR-SIM-03 (Realistic FPV Rendering)**: The simulator shall render synthetic FPV frames closely matching the camera height, pitch, field of view, and visual appearance of the real RC car sample videos (16:9 aspect ratio, horizon ~50–55% height, indoor backdrop).
- **FR-SIM-04 (Ground Truth & Lap Judging)**: On every step, the simulator shall provide exact `GroundTruth` (lateral distance from centerline, heading angle error, linear speed, `is_off_track` flag, completed `lap_count`, and elapsed race time).
- **FR-SIM-05 (Perturbations & Headless Mode)**: The simulator shall support optional realism perturbations (motion blur, black/dropped frames, lighting variation) for robustness testing and a fast headless execution mode for automated tests and parameter tuning.
- **FR-SIM-06 (Interactive Manual Driving Mode)**: The simulator interface shall support manual keyboard driving (in addition to autonomous controller execution) — e.g., steer left/right, adjust throttle, center steering, stop, and reset — allowing users to test car physics, explore tracks, and record synthetic test videos. Timed autonomous race benchmarks remain strictly autonomous (no human in the loop).

### 3.2 Perception & Frame Quality (`src/autonomy/perception`)
- **FR-PER-01 (Bad-Frame Rejection)**: Before lane estimation, perception shall detect unusable frames (e.g., all-black/corrupted frames or extreme blur) and mark `LaneState.is_valid = False` with a rejection reason.
- **FR-PER-02 (Lane Centerline Detection)**: Given a valid FPV frame, perception shall detect the lane and dashed centerline across supported track surface styles (dark road with white dashed line, and light pink/white board with black dashed line) and output a structured `LaneState` containing normalized lateral offset, heading/curvature estimate, centerline image points (for overlay), and confidence score.
- **FR-PER-03 (Optional Ego-Speed Estimation)**: The perception contract shall allow an optional estimated speed field (`estimated_speed`) for future speed-adaptive control.

### 3.3 Control Loop (`src/autonomy/control`)
- **FR-CTL-01 (Real-Time Control)**: Given `LaneState`, the controller shall compute `ControlCommand(wheel, speed)` clamped strictly within `wheel in [0.0, 100.0]` and `speed in [0.0, 100.0]`.
- **FR-CTL-02 (Invalid-Frame Handling)**: When `LaneState.is_valid` is `False`, the controller shall reject the bad measurement and execute a safe fallback policy (e.g., hold smoothed steering and reduce speed; stop safely after consecutive invalid frames) rather than issuing erratic commands.
- **FR-CTL-03 (Environment Agnosticism)**: The exact same perception and control classes shall run across `sim`, `passive`, and `real` modes without code changes.

### 3.4 Overlay & Race Recording (`src/telemetry/`)
- **FR-OVL-01 (Real-Time Overlay)**: For every processed frame, the overlay renderer shall draw:
  - Detected lane centerline (yellow), solid left/right borders (cyan), translucent lane fill with border safety-margin bands, and Pure Pursuit lookahead target reticle.
  - Steering indicator (`Wheel: XX.X%`) with a visual racing gauge (50% center, >50% right, <50% left).
  - Throttle indicator (`Speed: XX.X%`).
  - Live FPS, frame validity status (`OK` / `REJECTED`), and (in real-car mode) active car preset name & WiFi SSID last-4 badge.
- **FR-OVL-02 (Mandatory Race Recording Triplet + Optional Overhead)**: Whenever recording is enabled (in `sim`, `passive`/`recording`, or `real` mode), the recorder shall output three synchronized artifacts in a run folder:
  1. `original.mp4` — raw input frames at the source frame rate.
  2. `overlay.mp4` — annotated frames at the source frame rate.
  3. `commands.csv` — CSV file with exact header `time,frame,wheel,speed` logged at the original video frame rate (1 row per frame).
  4. *(Optional)* `overhead.mp4` — raw overhead USB webcam video frame-synchronized 1:1 with the triplet when overhead capture is enabled.
- **FR-OVL-03 (Passive Mode Summary)**: After running on a recorded video, passive mode shall print/save a concise summary (total frames, rejected frames %, average FPS, mean/std of wheel and speed).

### 3.5 Physical RC Car Adapter (`src/car/`)
- **FR-CAR-01 (Low-Latency RTSP Video)**: The car adapter shall read the RTSP video stream (`rtsp://<car_ip>/live/ch00_1` by default) in a low-latency background thread (direct FFmpeg pipe with OpenCV fallback) that always exposes the *latest* frame so buffer lag never accumulates.
- **FR-CAR-02 (UDP Heartbeat Control)**: The car adapter shall transmit steering and throttle commands as UDP packets at a steady heartbeat rate (~20 Hz), compatible with the reference protocol in `naomital/my-car-control`.
- **FR-CAR-03 (Calibration, WiFi Matching & Fail-Safe Stop)**: Steering trim/limits/inversion, throttle deadzone/cap/scaling, `weak_in_turns` corner boost, and `wifi_ssid` shall be configurable via YAML (`configs/car_calibration.yaml` and per-car presets in `configs/cars/*.yaml`, auto-matched by connected WiFi SSID). On shutdown, crash, Ctrl+C, or stream timeout, the adapter shall immediately send a neutral stop packet (`wheel=50, speed=0`).

### 3.6 KISS Web Application (`src/app/`)
- **FR-APP-01 (Mobile-Friendly Interface)**: The web app shall run locally on the host PC with zero external CDN dependencies and render cleanly in any smartphone or desktop browser on the same network.
- **FR-APP-02 (Core Controls)**: The UI shall provide large, intuitive controls for **Start**, **Stop**, **Reset**, **Emergency Stop**, **Source Mode** (`sim` / `real` / `recording`), **Drive Mode** (`autonomous` / `manual`), **Overlay Toggle**, **Recording Toggle**, live **Car Calibration & WiFi Auto-Detect**, and optional **Overhead Webcam** preview/recording.
- **FR-APP-03 (Live Feedback)**: The UI shall display the live overlay video feed (with optional side-by-side overhead webcam pane) alongside key status metrics (mode, FPS, wheel %, speed %, lateral offset, E2E delay, lap count/timer in sim).

---

## 4. Non-Functional Requirements

| ID | Category | Requirement |
| --- | --- | --- |
| **NFR-01** | Performance | End-to-end perception + control + overlay shall process frames at **>= 20 FPS** (target >= 30 FPS, `< 50 ms/frame`) on a standard student laptop CPU. |
| **NFR-02** | Transferability | Switching between simulator, passive video, and physical RC car shall require only configuration/adapter selection, with zero changes to core algorithm logic. |
| **NFR-03** | Reliability | Corrupted/black/blurry frames, dropped RTSP packets, or empty frames shall never raise unhandled exceptions or cause sudden steering spikes. |
| **NFR-04** | Usability (KISS) | Setup and execution shall be simple enough for non-CS students (clear `README.md`, minimal dependencies, one-command start). |
| **NFR-05** | Testability | Every core module shall have automated `pytest` unit/integration tests runnable offline without physical RC car hardware. |
| **NFR-06** | Security Scope | No TLS, packet encryption, or authentication is required on the RC WiFi link. |

---

## 5. Core Data Contracts (`src/core/`)

All inter-component communication uses typed Python dataclasses defined in `src/core/models.py` and abstract base classes in `src/core/interfaces.py`:

| Contract | Key Fields / Methods | Notes |
| --- | --- | --- |
| `Frame` | `image: np.ndarray` (BGR), `frame_id: int`, `timestamp: float`, `fps: float` | Immutable per-frame wrapper |
| `LaneState` | `is_valid: bool`, `lateral_offset: float` (`[-1.0, 1.0]`), `heading_error: float` (rad), `centerline_points`, `left_border_points`, `right_border_points`, `lane_left_edge_points`, `lane_right_edge_points` (`list[tuple[int, int]]`), `lookahead_point: tuple[int, int] \| None`, `curvature: float`, `lookahead_offset: float \| None`, `confidence: float` (`[0.0, 1.0]`), `rejection_reason: str \| None`, `estimated_speed: float \| None` | Produced by `perception` |
| `ControlCommand` | `wheel: float` (`[0.0, 100.0]`), `speed: float` (`[0.0, 100.0]`) | Auto-clamped on creation; `50.0` = straight |
| `GroundTruth` | `x: float`, `y: float`, `heading: float`, `speed: float`, `lateral_offset: float`, `is_off_track: bool`, `lap_count: int`, `elapsed_time: float` | Exposed only by simulator |
| `VideoSource` | `open()`, `read() -> Frame \| None`, `close()`, `fps -> float` | Implemented by Sim, MP4, RTSP, Overhead |
| `CarActuator` | `connect()`, `send(cmd: ControlCommand)`, `stop()`, `close()` | Implemented by Sim, Passive No-Op, Real Car |
| `Perception` | `process(frame: Frame) -> LaneState` | Swappable (FPV CV vs. Overhead CV) |
| `Controller` | `compute(state: LaneState, dt: float) -> ControlCommand`, `reset()` | Environment-agnostic control loop |

### CSV Log Schema (`commands.csv`)
```csv
time,frame,wheel,speed
0.000,0,50.0,45.0
0.033,1,54.5,45.0
```
- `time`: Seconds elapsed since recording start (float, 3 decimal places).
- `frame`: Zero-indexed frame counter matching `original.mp4` and `overlay.mp4`.
- `wheel`: Steering percentage `[0.0, 100.0]`.
- `speed`: Throttle percentage `[0.0, 100.0]`.

---

## 6. Verification & Acceptance Criteria

### 6.1 Preliminary Gate (Required to Receive Physical RC Car)
1. **Real-Time Passive Overlay**: Demonstrate live centerline marking (yellow) and `wheel` / `speed` % overlay on the lecturer's sample FPV videos.
2. **Realistic Simulation Demo**: Demonstrate autonomous driving completing full laps without leaving the lane in an FPV simulator closely resembling the real car footage.

### 6.2 Final Ex4 Acceptance Criteria
1. Autonomous system completes **>= 1 full lap in < 60 seconds** without leaving the lane on the live demo track (goal: maximize laps/min).
2. Zero human steering/throttle intervention during the timed run.
3. Recorded race outputs include `original.mp4`, `overlay.mp4`, and `commands.csv` aligned to the source FPS.
4. Automated `pytest` suite passes cleanly; testing strategy and final benchmark results are documented.

---

## 7. Phase 2 Extension Seams (Final Project)

Phase 2 features are intentionally excluded from Phase 1 milestones but supported structurally by `src/core/`:
- **F1 (Overhead Camera Control)**: Plugs in a new `OverheadVideoSource` + `OverheadPerception` returning the same `LaneState` (or top-down pose), reusing `Controller`, `telemetry`, and `car` unchanged.
- **F2 (Traffic Lights, Signs & Crosswalks)**: Extends perception output with optional `TrafficSignalState` / sign detections and inserts a lightweight `BehaviorPlanner` between `perception` and `control` to modulate target speed/stops.
- **F3 (Obstacle & Vehicle Avoidance/Overtaking)**: Adds obstacle detections to perception and a `LocalAvoidancePlanner` that offsets target lane position or triggers emergency braking before `control`.
