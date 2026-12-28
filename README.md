# Autonomous Race — Real-Time Autonomous FPV RC Car (I2SE Ex4)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Low--Latency%20RTSP-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![Tests](https://img.shields.io/badge/pytest-110%20tests-2EA043?logo=pytest&logoColor=white)](docs/testing-strategy.md)
[![YouTube Demo](https://img.shields.io/badge/YouTube-Live%20Demo-FF0000?logo=youtube&logoColor=white)](https://youtu.be/weOO9RUt2Ro)

An end-to-end autonomous driving framework for a [mini WiFi FPV RC car](https://www.aliexpress.com/item/1005009086580696.html). Given a live video feed, the system detects the track centerline and lane borders in real time and autonomously controls steering and throttle to complete as many laps as possible in 1 minute without leaving the lane — with zero human in the loop.

---

## Demo & Visual Showcase

### Live Physical Car Demo (YouTube)
[![Autonomous Race Demo](docs/images/youtube-demo-thumb.jpg)](https://youtu.be/weOO9RUt2Ro)

*Click the thumbnail above to watch the live autonomous driving demo on YouTube: [https://youtu.be/weOO9RUt2Ro](https://youtu.be/weOO9RUt2Ro)*

### Autonomous FPV Simulator in Action
![Autonomous FPV Simulator Demo](docs/images/sim-autonomous-demo.gif)

*Autonomous closed-loop lap in the 1:1 physical-scale FPV simulator (`c_circuit` / `dark_mat`) with real-time racing HUD and top-down minimap.*

### Unified Web Control Center (PC & Smartphone)
![FPV Simulator and Unified Web Control Center](docs/images/simulator-dashboard.jpg)

*Single zero-CDN Web dashboard unifying **Simulator**, **Real Car**, and **Recording** modes — live overlay toggle, speed/delay controls, WiFi SSID car auto-matching, calibration, side-by-side overhead webcam, and one-click Emergency Stop.*

### Sim-to-Real Visual Parity
Same computer-vision perception, Pure Pursuit + Smith Predictor controller, and racing-HUD overlay running unchanged on both the **1:1 FPV Simulator** and the **physical WiFi FPV RC car**:

| 1:1 FPV Simulator (`pink_board`) | Physical WiFi RC Car (`REAL / AUTO`) |
| :---: | :---: |
| ![FPV Simulator pink_board](docs/images/sim-theme-pink_board.jpg) | ![Real FPV Car Overlay](docs/images/real-fpv-overlay.jpg) |
| *Simulated 12 cm track with 3D props, floor glare & barrel optics* | *Live RTSP feed from the physical car on the lab track (auto-matched by WiFi SSID)* |

### Surface-Agnostic Lane Detection (3 Simulator Themes)
The contrast-based perception pipeline detects dashed centerlines and solid lane borders without color-specific tuning across dark mats, white boards, and pink boards:

| `dark_mat` | `white_board` | `pink_board` |
| :---: | :---: | :---: |
| ![dark_mat theme](docs/images/sim-theme-dark_mat.jpg) | ![white_board theme](docs/images/sim-theme-white_board.jpg) | ![pink_board theme](docs/images/sim-theme-pink_board.jpg) |

---

## Key Engineering Results

| Metric | Baseline | Final System | Impact |
| --- | :---: | :---: | --- |
| **Glass-to-Glass RTSP Video Delay** | `850–1,568 ms` *(OpenCV)* | **`230–303 ms`** *(FFmpeg pipe)* | **`3.3×–5.8×` lower latency** |
| **Perception + Control CPU Time** | `25.4 ms` median (`48.1 ms` max) | **`6.3–9.0 ms`** median (`16.7 ms` max) | **Vectorized CV + worker offload** |
| **In-Motion End-to-End Delay** | `~400–450 ms` | **`~220–240 ms`** (`6` frames @ `25 FPS`) | **Stable tight-hairpin control** |
| **1:1 FPV Simulator Throughput** | `~38 FPS` | **`~105 FPS`** closed-loop | **`~2.8×` faster** with 3D props & optics |
| **Automated Verification Suite** | — | **`112` `pytest` tests** (`8` modules) | **`100%` passing** (unit, sim, glare/blur, perf & fail-safe gates) |

<details>
<summary><strong>Sim-to-Real Challenges & Engineering Wins (Click to expand)</strong></summary>

1. **Eliminating ~1.5 s RTSP Buffering**: Default OpenCV RTSP decoding buffered multiple GOP frames, causing the car to drive blind into walls. Replacing it with a direct single-threaded `ffmpeg` stdout pipe (`-fflags nobuffer -flags low_delay`), latest-frame reader, and background UI/recording worker cut glass-to-glass latency by **3.3×–5.8×**.
2. **Defeating Latency-Induced Zigzag & Late Turn-In**: With `220–450 ms` physical loop delay on a `4 cm` wheelbase, naive steering oscillated on straights and understeered on 90° hairpins. Adding a **true-meter Smith Predictor** (`notify_executed_command`), **measured wall-clock `loop_dt`**, RC Expo steering, and a startup auto-delay pulse restored full-lock corner authority and cut straight-line steering oscillation by `4×`.
3. **Glare, Cardboard Edges & Adjacent Track Loops**: Ceiling reflections and board-to-floor edges tricked naive thresholding. Switching `dark_on_light` to `MORPH_BLACKHAT` thin-line extraction, RGB-chroma curb guards, lone-border slope classification, and temporal anti-teleport filtering kept lane tracking locked across lighting changes.
4. **7 Diverse Physical Lab Cars (Zero Manual Re-Tuning)**: Shared lab cars varied `2.5×` in top speed, had large steering trim offsets (`105–128`), and worn units stalled mid-turn from wheel scrub. We added **WiFi SSID auto-matching** to per-car calibration presets, a `weak_in_turns` corner throttle boost (feeding pre-boost speed into the Smith Predictor), and an automated `characterize.py` system-ID sweep.

See [docs/results.md](docs/results.md) for the full 9-iteration evolution log and benchmark tables.

</details>

---

## Problem & Scope

- **Goal**: Autonomous real-time lane following and racing on a track with a mini FPV RC car controlled from a computer over WiFi (no human in the loop).
- **Minimum Pass Bar**: Complete at least **1 full lap in under 1 minute** without leaving the lane during a live demo (even if the track layout changes).
- **Optimization Target**: Maximize the number of clean laps completed in 1 minute.
- **Design Principles**:
  - **75% Simulator & Vision / 25% Physical Car**: Build a realistic FPV simulator closely matching real car footage so the driving algorithm transfers to the real car with minimal or no changes.
  - **KISS**: Clean Python + OpenCV codebase and a simple smartphone web UI usable by non-CS students.
  - **Divide & Conquer**: No encryption or cybersecurity hardening on the RC car WiFi link (explicitly out of scope for this toy platform).

### Project Phases
- **Phase 1 — Core Ex4 Requirements**: Single car on track, realistic FPV simulator, passive video overlay & recording (`original.mp4`, `overlay.mp4`, `commands.csv`), driving algorithm, physical RC car WiFi control, KISS smartphone web app, testing & live demo.
- **Phase 2 — Final Project Extensions** *(built on top of Phase 1 interfaces)*:
  1. Overhead camera control (without the car's onboard FPV camera).
  2. Traffic lights (smartphone web app or Arduino), traffic signs, and crosswalks.
  3. Obstacle and other-vehicle avoidance & overtaking.

---

## Architecture Overview

The system decouples **video input**, **autonomy (perception + control)**, **overlay/recording**, and **actuation** through lightweight shared contracts in `src/core/`:

```mermaid
flowchart LR
    VS["VideoSource<br/>FPV Sim · MP4 · FFmpeg RTSP · Overhead Cam"] -->|"Frame"| PERC["autonomy.perception<br/>Frame Quality Gate + Contrast Lane CV"]
    PERC -->|"LaneState"| CTRL["autonomy.control<br/>Pure Pursuit + Smith Predictor"]
    CTRL -->|"ControlCommand<br/>wheel %, speed %"| ACT["CarActuator<br/>Sim Physics · Passive · Real Car ~20Hz UDP"]
    CTRL -->|"ControlCommand"| TEL["telemetry<br/>Racing HUD + Synced MP4/CSV Recorder"]
    ACT -.->|"Executed command feedback<br/>pre-boost speed"| CTRL
    TEL -->|"Live MJPEG + State"| UI["src/app<br/>Unified KISS Web Control Center"]
```

### Packages (`src/`)
| Package | Responsibility |
| --- | --- |
| `src/core/` | Shared data models (`Frame`, `LaneState`, `ControlCommand`, `GroundTruth`) and interfaces (`VideoSource`, `CarActuator`). |
| `src/simulator/` | Swappable 1:1 physical-scale (`13 cm`) tracks, RC car physics (`0.85 m/s`, `21.5°`, configurable delay), realistic FPV renderer with 3D roadside props & optics, Ground Truth API (`>1` wheel off-track), fast headless mode. |
| `src/autonomy/` | Autonomous driving brain split into `perception` (frame gate + glare-resilient contrast lane CV) and `control` (delay-compensated Pure Pursuit + Smith Predictor). |
| `src/telemetry/` | Real-time racing-HUD overlay (yellow centerline, cyan borders, safety margins, wheel/speed %, car/WiFi badge), USB overhead webcam source, and synchronized video + CSV recording. |
| `src/car/` | Physical WiFi RC car adapter: low-latency FFmpeg RTSP reader, ~20Hz UDP heartbeat, WiFi SSID preset auto-matching, calibration, delay measurement, characterization sweep, and fail-safe stop. |
| `src/app/` | Unified Web Control Center (`sim` / `real` / `recording`) for PC & smartphone with live calibration, side-by-side overhead webcam, and fail-safe E-Stop. |

---

## Repository Structure

```text
.
├── .agents/skills/feature-workflow/   # Lean 5-stage workflow skill (Plan -> Build -> Tests -> Docs -> Commit)
├── configs/                           # Track YAML layouts, controller.yaml, default & per-car calibration presets (cars/)
├── data/                              # Local sample videos (gitignored)
├── docs/
│   ├── images/                        # README showcase visuals (simulator dashboard, Sim-vs-Real, 3 themes, demo GIF)
│   ├── SRS.md                         # Software Requirements Specification
│   ├── simulator-review.md            # M1.1 FPV simulator candidate evaluation
│   ├── video-analysis.md              # M0.3 real FPV video & scale analysis
│   ├── testing-strategy.md            # M5.1 multi-layer verification & pytest strategy
│   ├── results.md                     # M5.4 iterative evolution, benchmarks & Sim-to-Real analysis
│   └── features/                      # Compact single-file feature notes (M1–M4)
├── recordings/                        # Recorded race sessions & characterization outputs (gitignored)
├── src/                               # Source packages (core, simulator, autonomy, telemetry, car, app)
├── tests/                             # Automated pytest test suite (112 tests across 8 modules)
├── pyproject.toml                     # Pytest configuration
├── requirements.txt                   # Python dependencies
├── TASKS.md                           # Step-by-step milestone & task tracker
└── README.md
```

---

## Quickstart

### 1. Setup Environment
```bash
python -m pip install -r requirements.txt
```

### 2. Launch the Unified Web Control Center (Recommended — One Command!)
```bash
# Opens the unified Web GUI automatically (works on both PC and Smartphone over WiFi)
py -m src.app

# Optional: custom port or disable auto-opening browser
py -m src.app --port 8080 --no-browser
```
From the browser dashboard you can switch between **Simulator**, **Real Car**, and **Recording** modes, toggle **Autonomous / Manual** (`WASD`/arrows or touch buttons), adjust autonomous speed (`10%–100%`) and **Simulated Delay** (`100–1000 ms`, default `240 ms`), toggle **Vision Overlay** ON/OFF live (`O`), pick **Simulator Tracks & Themes**, auto-match physical car presets by **WiFi SSID** and run live **Steering & Throttle Calibration** (including per-car `weak_in_turns` boost and auto-delay pulse on start), enable a side-by-side **Overhead Camera (Webcam)** preview, record sessions (`original.mp4`, `overlay.mp4`, `commands.csv`, and optional `overhead.mp4`), and trigger **Emergency Stop** (`Esc`).

### 3. Run Tests
```bash
pytest
```

### 4. Drive Manually in the FPV Simulator (CLI)
```bash
# Default board #1 (C-circuit) on white board (press T inside the window to switch themes live!)
py -m src.simulator.manual --track configs/tracks/c_circuit.yaml --theme white_board --speed 60

# Other built-in tracks and themes (dark_mat, pink_board, white_board)
py -m src.simulator.manual --track configs/tracks/lab_c_sharp.yaml --theme pink_board
py -m src.simulator.manual --track configs/tracks/gp_serpentine.yaml --theme dark_mat
```
Controls: Hold `W`/`Up` for gas, hold `A`/`D` (or `Left`/`Right`) to steer (releasing keys returns throttle to 0% and steering to center), `+`/`-` or `1`–`9`,`0` to adjust target speed (or pass `--speed`, `--max-speed`, `--max-steer`), `S`/`Down`/`Space` brake, `T` cycle surface theme, `R` reset, `Q/Esc` quit.

### 5. Run Autonomous Driving in the FPV Simulator (Live Demo & Benchmark)
```bash
# Watch autonomous Pure Pursuit + contrast lane detection live (press T to switch themes live!)
py -m src.autonomy.demo_sim --track configs/tracks/c_circuit.yaml --theme white_board
py -m src.autonomy.demo_sim --track configs/tracks/lab_c_sharp.yaml --theme pink_board
py -m src.autonomy.demo_sim --track configs/tracks/gp_serpentine.yaml --theme dark_mat

# Run full closed-loop benchmark across all 3 tracks and 3 themes
py -m src.autonomy.benchmark --duration 60

# Optimize Pure Pursuit parameters on the reality-calibrated simulator (writes configs/controller.yaml)
py -m src.autonomy.optimize --trials 18 --output configs/controller.yaml
```

### 6. Run Passive Video Overlay & Recording on Real FPV Footage
```bash
# Process a real FPV video with M3 perception + Pure Pursuit and save original.mp4, overlay.mp4, commands.csv
py -m src.telemetry.passive --video data/sample_videos/raw.mp4 --output recordings/passive_raw --show
py -m src.telemetry.passive --video data/sample_videos/2026110811243200.mp4 --output recordings/passive_dark --show
```

### 7. Measure Latency, Calibrate, Characterize & Run on the Physical WiFi RC Car (CLI)
```bash
# 1. Measure real RTSP video delay (visual ms clock, zero motor movement):
py -m src.car.measure_delay

# 1b. Optional: measure full end-to-end delay (UDP command -> car motion -> RTSP frame):
py -m src.car.measure_delay --motor-test --pulse-speed 55

# 2. Connect PC to the RC car's WiFi, lift wheels off the ground, and run calibration:
py -m src.car.calibrate --config configs/car_calibration.yaml

# 2b. Optional: run automated ~20s car characterization sweep (delay, turning radius, speed vs steering, RTSP jitter):
py -m src.car.characterize --config configs/cars/<car_name>.yaml --webcam 0

# 3. Safe dry-run (live RTSP + M3 lane overlay without driving motors; omit --config to auto-match car by WiFi SSID):
py -m src.car.runner --dry-run

# 4. Autonomous track run (starts in safe STANDBY: G = Go/Pause, Space = Emergency Stop; auto-matches car by WiFi SSID):
py -m src.car.runner --output recordings/real_race_01
```

---

## Key Documents & References

- [Live Demo Video (YouTube)](https://youtu.be/weOO9RUt2Ro)
- Physical Hardware (Mini WiFi FPV RC Car): [AliExpress Product Page](https://www.aliexpress.com/item/1005009086580696.html)
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [Project Roadmap & Task Tracker](TASKS.md)
- [Testing Strategy & Verification Suite](docs/testing-strategy.md)
- [Results, Benchmarks & Sim-to-Real Analysis](docs/results.md)
- [Lecturer Assignment Spec (Ex4)](https://docs.google.com/document/d/14_jicoe6Cy0URttLHZS8wWPrPN0YX39p)
- Sample FPV Videos: [Folder 1](https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k) | [Folder 2](https://drive.google.com/drive/folders/1zMIV-rVv_wuREcIlwvaJFOS4YzLVBvpX?usp=sharing)
- Physical RC Car Control Reference: [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)
