# Autonomous Race — Real-Time Autonomous FPV RC Car (I2SE Ex4)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Low--Latency%20RTSP-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![Tests](https://img.shields.io/badge/pytest-170%20tests-2EA043?logo=pytest&logoColor=white)](docs/testing-strategy.md)
[![YouTube Demo](https://img.shields.io/badge/YouTube-Live%20Demo-FF0000?logo=youtube&logoColor=white)](https://youtu.be/weOO9RUt2Ro)

An end-to-end autonomous driving framework for a [mini WiFi FPV RC car](https://www.aliexpress.com/item/1005009086580696.html), covering both **Phase 1 (Autonomous Lane Racing)** and **Phase 2 (Sequential 10-Gate ArUco Racing, Live 2D SLAM & 2-Car Head-to-Head Competition)**. Given a live FPV video feed, the system perceives tracks or numbered ArUco gates in real time and autonomously controls steering and bidirectional throttle with zero human in the loop.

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
| **Automated Verification Suite** | — | **`170` `pytest` tests** (`12` modules) | **`61` Phase 1 + `54` Phase 2 + `55` Shared** (unit, sim, ArUco/SLAM, 2-car, perf & fail-safe gates) |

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
- **Phase 2 — Final Project (Sequential 10-Gate ArUco Racing & 2-Car Competition)** *(built on top of Phase 1 contracts without breaking Track Mode)*:
  1. **Bidirectional Reverse Control (`M6`)** across core contracts (`speed in [-100, 100]`), simulator physics, UDP protocol (`< 0x80` reverse bytes), calibration & Web UI.
  2. **10-Gate Physical Standard & 1:1 A4 Printable Generator (`M7`)** (`170×100 mm` opening, `DICT_4X4_100` markers `0..49`, `#60` traffic-light anchor, `#70/#71` rival tags).
  3. **2×2 m Neon-Portal Gate-Arena 3D FPV Simulator (`M8`)**, **ArUco `solvePnP` + Live 2D SLAM (`gates_map.csv`) + Smartphone Traffic Light (`/traffic-light`) + Forward-Biased Autonomy + Stage-1 PC Neon HUD (`M9`)**.
  4. **Decoupled 3-Process 2-Car Head-to-Head Competition (`M10–M11`)** with rigid car-to-car collisions, hybrid rival detection, lateral overtaking, asymmetric `STUCK_RECOVERY`, `/race` spectator dashboard, and dual physical car execution via Android Termux USB relay (`adb forward`).

---

## Phase 2 — Sequential 10-Gate ArUco Racing & 2-Car Competition

Built directly on Phase 1's `src/core/`, `src/car/`, `src/telemetry/`, and `src/app/` foundation, Phase 2 adds a full **free-roaming 10-gate ArUco racing** system inside a `2×2 m` arena (`4×4 m` room), progressing from **Single-Car 10-Gate Racing (Phase 2A)** to **2-Car Head-to-Head Competition (Phase 2B)**.

### Phase 2 Visual Showcase

#### Autonomous 10-Gate FPV Racing & Live 2D SLAM (Simulator)
![Phase 2 Autonomous Gate Arena Demo](docs/images/part2-gate-sim-demo.gif)

*Closed-loop autonomous run (`seed=42`, `standard`, `realistic` optics & `240 ms` delay): waiting for the Gate 1 smartphone traffic light (`#60`) to turn GREEN, tracking glowing circular neon portals with multi-marker `solvePnP`, projecting the curved neon racing guidance beam, triggering `+GATE k/10` split bursts, and building the live 2D SLAM minimap in real time.*

#### Live Physical RC Car — Gate 1 Traffic Light (`#60`) & Stage-1 PC Neon AR Overlay
| Physical Car — Gate 1 Start & Smartphone Traffic Light (`#60`) | Physical Car — Mid-Race Neon Portal Aura, Guidance Beam & Live 2D SLAM |
| :---: | :---: |
| ![Gate 1 Traffic Light Detection](docs/images/part2-gate1-traffic-light.jpg) | ![Gate Arena Neon Overlay & SLAM Minimap](docs/images/part2-gate-overlay.jpg) |
| *Live FPV feed from the physical RC car: hue-gated affine `#60` lamp detection holds strictly in `WAIT LIGHT` (`0.0%` throttle) on RED with zero false starts* | *Live autonomous run through physical cardboard ArUco gates: aligned neon portal aura, inward chevrons (`>>> <<<`), curved guidance beam, green pass flash (`GATE 2/10` / `3.22s`), and sprite-based `SLAM MAP`* |

#### 2-Car Head-to-Head Competition (3 Decoupled OS Processes — `/race` Spectator)
![2-Car Head-to-Head Competition Spectator](docs/images/part2-2car-race.jpg)

*Three completely decoupled OS processes (`sim_server` + independent `Car 1` & `Car 2` autonomous brains with zero inter-car communication). Both yellow and red 3D mini-SUVs race neck-and-neck through Gate 3 with hybrid rival detection (`RIVAL 20cm` / `RIVAL 9cm`), live rival projection on each car's 2D SLAM minimap, proactive side-by-side overtaking, and asymmetric `STUCK_RECOVERY`.*

#### 1:1 Physical-Scale A4 Printable Gate & ArUco Pack (`M7`)
![1:1 A4 Printable Gate Cutout & ArUco Marker Sheets](docs/images/part2-printable-gates.jpg)

*Generated directly by `py -m src.gates.printable` (7 exact-scale 300 DPI A4 PNGs + combined `gate_print_pack_A4.pdf`): `170×100 mm` inner opening (`238×138 mm` outer arch fitting 1:1 on A4 Landscape) with interlocking feet, 100 mm calibration ruler, 50 double-sided `DICT_4X4_100` gate markers (`0..49`), Gate 10 checkered finish flags, `#60` traffic-light anchor, and `#70/#71` rival car tags.*

### Phase 2 Architecture & Key Capabilities

```mermaid
flowchart LR
    subgraph Single["Phase 2A — Single-Car Gate Arena (Sim / Real / Recording)"]
        GS["VideoSource<br/>GateArenaSim · FFmpeg RTSP · MP4"] --> GP["GatePerception<br/>DICT_4X4_100 solvePnP · #60 Light · Rival"]
        GP --> GM["GateArenaMapper<br/>Live 2D ArUco Landmark SLAM + gates_map.csv"]
        GP --> GC["GateNavigationController<br/>WAIT_GREEN · APPROACH · COMMIT_PASS · SEARCH_REVERSE · STUCK"]
        GM --> GC
        GC --> GO["GateOverlayRenderer<br/>Neon Portal Aura · Guidance Beam · Sprite SLAM Minimap"]
        GC --> GA["CarActuator<br/>Bidirectional speed [-100..100] (Sim / WiFi / USB Relay)"]
    end

    subgraph Dual["Phase 2B — 3-Process 2-Car Competition"]
        SRV["Process #1: sim_server (:8090)<br/>TwoCarArenaWorld + /race Spectator"]
        C1["Process #2: car_client --car-id 1<br/>Own FPV + Brain Only"]
        C2["Process #3: car_client --car-id 2<br/>Own FPV + Brain Only"]
        SRV <-->|"Car 1 Frame / Cmd"| C1
        SRV <-->|"Car 2 Frame / Cmd"| C2
    end
```

- **Bidirectional Control (`M6`)**: `ControlCommand.speed` extended to `[-100, 100]` across core contracts, bicycle reverse physics (`0.50 m/s` forward / `0.38 m/s` reverse), calibrated reverse UDP bytes (`< 0x80`), manual `S`/`Down` & touch D-pad, and Web UI reverse pulse calibration.
- **10-Gate Standard (`M7`)**: Single-source-of-truth `configs/gate_spec.yaml` (`170×100 mm` opening, `5` `DICT_4X4_100` markers per gate: `3` front L/TOP/R + `2` back L/R = IDs `0..49`, `#60` traffic-light anchor, `#70/#71` rival tags). All 53 printed markers verified by automated OpenCV `ArucoDetector` tests.
- **Cyberpunk Neon-Portal 3D Simulator (`M8`)**: `2×2 m` random sequential 10-gate courses (`standard` & `hard`) inside a `4×4 m` room with rigid props outside `2.5×2.5 m`, `3` floor themes (`lab_tiles`, `dark_parquet`, `white_surface`), `3` realism profiles (`clean`, `realistic`, `stress`), double-sided ArUco homography with backface culling, `(k1, k2)` distortion, 3D depth blur, speed-scaled jitter, and ghost gate pillars vs. rigid walls/props.
- **ArUco `solvePnP`, `#60` Phone Traffic Light & Live 2D SLAM (`M9`)**: Upright-disambiguated multi-marker `solvePnP` with 2D/3D hallucination & single-marker yaw guards; standalone offline-capable `/traffic-light` smartphone page (`CAM GRAY` `#c0c0c0` anti-bloom mode, random `2–8 s` red + `1 s` orange, Wake Lock & fullscreen clean mode) paired with hue-gated affine lamp detection + anti-bloom gamma fallback; ego-start 2D SLAM with multi-frame candidate confirmation, covisibility anchoring, passed-gate locking, 360° turn preservation, rival projection, and `gates_map.csv` export.
- **Forward-Biased Navigation & Neon AR HUD (`M9.4–M9.5`)**: Smith-predicted standoff alignment preferring tight forward turns over reverse, continuous clear-of-FOV `COMMIT_PASS` + tight-curve close-exit & next-gate recovery confirmation, anti-vertigo map-assisted `SEARCH_REVERSE`, and a Stage-1 PC racing HUD with neon portal aura (`1 cm` downward sticker offset), inward arrows, holographic banner, curved guidance beam, green pass flash, and realistic sprite minimap.
- **Decoupled 2-Car Competition & Dual Real-Car Networking (`M10–M11`)**: Lock-free `sim_server` + persistent keep-alive `car_client` processes (zero inter-car communication), rigid car-to-car collision push-out/stall, realistic 3D yellow/red mini-SUVs, hybrid rival detection (ArUco `#70/#71` + markerless visual SUV/pod), proactive overtaking (`5.2 cm` lane inside the `17 cm` gate opening; `13.2 cm` passing swing with `0.45 s` lane hold & `1.16×` boost in open space), asymmetric `STUCK_RECOVERY` (`0.38–0.82 s`), and dual physical car execution via 2 PCs or the zero-dependency Android Termux USB relay (`adb forward`, `~3–10 ms` overhead) with decoupled `PC WiFi` / `USB Relay` transport in the Web Control Center.

### How to Run Phase 2

#### 1. Generate 1:1 Printable Gates & ArUco Sticker Pack (PDF + PNGs)
```bash
# Generates 7 exact-scale 300 DPI A4 PNG sheets + combined gate_print_pack_A4.pdf
py -m src.gates.printable --output data/gates_printable --dpi 300

# Optional: adjust base-foot slot thickness for thicker/thinner cardboard (default: 3.0 mm)
py -m src.gates.printable --output data/gates_printable --dpi 300 --slot-mm 4.0
```
*Print all pages at **100% / Actual Size** (disable "Fit to Page") and verify the printed **100 mm calibration ruler** on Sheet 1.*

#### 2. Run Gate Arena in the Unified Web Control Center (Sim / Real Car / Recording)
```bash
py -m src.app
```
1. Click **`Gate Arena (Part 2)`** in the top header switcher.
2. Choose **Simulator**, **Real Car**, or **Recording** mode and **Autonomous** or **Manual** drive (supports reverse via `S`/`Down` or touch D-pad).
3. In **Simulator** mode: configure **Layout Seed**, **Floor Surface** (`lab_tiles` / `dark_parquet` / `white_surface`), **Course Difficulty** (`standard` / `hard`), **Realism Profile** (`clean` / `realistic` / `stress`), **Gate 1 Traffic Light** (`auto` / `red` / `yellow` / `green`), and **Simulated Delay**.
4. In **Real Car** mode: select **Connection Transport** (`PC WiFi` or `USB Relay`), pick/auto-match your car preset, toggle **Wait for Traffic Light (`#60`)** (turn OFF for no-phone practice) and optional **2-Car Competition Mode** (`Car 1` / `Car 2`), and enable **Recording** to save `original.mp4`, `overlay.mp4`, `commands.csv`, and **`gates_map.csv`**.

#### 3. Open the Smartphone Gate 1 Traffic Light (`/traffic-light`)
- While `py -m src.app` is running, open `http://<YOUR_PC_LAN_IP>:8000/traffic-light` on any smartphone (or click **Open Phone Traffic Light** inside the Web Control Center, or open `src/app/static/traffic_light.html` directly offline via `file://` — it includes an embedded SVG fallback for ArUco `#60`).
- Place the phone upright beside Gate 1, keep **`CAM GRAY`** enabled (prevents OLED/LCD glare bloom on FPV cameras), and tap **START** (enters fullscreen clean mode with Wake Lock and runs a random `2.0–8.0 s` Red -> `1.0 s` Orange -> Green sequence; optional query params `?redMin=2&redMax=8&orange=1&autostart=1`).

#### 4. Drive Manually or Run the Automated 10-Gate Benchmark (CLI)
```bash
# Interactive High-DPI manual driving with reverse (W/S/A/D, Space=brake, T=floor, P=realism, G=light, H=diff, N=seed)
py -m src.simulator.manual_gates --floor lab_tiles --difficulty standard --realism realistic --seed 42

# Automated closed-loop 10-gate benchmark + SLAM position accuracy vs. simulator Ground Truth
py -m src.autonomy.gate_benchmark --seeds 42 7 99 --difficulty standard --realism realistic
py -m src.autonomy.gate_benchmark --seeds 42 7 --difficulty hard --realism realistic
```

#### 5. Launch the 3-Process 2-Car Head-to-Head Competition (Simulator)
```bash
# Recommended: 1-command launcher spawns all 3 independent OS processes & opens http://127.0.0.1:8090/race
py -m src.race.launch --seed 42 --difficulty standard --realism realistic --record

# Optional: test markerless visual rival detection (without #70/#71 stickers on car roofs)
py -m src.race.launch --seed 42 --no-rival-markers
```
Or launch all 3 processes manually in 3 separate terminals to verify zero inter-car communication:
```bash
# Terminal 1 — Shared 2-Car Arena Server & /race Spectator Dashboard
py -m src.race.sim_server --port 8090 --seed 42 --realism realistic

# Terminal 2 — Independent Car 1 Autonomous Process
py -m src.race.car_client --car-id 1 --source sim --server http://127.0.0.1:8090 --race-mode --speed-pct 52

# Terminal 3 — Independent Car 2 Autonomous Process
py -m src.race.car_client --car-id 2 --source sim --server http://127.0.0.1:8090 --race-mode --speed-pct 50
```

#### 6. Run a 2-Car Physical Race (1 PC + Android USB Relay, or 2 PCs)
Because both mini RC cars expose their WiFi AP at `172.16.11.1`, you can either run `car_client --source real` on **2 separate PCs** or run **both cars from 1 Windows PC** using an Android phone as a zero-transcode USB relay (`~3–10 ms` overhead):
```bash
# Step 1 (Android phone connected to Car #2 WiFi + plugged into PC via USB with USB Debugging ON):
# Run inside Termux on the phone:
python android_car_relay.py phone --car-ip 172.16.11.1 --rtsp-listen 8554 --udp-bridge-listen 23460

# Step 2 (Windows PC PowerShell — sets up adb forward & starts the local UDP->USB bridge):
.\tools\start_android_relay.ps1

# Step 3a (Web Control Center): Open http://127.0.0.1:8000 -> Gate Arena -> Real Car -> select "USB Relay"
#          transport, pick Car #2's calibration preset, and enable "2-Car Competition Mode" (Car 2).

# Step 3b (CLI — run Car #1 on PC WiFi and Car #2 via localhost USB relay simultaneously):
py -m src.race.car_client --car-id 1 --source real --car-ip 172.16.11.1 --udp-port 23458 --race-mode --record-dir recordings/real_2car/car1
py -m src.race.car_client --car-id 2 --source real --car-ip 127.0.0.1 --rtsp-url rtsp://127.0.0.1:8554/live/ch00_1 --rtsp-transport tcp --udp-port 23459 --race-mode --record-dir recordings/real_2car/car2
```

#### 7. Run Targeted Phase 2 or Full Regression Tests
```bash
pytest -m phase2                # Phase 2 gate-racing & 2-car competition tests (54 tests)
pytest -m "phase2 or shared"    # Phase 2 + shared core/car/telemetry/app tests (109 tests)
pytest                          # Full Phase 1 + Phase 2 regression suite (170 tests across 12 modules)
```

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
| `src/core/` | Shared data models (`Frame`, `LaneState`, `ControlCommand(wheel, speed in [-100..100])`, `GroundTruth`) and interfaces (`VideoSource`, `CarActuator`). |
| `src/gates/` | **Phase 2 (`M7`)**: Single-source-of-truth 10-gate geometry & `DICT_4X4_100` ArUco spec (`spec.py`) + 1:1 physical-scale A4 PNG/PDF cutout & sticker generator (`printable.py`). |
| `src/simulator/` | Phase 1 1:1 track simulator (`track.py`, `env.py`, `renderer.py`) + **Phase 2 (`M8`)** `2×2 m` neon-portal gate arena (`gate_arena.py`, `gate_renderer.py`, `gate_env.py`, `manual_gates.py`) & bidirectional `CarPhysics`. |
| `src/autonomy/` | Phase 1 lane CV + Pure Pursuit (`perception.py`, `controller.py`) + **Phase 2 (`M9`)** ArUco `solvePnP` & `#60` traffic-light perception (`gate_perception.py`), live 2D SLAM (`gate_mapper.py`), gate navigation & overtaking (`gate_controller.py`), and `gate_benchmark.py`. |
| `src/telemetry/` | Phase 1 racing HUD (`overlay.py`), **Phase 2 (`M9.5`)** neon-portal Stage-1 HUD + realistic sprite SLAM minimap (`gate_overlay.py`, `assets/`), USB overhead webcam source, and synchronized MP4 / `commands.csv` / `gates_map.csv` recorder. |
| `src/car/` | Physical WiFi RC car adapter: low-latency FFmpeg RTSP reader, ~20Hz bidirectional (forward + reverse) UDP heartbeat, WiFi SSID preset auto-matching, calibration, delay measurement, characterization sweep, and fail-safe stop. |
| `src/race/` | **Phase 2 (`M10–M11`)**: 3-process 2-car competition (`sim_world.py`, lock-free `sim_server.py`, `/race` spectator dashboard, decoupled `car_client.py`, and 1-command `launch.py`). |
| `src/app/` | Unified Web Control Center (`Track Mode` & `Gate Arena`; `sim` / `real` / `recording`), standalone offline `/traffic-light` smartphone page, decoupled `PC WiFi` / `USB Relay` transport, `2-Car Competition Mode`, live calibration, overhead webcam, and fail-safe E-Stop. |
| `tools/` | **Phase 2 (`M11.2`)**: Zero-dependency Android Termux USB pass-through relay (`android_car_relay.py`, `start_android_relay.ps1`) for dual physical `172.16.11.1` RC cars from 1 PC. |

---

## Repository Structure

```text
.
├── .agents/skills/feature-workflow/   # Lean 5-stage workflow skill (Plan -> Build -> Tests -> Docs -> Commit)
├── configs/                           # Track YAMLs, gate_spec.yaml, controller.yaml, car2_usb_relay.yaml, per-car presets (cars/)
├── data/                              # Local sample videos & generated printable gate PDFs (gitignored)
├── docs/
│   ├── images/                        # README showcase visuals (Phase 1 & Phase 2 demos, overlays, 2-car race, printable pack)
│   ├── SRS.md                         # Software Requirements Specification (v2.0: Phase 1 + Phase 2)
│   ├── simulator-review.md            # M1.1 FPV simulator candidate evaluation
│   ├── video-analysis.md              # M0.3 real FPV video & scale analysis
│   ├── testing-strategy.md            # Multi-layer verification & 170-test pytest strategy (Phase 1 + Phase 2)
│   ├── results.md                     # Iterative evolution, benchmarks & Sim-to-Real analysis (Phase 1 + Phase 2)
│   └── features/                      # Compact single-file feature notes (M1–M4, M7–M11)
├── recordings/                        # Recorded race sessions, gates_map.csv & race_summary.json outputs (gitignored)
├── src/                               # Source packages (core, gates, simulator, autonomy, telemetry, car, race, app)
├── tests/                             # Automated pytest test suite (170 tests across 12 modules; phase1/phase2/shared markers)
├── tools/                             # Android Termux USB pass-through relay (android_car_relay.py, start_android_relay.ps1)
├── pyproject.toml                     # Pytest & phase-marker configuration
├── requirements.txt                   # Python dependencies
├── TASKS.md                           # Step-by-step milestone & task tracker (Phase 1 + Phase 2)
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
- [Software Requirements Specification (SRS v2.0)](docs/SRS.md)
- [Project Roadmap & Task Tracker (Phase 1 + Phase 2)](TASKS.md)
- [Testing Strategy & Verification Suite (170 Tests)](docs/testing-strategy.md)
- [Results, Benchmarks & Sim-to-Real Analysis (Phase 1 + Phase 2)](docs/results.md)
- Phase 2 Feature Specs: [M7 Gate Standard](docs/features/M7-gate-standard.md) | [M8 Gate Arena Sim](docs/features/M8-gate-arena-simulator.md) | [M9 Gate Autonomy & SLAM](docs/features/M9-gate-autonomy-mapping.md) | [M10–M11 2-Car Competition](docs/features/M10-M11-two-car-competition.md) | [`configs/gate_spec.yaml`](configs/gate_spec.yaml)
- [Lecturer Assignment Spec (Ex4)](https://docs.google.com/document/d/14_jicoe6Cy0URttLHZS8wWPrPN0YX39p)
- Sample FPV Videos: [Folder 1](https://drive.google.com/drive/folders/1jj92klRiupMEFItmWtfEUqrbJhAcGD6k) | [Folder 2](https://drive.google.com/drive/folders/1zMIV-rVv_wuREcIlwvaJFOS4YzLVBvpX?usp=sharing)
- Physical RC Car Control Reference: [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master)
