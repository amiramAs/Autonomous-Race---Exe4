# Testing Strategy & Verification Suite (Phase 1 + Phase 2)

This document defines the multi-layered testing strategy used to validate **Autonomous Race (I2SE Ex4 + Phase 2 Gate Racing & 2-Car Competition)** offline without hardware risk, bridge the Sim-to-Real gap, and verify physical RC car safety and real-time performance.

---

## 1. Guiding Principles
- **Offline-First & Deterministic**: Every core module across both Phase 1 (lane racing) and Phase 2 (10-gate ArUco racing & 2-car competition) is verified via automated `pytest` tests runnable on any laptop without physical RC car hardware or network access.
- **Same Brain Everywhere**: Identical perception, mapping, and control instances (`ContrastLanePerception` + `PurePursuitController` in Phase 1; `GatePerception` + `GateArenaMapper` + `GateNavigationController` in Phase 2) run unchanged across unit tests, closed-loop FPV simulation, passive video replay, and live physical races.
- **Safety-by-Construction**: Fail-safe neutral stops (`wheel=50, speed=0`), bidirectional value clamping (`wheel in [0, 100]`, `speed in [-100, 100]`), stream-loss recovery, dead-man manual timeouts, false-start holding on RED/YELLOW, and overhead geofencing are all explicitly tested.
- **Closed-Loop Realism**:
  - **Phase 1**: Strict **1:1 physical geometry** (`13 cm` road width, `3.0×6.5 cm` car, `240 ms` command latency, `>1` wheel outside borders = off-track) plus realistic indoor optics (glare, shadows, distance blur, barrel distortion, 3D roadside props).
  - **Phase 2**: `2×2 m` sequential 10-gate arena inside a `4×4 m` room (`170×100 mm` inner opening, double-sided `DICT_4X4_100` markers, circular neon portals, `#60` smartphone traffic light, rigid car-to-car/wall/prop collisions, 3D depth blur, `(k1, k2)` distortion, speed-scaled jitter, and RTSP/H.264 compression artifacts).

---

## 2. Automated `pytest` Suite (`170` Tests Across `12` Modules)

Pytest phase markers are auto-applied via `pyproject.toml` and `tests/conftest.py` so developers can run targeted or full suites rapidly:

```bash
pytest                          # Full regression suite (170 tests across 12 modules)
pytest -m phase2                # Fast Phase 2 gate-racing & 2-car suite (54 tests)
pytest -m "phase2 or shared"    # Phase 2 + shared core/car/telemetry/app suite (109 tests)
pytest -m phase1                # Phase 1 lane-racing suite (61 tests)
```

| Test Module | Marker | Count | Scope & Key Assertions |
| --- | :---: | :---: | --- |
| `tests/test_core_contracts.py` | `shared` | 10 | `ControlCommand` `wheel in [0, 100]` / `speed in [-100, 100]` clamping & non-finite rejection, `Frame`/`LaneState`/`GroundTruth` contracts, `VideoSource` & `CarActuator` context-manager fail-safe stop on exception. |
| `tests/test_simulator.py` | `phase1` | 21 | Track YAML loading (`c_circuit`, `lab_c_sharp`, `gp_serpentine`), physical turn-radius drivability, strict `>1`-wheel off-track detection, forward & reverse bicycle steering & latency queue, 3 surface themes (`dark_mat`, `pink_board`, `white_board`), `gp_mat` artwork, 3D roadside prop clearance, optical blur/glare, top-down RC sprite minimap, headless speed, manual auto-zero controls. |
| `tests/test_telemetry.py` | `shared` | 13 | Non-mutating 360p/1080p overlay rendering, lane safety-margin bands & lookahead reticle, Hebrew/Unicode car name & WiFi last-4 badge, synchronized 3-file (`original.mp4`, `overlay.mp4`, `commands.csv`) and 4-file (`+ overhead.mp4`) recording, mid-run overhead backfill & drop hold, `WebcamVideoSource` lifecycle & safe discovery, `PassiveRunner` end-to-end. |
| `tests/test_autonomy.py` | `phase1` | 27 | Frame Quality Gate (black/flat rejection), surface-agnostic lane/border detection across all 3 themes, vectorized `_LineChain` numerical equivalence, glare-desaturated chroma curb, sparse noise-speck & adjacent-track border protection, Pure Pursuit + Smith Predictor counter-steering, sign-lock guard, blind-apex hairpin coast, asymmetric braking, border guardrail, YAML config roundtrip, optimizer smoke test, and deterministic multi-track/theme closed-loop races + motion-blur/black-frame dropout survival. |
| `tests/test_car.py` | `shared` | 12 | 16-byte UDP packet & XOR checksum byte-exact match to `naomital/my-car-control`, forward & reverse byte mapping & inversions, live localhost UDP 20 Hz heartbeat & crash fail-safe stop, threaded latest-frame RTSP draining, FFmpeg pipe command & UDP-to-TCP fallback, startup delay pulse detection, YAML calibration roundtrip, WiFi SSID auto-matching & default fallback. |
| `tests/test_characterize.py` | `phase1` | 5 | Kasa least-squares circle fitting, overhead trajectory speed/turn-angle analysis, steering over-lock & stall knee recommendation detection, synthetic overhead car tracking & geofence abort, dry-run sweep plan. |
| `tests/test_app.py` | `shared` (20) / `phase2` (2) | 22 | Option discovery, live overlay/track/theme/speed switching, manual forward/reverse controls & dead-man timeout, recording playback & triplet output, real-car manual & E-Stop fail-safe, stream disconnect fail-safe, auto-delay pulse sync, steering/forward/reverse throttle calibration & WiFi auto-detect, offline zero-CDN static assets, overhead webcam sync, **Phase 2 Gate Arena switcher, `/traffic-light` CV alignment & timing, RTSP transport validity, `2-Car Competition Mode`, and decoupled `PC WiFi` vs. `USB Relay` transport isolation**. |
| `tests/test_performance.py` | `phase1` | 8 | Automated CPU latency & FPS regression budgets (`NFR-01`): `Perception + Control` (360p/1080p), standalone `OverlayRenderer` overhead (360p/1080p), end-to-end `Perception + Control + Overlay` pipeline (360p/1080p), full 3D-optics `FpvSimulator` render + closed-loop FPS, and headless throughput (`>= 1,000 steps/s`). |
| `tests/test_gates.py` | `phase2` | 7 | `configs/gate_spec.yaml` A4 Landscape fit (`170×100 mm` opening, `238×138 mm` outer arch), 50 unique gate marker IDs + 3D `solvePnP` corners, physical conflict rejection, YAML roundtrip, exact A4 cutout dimensions, 7-sheet PDF generation + **full OpenCV `ArucoDetector` decode of all 53 markers (`0..49, 60, 70, 71`)**, and white quiet-zone preservation. |
| `tests/test_gate_arena.py` | `phase2` | 19 | Deterministic `standard` layout bounds, `[0.40, 0.85] m` spacing & FOV visibility across seeds, `hard` off-FOV blind corner, real `cv2.aruco` + `solvePnP` accuracy & backface culling at 40 cm and 85 cm (`clean`/`realistic`), sequential forward-only pass / false-start / reverse rejection, ghost gate pillars vs. rigid `4×4 m` walls & `>2.5×2.5 m` props, traffic-light auto countdown & turn scrub, all floor themes/realism profiles/minimap/rival visuals, and speed-scaled zero-when-stationary camera jitter. |
| `tests/test_gate_autonomy.py` | `phase2` | 18 | Multi-marker `solvePnP` & front/back disambiguation, `#60` affine hue-gated lamp classification + anti-bloom gamma fallback + 3-frame green debounce (zero yellow bleed), passive 2D SLAM accuracy vs. GT & `gates_map.csv` export, closed-loop 10/10 gate completion on `standard`/`realistic` with 0 false starts, active reverse-search trigger, Stage-1 HUD & realistic minimap sprites + pass-banner deduplication, warm wood-parquet rival rejection, single-marker yaw & untrusted-map guards, 2D/3D ArUco hallucination filters & multi-frame candidate confirmation, continuous clear-of-FOV `COMMIT_PASS`, tight-curve close-exit & next-gate pass confirmation, covisibility anchoring, 360° SLAM turn preservation & anti-vertigo search bounds. |
| `tests/test_race_competition.py` | `phase2` | 8 | Rigid car-to-car collision push-out & stall, hybrid rival detection (with AND without `#70/#71` stickers), asymmetric `STUCK_RECOVERY` breaking head-on gate jams, overtaking lane hold & speed boost, full 2-car head-to-head 10-gate race + `race_summary.json` export, decoupled FastAPI `/race` server endpoints & spectator dashboard, and localhost Android USB relay TCP (RTSP) + UDP pass-through verification. |

---

## 3. Four-Stage Verification Pyramid

1. **Stage 1 — Unit & Contract Tests**: Fast deterministic checks on math, clamping, bidirectional UDP protocol bytes, Phase 1 perception/controller edge cases, Phase 2 print-pack 53-marker OpenCV decoding, `#60` affine hue-gated traffic light, ArUco hallucination filtering, SLAM covisibility & 360° turn preservation, and hybrid rival/stuck logic.
2. **Stage 2 — Closed-Loop Simulator Regressions**:
   - **Phase 1**: Multi-track × multi-theme autonomous races (`py -m src.autonomy.benchmark --duration 60`) evaluating completed laps, off-track frames (`>1` wheel), mean lateral offset, average speed, and processing FPS (`>= 30 FPS`).
   - **Phase 2A**: Multi-seed randomized 10-gate benchmarks (`py -m src.autonomy.gate_benchmark --seeds 42 7 99 --difficulty standard --realism realistic` and `--difficulty hard`) evaluating `10/10` completion, false starts (`0`), pillar hits, SLAM mapped gate count, and mean 2D gate map position error vs. simulator Ground Truth.
   - **Phase 2B**: Decoupled 2-car head-to-head simulation tests (`tests/test_race_competition.py`) verifying rigid car-to-car collisions, deadlock-breaking `STUCK_RECOVERY`, overtaking, and `race_summary.json` export.
3. **Stage 3 — Passive Open-Loop Real-Video Replay**: Running `py -m src.telemetry.passive` or Web UI `Recording` mode (both Track Mode and Gate Arena) over recorded runs (`original.mp4` + synced sibling `overhead.mp4`) to inspect perception stability, glare handling, ArUco/traffic-light detections, and command smoothness offline before touching hardware.
4. **Stage 4 — Physical Hardware Bench & Track/Arena Tests**:
   - **Delay Measurement** (`py -m src.car.measure_delay`): Glass-to-glass visual ms clock (`0` motor movement) and `--motor-test` E2E pulse verification (`~220–240 ms` after low-latency optimization).
   - **Wheels-Up Calibration** (`py -m src.car.calibrate` or Web UI Calibration panel): Steering byte limits, safe `0.25 s` forward & reverse throttle pulses, and WiFi SSID preset binding.
   - **Automated System Identification** (`py -m src.car.characterize --webcam 0`): ~20 s geofenced alternating steering sweep measuring speed drop, Kasa turning radius, and RTSP jitter per steering byte.
   - **Live Runs (Single & Dual Car)**: Always starting in safe `STANDBY` / Web `IDLE` (or `WAIT_GREEN` on Gate 1 `#60` phone traffic light), with instant `Space`/`Esc` Emergency Stop, optional Android Termux USB relay (`tools/start_android_relay.ps1`) for Car #2, and synchronized session recording (`original.mp4`, `overlay.mp4`, `commands.csv`, optional `overhead.mp4`, and `gates_map.csv` in Gate Arena mode).

---

## 4. Performance & Latency Verification Targets (`tests/test_performance.py`)

| Metric | Automated Test Budget | Measured Baseline (Laptop CPU) |
| --- | --- | --- |
| `Perception + Control` (360p / 1080p) | mean `< 18 / 22 ms`, p95 `< 28 / 32 ms` | **`~5.4 / 6.7 ms`** (`150–185 FPS`) |
| `OverlayRenderer` standalone (360p / 1080p) | mean `< 12 / 25 ms`, p95 `< 18 / 35 ms` | **`~2.9 / 11.3 ms`** (`89–340 FPS`) |
| End-to-End `Perc + Ctrl + Overlay` (360p / 1080p) | **`>= 40 / 30 FPS`**, p95 `< 35 / 48 ms` (`NFR-01`: `< 50 ms`) | **`~8.3 / 18.0 ms`** (`56–120 FPS`) |
| `FpvSimulator` full 3D render / closed-loop (360p) | render **`>= 40 FPS`** (p95 `< 35 ms`), full loop **`>= 30 FPS`** | **`~7.9 ms`** render (`~127 FPS`), **`~16.2 ms`** full loop (`~62 FPS`) |
| `FpvSimulator` headless throughput | **`>= 1,000 steps/s`** | **`~12,000 steps/s`** |
| RTSP video glass-to-glass delay | Manual / `measure_delay.py` | **`230–303 ms`** via direct `ffmpeg` pipe (`3.3×–5.8×` faster than OpenCV) |
| End-to-End motor-to-frame delay | Auto-measured at run start (`measure_startup_delay_s`) | **`~220–240 ms`** (`6` frames @ `25 FPS`) |
| Android USB Pass-Through Relay overhead | Raw byte forwarding (`tools/android_car_relay.py`) | **`~3–10 ms`** over USB (`adb forward`, zero transcode) |
| Recording synchronization | 1:1 `original.mp4`, `overlay.mp4`, `commands.csv` (+ `overhead.mp4`, `gates_map.csv`) | Verified automatically in `test_telemetry.py`, `test_gate_autonomy.py`, and `test_app.py` |

---

## 5. Current Suite Snapshot
- **Phase 2 Suite (`pytest -m phase2`)**: **`54 passed, 0 failed` (`100%`)** across `test_gates.py` (`7`), `test_gate_arena.py` (`19`), `test_gate_autonomy.py` (`18`), `test_race_competition.py` (`8`), and `test_app.py` (`2`).
- **Shared Core / Car / Telemetry / Web App (`pytest -m shared`)**: **`55 passed, 0 failed` (`100%`)** across `test_core_contracts.py` (`10`), `test_telemetry.py` (`13`), `test_car.py` (`12`), and `test_app.py` (`20`).
- **Phase 1 Lane Suite (`pytest -m phase1`)**: **`61` tests** across `test_simulator.py` (`21`), `test_autonomy.py` (`27`), `test_characterize.py` (`5`), and `test_performance.py` (`8`).
- **Combined Repository Suite (`pytest`)**: **`170` automated tests across `12` modules**.
