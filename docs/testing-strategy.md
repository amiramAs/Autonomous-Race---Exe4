# Testing Strategy & Verification Suite (Task 5.1)

This document defines the multi-layered testing strategy used to validate **Autonomous Race (I2SE Ex4)** offline without hardware risk, bridge the Sim-to-Real gap, and verify physical RC car safety and real-time performance.

---

## 1. Guiding Principles
- **Offline-First & Deterministic**: Every core module is verified via automated `pytest` tests runnable on any laptop without physical RC car hardware or network access.
- **Same Brain Everywhere**: Identical `ContrastLanePerception` and `PurePursuitController` instances are tested across unit tests, closed-loop FPV simulation, passive replay of real car recordings, and live physical races.
- **Safety-by-Construction**: Fail-safe neutral stops (`wheel=50, speed=0`), value clamping, stream-loss recovery, dead-man manual timeouts, and overhead geofencing are all explicitly tested.
- **Closed-Loop Realism**: Simulator regression tests enforce strict **1:1 physical geometry** (`12 cm` road width, `3.0×6.5 cm` car, `240 ms` command latency, `>1` wheel outside borders = off-track) plus realistic indoor optics (glare, shadows, distance blur, barrel distortion, 3D roadside props).

---

## 2. Automated `pytest` Suite (`110` Tests Across 8 Modules)

Run the full suite with `pytest` (configured via `pyproject.toml`):

| Test Module | Count | Scope & Key Assertions |
| --- | :---: | --- |
| `tests/test_core_contracts.py` | 10 | `ControlCommand` `[0, 100]` clamping & non-finite rejection, `Frame`/`LaneState`/`GroundTruth` contracts, `VideoSource` & `CarActuator` context-manager fail-safe stop on exception. |
| `tests/test_simulator.py` | 20 | Track YAML loading (`c_circuit`, `lab_c_sharp`, `gp_serpentine`), physical turn-radius drivability, strict `>1`-wheel off-track detection, bicycle steering & latency queue, 3 surface themes (`dark_mat`, `pink_board`, `white_board`), `gp_mat` artwork, 3D roadside prop road clearance, optical blur/glare, top-down RC sprite minimap, headless speed, manual auto-zero controls. |
| `tests/test_telemetry.py` | 13 | Non-mutating 360p/1080p overlay rendering, lane safety-margin bands & lookahead reticle, Hebrew/Unicode car name & WiFi last-4 badge, synchronized 3-file (`original.mp4`, `overlay.mp4`, `commands.csv`) and 4-file (`+ overhead.mp4`) recording, mid-run overhead backfill & drop hold, `WebcamVideoSource` lifecycle & safe discovery, `PassiveRunner` end-to-end. |
| `tests/test_autonomy.py` | 25 | Frame Quality Gate (black/flat rejection), surface-agnostic lane/border detection across all 3 themes, vectorized `_LineChain` numerical equivalence, glare-desaturated chroma curb & outer-border protection, Pure Pursuit + Smith Predictor counter-steering, sign-lock guard, blind-apex hairpin coast, asymmetric braking, border guardrail, YAML config roundtrip, optimizer smoke test, and deterministic multi-track/theme closed-loop races + motion-blur/black-frame dropout survival. |
| `tests/test_car.py` | 12 | 16-byte UDP packet & XOR checksum byte-exact match to `naomital/my-car-control`, byte mapping & inversions, live localhost UDP 20 Hz heartbeat & crash fail-safe stop, threaded latest-frame RTSP draining, FFmpeg pipe command & UDP-to-TCP fallback, startup delay pulse detection, YAML calibration roundtrip, WiFi SSID auto-matching & default fallback. |
| `tests/test_characterize.py` | 5 | Kasa least-squares circle fitting, overhead trajectory speed/turn-angle analysis, steering over-lock & stall knee recommendation detection, synthetic overhead car tracking & geofence abort, dry-run sweep plan. |
| `tests/test_app.py` | 17 | Option discovery, live overlay/track/theme/speed switching without restart, manual controls & dead-man timeout, recording playback & triplet output, real-car manual & E-Stop fail-safe, stream disconnect fail-safe, auto-delay pulse controller sync, steering/throttle calibration endpoints & presets, WiFi auto-detection, offline zero-CDN static assets, overhead webcam preview/sync/isolation. |
| `tests/test_performance.py` | 8 | Automated CPU latency & FPS regression budgets (`NFR-01`): `Perception + Control` (360p/1080p), standalone `OverlayRenderer` overhead (360p/1080p with lane safety bands & Unicode car/WiFi badge), end-to-end `Perception + Control + Overlay` pipeline (360p/1080p), full 3D-optics `FpvSimulator` render + closed-loop FPS, and headless throughput (`>= 1,000 steps/s`). |

---

## 3. Four-Stage Verification Pyramid

1. **Stage 1 — Unit & Contract Tests**: Fast deterministic checks on math, clamping, protocol bytes, perception edge cases (glare gaps, lone diagonal borders, black frames), and controller safety fallbacks.
2. **Stage 2 — Closed-Loop Simulator Regressions**: Multi-track × multi-theme autonomous races (`py -m src.autonomy.benchmark --duration 60`) evaluating completed laps, off-track frames (`>1` wheel), mean lateral offset, average speed, and processing FPS (`>= 30 FPS`).
3. **Stage 3 — Passive Open-Loop Real-Video Replay**: Running `py -m src.telemetry.passive` (or Web UI `Recording` mode) over recorded lab runs (`original.mp4` + synced sibling `overhead.mp4`) to inspect perception stability, glare handling, and command smoothness offline before touching hardware.
4. **Stage 4 — Physical Hardware Bench & Track Tests**:
   - **Delay Measurement** (`py -m src.car.measure_delay`): Glass-to-glass visual ms clock (`0` motor movement) and `--motor-test` E2E pulse verification (`~220–240 ms` after low-latency optimization).
   - **Wheels-Up Calibration** (`py -m src.car.calibrate` or Web UI Calibration panel): Steering byte limits, safe `0.25 s` throttle pulses, and WiFi SSID preset binding.
   - **Automated System Identification** (`py -m src.car.characterize --webcam 0`): ~20 s geofenced alternating steering sweep measuring speed drop, Kasa turning radius, and RTSP jitter per steering byte.
   - **Live Track Runs**: Always starting in safe `STANDBY` / Web `IDLE`, with instant `Space`/`Esc` Emergency Stop and automatic session recording (`original.mp4`, `overlay.mp4`, `commands.csv`, optional `overhead.mp4`).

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
| Recording synchronization | 1:1 `original.mp4`, `overlay.mp4`, `commands.csv` (+ optional `overhead.mp4`) | Verified automatically in `test_telemetry.py` and `test_app.py` |

---

## 5. Current Suite Snapshot
- Automated suite (`110` tests across `8` modules):
  - `test_core_contracts.py` (`10`), `test_simulator.py` (`20`), `test_telemetry.py` (`13`), `test_car.py` (`12`), `test_characterize.py` (`5`), `test_app.py` (`17`), and `test_performance.py` (`8`) all pass **`100%`** (`85/85`).
  - `tests/test_autonomy.py`: **`23/25 passed`** — `c_circuit` (`white_board`, `dark_mat`, and `dark_mat` with `motion_blur_scale=2.0` + `4%` black-frame dropouts) and `gp_serpentine/dark_mat` all pass with **`0` off-track**; `c_circuit/pink_board` (`seed=42`) completes **3 laps with `0` off-track** (`mean|lat| = 0.313` vs `< 0.30` target); `lab_c_sharp/pink_board` remains open for the upcoming multi-car `12 cm` controller re-optimization (see [docs/results.md](results.md)).
