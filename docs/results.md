# Results, Iterative Evolution & Sim-to-Real Analysis (Phase 1 + Phase 2)

This document summarizes the engineering evolution, quantitative benchmarks, physical car testing (`269` real-car recorded sessions across `7` lab cars, including `113` with synchronized overhead video), Sim-to-Real gap findings, and **Phase 2 (Sequential 10-Gate ArUco Racing & 2-Car Competition)** verification results for **Autonomous Race (I2SE Ex4 + Final Project)**.

---

## 1. Executive Summary
- **Goal Achieved**: Completed autonomous full laps in `< 1 minute` without human-in-the-loop steering in both the realistic FPV simulator and live physical track demos, with synchronized `original.mp4`, `overlay.mp4`, `commands.csv`, and optional `overhead.mp4` recordings (`274` complete recording triplets saved in `recordings/`).
- **System Performance**:
  - **Glass-to-glass RTSP video delay** cut from **`850–1,568 ms`** (OpenCV default) down to **`230–303 ms`** via a single-threaded `ffmpeg` pipe (`3.3×–5.8×` reduction).
  - **Perception + Control CPU time** cut from **`25.4 ms`** median (`48.1 ms` max) down to **`6.3–9.0 ms`** median (`16.7 ms` max) via vectorized NumPy/OpenCV lane tracking and background UI/recording offloading (`real-postproc-worker`).
  - **Measured in-motion E2E delay** dropped from `~400–450 ms` down to **`~220–240 ms` (`6` frames @ `25 FPS`)**.
  - **Simulator rendering** accelerated **`~2.8×`** (`~105 FPS` closed-loop benchmark even with 3D roadside props, floor glare/shadows, vignette, distance blur, and fixed-point barrel distortion).

---

## 2. Iterative Engineering & AI-Assisted Optimization History

The driving algorithm and simulator co-evolved across **9 major Sim ↔ Real iterations** combining physical video debriefing, automated parameter optimization (`src/autonomy/optimize.py`), and AI-assisted failure-frame diagnosis & multi-scenario parameter sweeps:

| Iteration | Trigger / Observed Failure | Engineering & Tuning Change | Measured Impact |
| --- | --- | --- | --- |
| **1. M1–M3 Baseline** (`62e3a98`) | Initial autonomous closed-loop prototype | Surface-agnostic `ContrastLanePerception` + `PurePursuitController` across 3 tracks × 3 themes | `0/750` off-track on all 9 baseline sim scenarios (`>= 2.0 laps/min`, `~100 FPS`). |
| **2. Direct FFmpeg RTSP & Delay Tool** (`37aaf27`) | OpenCV RTSP buffer caused `850–1,568 ms` lag; car drove blind into walls | Built `ffmpeg` stdout pipe (`-fflags nobuffer -flags low_delay`), `measure_delay.py`, and initial `optimize.py` (`18` trials) | Video delay slashed to **`230–303 ms`**; optimizer objective jumped `+3.474 → +6.066` (`lat: 0.231 → 0.016`). |
| **3. Smith Predictor & 90° Full Lock** (`4427596`, `e4cc20a`) | Real `~400 ms` E2E lag + `4 cm` wheelbase capped steering at `~67%/33%` on 90° turns | Added rolling-history Smith Predictor (`notify_executed_command`), RC Expo steering, startup auto-delay pulse, and Web steering calibration | Peak 90° corner authority rose `66%/33% → 96.3%/4.4%`; `0` off-track across `400 ms` sim matrix. |
| **4. 1:1 Scale & Sharp Lab Fixes** (`70f0946`, `9bc0b8f`) | Real `14 cm` board edges & tight corners caused border-as-centerline swaps & noise | Calibrated sim to `3.0×6.5 cm` car, `3.0 cm` cam, `88°` HFOV; switched `dark_on_light` to `MORPH_BLACKHAT`, fixed lone-border swap, added blind-apex hairpin coast | `100%` valid frames on real lab clips (`145–163 FPS`); eliminated cardboard-edge false lines. |
| **5. True-Meter Smith Anti-Zigzag** (`4988635`) | Straight-line `0 ↔ 100` zigzag from `2.5×` inflated lateral meters vs. 1× predictor | Aligned `lookahead_min_m=0.148 m`, `lookahead_lateral_scale_m=0.142 m` to true ground projection; gated turn-in strictly to real corners | `0` off-track on `c_circuit` (`60–100%`) and `lab_c_sharp` (`60–80%`), resilient across `300–500 ms` delay mismatch. |
| **6. Real Wall-Clock `dt` & Self-Oscillation Fix** (`120ef38`) | Real `17–18 FPS` stream stretched fixed `0.04 s` `dt` window by `+45%`, causing `1.2 s` wobble | Switched to measured wall-clock `loop_dt`, capped auto-delay at `0.48 s` (`-80 ms` stiction), lowered Smith feedback gain `< 1.0`, fixed inner-curve perception | Straight-line steering `ptp` on real recording `140042` dropped **`65.8 → 16.4`** with zero center crossings. |
| **7. Low-Latency Pipeline & Healthy-Car Cal** (`a3fdf7f`, `6b88dc5`) | Healthy lab car (`בניה`) ran `2–2.5×` faster (`0.66–0.79 m/s`) than worn car; Python loop added `25–48 ms` | Vectorized perception (`6–9 ms`), offloaded UI/recording to worker thread, calibrated sim to `0.85 m/s`, `21.5°`, `240 ms`, added speed-adaptive straight lookahead | 6-scenario fast+slow benchmark off-track slashed **`844 → 1` (`-99.88%`)**, total laps **`7 → 10`**. |
| **8. `weak_in_turns` & Strict `12 cm` Sim** (`45661db`, `9d60a42`, `c8aa925`) | Worn cars stalled mid-turn; post-boost speed tricked Smith Predictor; lab borders stricter than `14 cm` | Added per-car `weak_in_turns` boost feeding pre-boost speed to Smith Predictor; tightened sim to `12 cm` & `>1`-wheel off-track; added quadratic border guardrail | 8-scenario strict `12 cm` exits slashed **`271 → 86` (`-68%`)**, `lab_c_sharp` fast `100%` cut **`87 → 7` (`-92%`)**. |
| **9. Multi-Car Fleet, System-ID & 3D Realism** (`4194edf`, `c3960fc`, `93b910e`) | Fleet of `7` lab cars, glare curb desaturation, manual preset errors | Built `characterize.py`, `wifi.py` SSID auto-match, racing HUD, glare RGB-chroma curb guard, 3D props/glare/barrel optics (`2.8×` SIMD speedup) | `c_circuit/dark_mat` & blur+dropout slashed to `0` off-track across all seeds. |
| **10. Benaya-Dedicated 13 cm Tuning** *(current)* | Dedicated racing on Benaya's car (`21.5°`, `0.85 m/s`, `240 ms`); noise specks & adjacent-track border flip on `lab_c_sharp` | Filtered sparse 2-pt noise specks, enforced straddling on `(LB, RB)` pairs, widened sim road to `13 cm` (matching `10.15 cm` turn radius), ran 2-round Benaya sweep (`R2_B_46_BAL`: `16–46%` speed, `21.5°`, `0.85 m/s`) | **`112/112` pytest PASS (`100%`)**; `+15.2%` speed (`0.190 m/s`), `max_lat` cut `0.387 → 0.235`, **`0` off-track** across all 5 core + 3 stress runs. |

---

## 3. Physical RC Car Fleet & Recorded Data Summary

Because physical testing rotated across shared lab cars with drastically different mechanical wear, batteries, and steering trims, we created per-car YAML presets (`configs/cars/*.yaml`, auto-matched by WiFi SSID) and an automated characterization tool (`src/car/characterize.py`):

| Car Preset (`configs/cars/`) | Steering (`min / center / max`) | Throttle (`min / max`, `scale`) | `weak_in_turns` | Observed Real-World Behavior |
| --- | :---: | :---: | :---: | --- |
| `configs/car_calibration.yaml` *(default)* | `64 / 128 / 192` | `133 / 160` (`1.0`) | `false` | Neutral fallback for any unrecognized WiFi SSID |
| `בניה.yaml` | `60 / 113 / 197` | `144 / 165` (`0.7`) | `false` | Healthy reference car: `0.66–0.79 m/s @ 60%`, `R_p25 ≈ 9.4–11.5 cm` (`~21.5°`) |
| `עינב.yaml` / `עינב_2.yaml` | `60 / 108 / 192–196` | `141–143 / 173–183` (`1.0`) | `false` | Fast lab car: `1.05–1.15 m/s`, `~18.5–19.2°` steering lock |
| `אביה_ישן.yaml` | `65 / 128 / 194` | `144 / 170` (`1.0`) | `true` | Worn car: `~0.40–0.55 m/s`, higher scrub/over-lock drag in turns (`characterize.py` confirmed stall above `75–85%` steer effort) |
| `מבשר.yaml` | `55 / 117 / 195` | `139 / 158` (`1.0`) | `true` | Slower turn recovery; benefits from corner throttle boost |
| `מאור.yaml` | `65 / 105 / 192` | `133 / 160` (`1.0`) | `false` | Large left steering trim offset (`center=105`) |
| `שגיא.yaml` | `56 / 128 / 191` | `139 / 159` (`1.0`) | `false` | Centered trim, moderate throttle range |

- **Total Recorded Evidence (`recordings/`)**: **`277`** directories (**`269`** physical car sessions, **`274`** complete `original.mp4 + overlay.mp4 + commands.csv` triplets, **`113`** with synchronized `overhead.mp4`, plus **`2`** `characterize` sweep suites and visual delay snapshots).

---

## 4. Current Benchmark Snapshot & Diagnostic Breakdown

Latest closed-loop simulator benchmark & `pytest` snapshot (`configs/controller.yaml` Benaya-tuned `R2_B_46_BAL` on strict `13 cm` / `>1`-wheel simulator with full 3D props, floor glare, and barrel distortion):

| Scenario (`seed=42`) | Physics / Optics | Laps | Off-Track Frames | Mean `|lat|` | Avg Speed | Status |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| `c_circuit` / `white_board` (`48 s`) | Benaya (`0.85 m/s`, `21.5°`, `240 ms`) + 3D Optics | **`3`** | **`0`** | `0.18` | `0.19 m/s` | **PASS** |
| `c_circuit` / `pink_board` (`48 s`) | Benaya (`0.85 m/s`, `21.5°`, `240 ms`) + 3D Optics | **`3`** | **`0`** | `0.24` | `0.18 m/s` | **PASS** |
| `c_circuit` / `dark_mat` (`48 s`) | Benaya (`0.85 m/s`, `21.5°`, `240 ms`) + 3D Optics | **`3`** | **`0`** | `0.17` | `0.19 m/s` | **PASS** |
| `lab_c_sharp` / `pink_board` (`48 s`) | Benaya (`0.85 m/s`, `21.5°`, `240 ms`) + 3D Optics | **`3`** | **`0`** | `0.22` | `0.18 m/s` | **PASS** |
| `gp_serpentine` / `dark_mat` (`48 s`) | Benaya (`0.85 m/s`, `21.5°`, `240 ms`) + 3D Optics | **`1`** | **`0`** | `0.16` | `0.21 m/s` | **PASS** |
| `c_circuit` / `dark_mat` (`44 s`, stress) | Heavy Blur (`2.0`) + `4%` Black-Frame Dropouts | **`3`** | **`0`** | `0.16` | `0.19 m/s` | **PASS** |
| `c_circuit` / `pink_board` (`40 s`, stress) | Low Battery (`0.68 m/s`) + High Delay (`280 ms`) | **`2`** | **`0`** | `0.23` | `0.15 m/s` | **PASS** |
| `c_circuit` / `dark_mat` (`40 s`, stress) | Overdrive (`0.95 m/s`) + `240 ms` | **`3`** | **`0`** | `0.22` | `0.21 m/s` | **PASS** |
| `lab_c_sharp` / `pink_board` (`40 s`, stress) | High Delay (`280 ms`) on Tight 180° Hairpins | **`2`** | `6` | `0.22` | `0.18 m/s` | Clean recovery |

---

## 5. Sim-to-Real Gap Analysis & Key Takeaways

| Gap Encountered | Root Cause in Physical Hardware | How We Closed It |
| --- | --- | --- |
| **Massive RTSP Buffering (`~1.0–1.6 s`)** | Default OpenCV FFmpeg wrapper buffers multiple GOP frames internally | Replaced with direct `ffmpeg` low-latency stdout pipe (`230–303 ms`) + threaded latest-frame reader + offloaded post-processing thread |
| **Control Instability Under Latency** | `240–450 ms` loop lag caused phase-lag zigzag on straights and late turn-in on corners | Added true-meter Smith Predictor (`notify_executed_command`) + measured wall-clock `loop_dt` + startup auto-delay pulse |
| **Hardware Heterogeneity Across Pool Cars** | `2.5×` speed variance, steering trim offsets (`105–128`), and front-wheel scrub stall on worn cars | Per-car YAML presets (`configs/cars/*.yaml`), WiFi SSID auto-matching, `weak_in_turns` boost (with unboosted speed sent to Smith Predictor), and `characterize.py` |
| **Board Edges, Glare & Adjacent Loops** | Cardboard-to-floor edges, overhead ceiling glare, and adjacent hairpins tricked simple thresholding | `MORPH_BLACKHAT` thin-line extraction, saturation suppression, lone-border slope classification, `(LB, RB)` width gating, and temporal anti-teleport guard |
| **Scale Mismatch (`44 cm` vs `12 cm` real board)** | Early simulator road/camera scale hid tight-hairpin lock saturation | Measured real board (`12 cm`), car (`3.0×6.5 cm`), and lens (`3.0 cm`, `88°`), then tightened `is_off_track` to `>1` wheel + added 3D props/glare |

---

## 6. Phase 2 Results — Sequential 10-Gate ArUco Racing & 2-Car Competition (M6–M11)

Building directly on Phase 1's `src/core/`, `src/car/`, `src/telemetry/`, and `src/app/` foundation, Phase 2 extended the platform from closed-loop lane following into **free-roaming 10-gate ArUco racing, live 2D SLAM, smartphone traffic-light starts, and decoupled 3-process 2-car head-to-head competition**.

### 6.1 Phase 2 Engineering Milestones & Breakthroughs
| Milestone / Iteration | Problem Solved | Key Engineering Solution | Verified Impact |
| --- | --- | --- | --- |
| **M6 Bidirectional Control** | Gate arena blind corners & collisions require backing out | Extended `ControlCommand.speed` to `[-100, 100]`, reverse bicycle kinematics (`0.38 m/s`), `< 0x80` UDP reverse byte calibration, manual `S`/`Down` & touch D-pad | Smooth forward/reverse driving across sim, real car & Web UI |
| **M7 Compact Gate Standard & 1:1 Print Pack** | Early `210×145 mm` arches were bulky in a `2×2 m` room; needed single-sheet A4 construction | Compacted opening to `170×100 mm` (`238×138 mm` outer arch) preserving `26/30 mm` `DICT_4X4_100` markers (`0..49`, `#60`, `#70/#71`), 7 A4 PNGs + PDF with 100 mm scale ruler | **53/53** printed markers decode 100% via OpenCV `ArucoDetector` (`7/7` tests) |
| **M8 Cyberpunk Neon-Portal 3D Simulator** | Needed high-realism optics & scannable ArUco stress tests before building physical arena | Circular neon portals with double-sided ArUco homography + backface culling, `(k1, k2)` distortion, 3D depth blur, speed-scaled jitter, `standard`/`hard` layouts, ghost pillars vs. rigid walls/props | Reliable `solvePnP` at `40–85 cm` (`clean` & `realistic`, `19/19` tests) |
| **M9 Perception, `#60` Phone Light, Live 2D SLAM & Autonomy** | OLED screen bloom hid `#60` on FPV cameras; green halo bled into yellow slot; single-marker PnP flips & reverse-search vertigo | Anti-bloom `CAM GRAY` (`#c0c0c0`) offline `/traffic-light` + gamma fallback + hue-gated affine lamp scoring; 2D/3D ArUco hallucination filters; covisibility SLAM + passed-gate locking + 360° turn preservation; tight forward-turn preference + continuous clear-of-FOV `COMMIT_PASS` | **`10/10`** gates passed with **`0`** false starts & **`0`** pillar hits across all `standard` & `hard` seeds (`18/18` tests) |
| **M9.5 Stage-1 PC Neon AR Overlay** | Needed clear real-time spatial feedback & demo polish | Neon portal aura (`1 cm` downward sticker offset), animated inward arrows, holographic banner, curved neon guidance beam, green pass flash & sprite-based live 2D SLAM minimap | Works identically on simulator, recorded runs & live physical car |
| **M10–M11 3-Process 2-Car Race & USB Relay** | Identical `172.16.11.1` WiFi AP IPs prevented 1 PC from controlling 2 real cars; head-on gate jams caused deadlocks | Lock-free `sim_server` + persistent keep-alive `car_client` processes (zero inter-car comms), hybrid rival detection (ArUco + markerless visual SUV/pod), open-arena `13.2 cm` overtaking swing + `0.45 s` hold + `1.16×` boost, asymmetric `STUCK_RECOVERY` (`0.38–0.82 s`), and Android Termux USB relay (`adb forward`, `~3–10 ms`) + decoupled Web UI `PC WiFi` / `USB Relay` transport | Full 2-car 10-gate race completes with deadlock recovery & `race_summary.json` (`8/8` competition tests + `22/22` app tests) |

### 6.2 Phase 2A Closed-Loop 10-Gate & SLAM Benchmark (`src/autonomy/gate_benchmark.py`)
Verified on `GateArenaSimulator` (`floor=lab_tiles`, `realism=realistic` optics + `240 ms` delay + `0.50 m/s` forward / `0.38 m/s` reverse physics, `auto` Gate 1 traffic light, compact `170×100 mm` neon portals):

| Course Difficulty | Seed | Gates Passed | Race Finish | Elapsed Time | False Start | Pillar Hits | Mapped Gates | Mean SLAM Error | Reverse Frames |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `42` | **`10/10`** | **PASS** | `27.7 s` | `False` | **`0`** | `10/10` | `25.9 cm` | `0 / 693` |
| `standard` | `7` | **`10/10`** | **PASS** | `26.7 s` | `False` | **`0`** | `10/10` | `46.6 cm` | `0 / 667` |
| `standard` | `99` | **`10/10`** | **PASS** | `28.2 s` | `False` | **`0`** | `10/10` | `12.0 cm` | `0 / 705` |
| `hard` *(blind turns)* | `42` | **`10/10`** | **PASS** | `36.1 s` | `False` | **`0`** | `10/10` | `75.9 cm` | `116 / 903` |
| `hard` *(blind turns)* | `7` | **`10/10`** | **PASS** | `27.6 s` | `False` | **`0`** | `10/10` | **`9.9 cm`** | `28 / 691` |

- **100% completion (`5/5` seeds)** with **zero false starts** and **zero gate pillar collisions** across both `standard` and blind-corner `hard` courses; `standard` runs complete strictly forward (`0` reverse frames), while `hard` blind corners cleanly engage map-assisted `SEARCH_REVERSE` without vertigo loops.

### 6.3 Phase 2B 2-Car Competition & Combined Verification Summary
- **Automated Phase 2 Suite (`pytest -m phase2`)**: **`54 passed, 0 failed` (`100%`)** covering print-pack 53-marker decode, simulator ArUco + `solvePnP`, traffic light, passive & closed-loop 2D SLAM, tight-corner pass confirmation, car-to-car rigid collisions, markerless & ArUco rival detection, overtaking hold/boost, deadlock-breaking `STUCK_RECOVERY`, `/race` FastAPI spectator endpoints, full 2-car 10-gate race + `race_summary.json`, and localhost Android USB relay pass-through.
- **Combined Phase 2 + Shared Suite (`pytest -m "phase2 or shared"`)**: **`109 passed, 0 failed` (`100%`)** (`170` total tests across `12` modules in the repository).
