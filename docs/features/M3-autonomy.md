# M3: Autonomous Driving Algorithm (Contrast Lane Perception + Pure Pursuit)

## 1. Plan
- **Goal**: Build Component 2 (`src/autonomy/`) with surface-agnostic OpenCV contrast-based perception (detecting both the dashed centerline and solid left/right borders across `dark_mat`, `pink_board`, and `white_board`), frame quality gating, Pure Pursuit steering, and dynamic curvature-based speed control — plus overlay border visualization and a repeatable simulator + real-video benchmark.
- **Contracts**:
  - `LaneState` extended (backwards-compatibly) with `left_border_points`, `right_border_points`, `curvature`, and `lookahead_offset`.
  - `ContrastLanePerception(Perception)`: `process(frame: Frame) -> LaneState` (surface-agnostic local contrast polarity, bottom-up lane tracking ignoring adjacent loops & yellow/red decor, bad-frame rejection).
  - `PurePursuitController(Controller)`: `compute(state: LaneState, dt: float) -> ControlCommand` (Pure Pursuit steering + dynamic speed modulation + safe bad-frame coast/stop).
  - `OverlayRenderer` draws solid left/right borders (cyan with dark outline) alongside the yellow centerline.
- **Files**:
  - `src/core/models.py` (optional border/curvature/lookahead fields on `LaneState`)
  - `src/telemetry/overlay.py` (draw detected left/right borders)
  - `src/telemetry/passive.py` (wire real M3 perception + controller as default in CLI)
  - `src/autonomy/perception.py`, `src/autonomy/control.py`, `src/autonomy/benchmark.py`, `src/autonomy/__init__.py`
  - `tests/test_autonomy.py`
- **Subtasks**:
  - [x] Extend `LaneState` and `OverlayRenderer` to carry and display left/right borders cleanly.
  - [x] Implement `ContrastLanePerception` (Frame Quality Gate, auto-polarity local horizontal contrast, bottom-up 3-track centerline + left/right border tracker).
  - [x] Implement `PurePursuitController` (adaptive lookahead Pure Pursuit steering, curvature-adaptive dynamic speed, safe invalid-frame fallback).
  - [x] Implement closed-loop simulator & passive real-video benchmark (`py -m src.autonomy.benchmark`) and live autonomous simulator demo (`py -m src.autonomy.demo_sim`), visually verified on real `20261108*.mp4` + `raw.mp4` and simulated tracks.
  - [x] Add comprehensive `pytest` suite (`tests/test_autonomy.py`) verifying >= 1 full lap in < 60s with 0 off-track across all 3 tracks and 3 themes, plus bad-frame resilience.
- **Done Criteria & Edge Cases**:
  - Autonomous closed-loop drives >= 1 full lap in < 60s with 0 off-track on `c_circuit`, `oval_hairpin`, and `figure_s` across `dark_mat`, `pink_board`, and `white_board`.
  - Passive overlay visually tracks centerline and borders on real dark-mat (`1080p`) and pink-board (`360p`) videos at >= 30 FPS.
  - Handles black frames, motion blur, dash gaps, red-white curbs, yellow rumble strips, single-border turns, and adjacent track loops without crashing or steering spikes.

## 2. Result & Verification
- **Built**:
  - `src/core/models.py` + `src/telemetry/overlay.py`: Added `left_border_points`, `right_border_points`, `curvature`, and `lookahead_offset` to `LaneState`; updated `OverlayRenderer` to draw cyan outlined solid borders alongside the yellow dashed centerline.
  - `src/autonomy/perception.py`: Surface-agnostic `ContrastLanePerception` with auto-polarity local horizontal contrast (`bright_on_dark` vs. `dark_on_light`), saturation suppression (ignoring yellow strips & distinguishing red-white curbs from neutral asphalt centerlines), bottom-up peak chaining with pixel-level dashed-vs-solid classification, and centerline+border fusion.
  - `src/autonomy/control.py`: `PurePursuitController` with speed-adaptive lookahead, geometric Pure Pursuit steering, curvature- and steering-adaptive dynamic speed control, and safe coast/stop fallback on invalid frames.
  - `src/autonomy/benchmark.py` + `src/autonomy/demo_sim.py` + `src/telemetry/passive.py`: Closed-loop multi-track/multi-theme benchmark, live High-DPI autonomous simulator demo, and default M3 wiring in `PassiveRunner`.
- **Benchmarks**:
  - **Simulator (30s closed-loop, 3 tracks x 3 themes)**: `0/750` off-track on **all 9 combinations**, mean absolute lateral offset `0.046 – 0.080` of half-lane width, `>= 2.0 laps/min`, `~98–118 FPS`.
  - **Real FPV Videos (visual verification)**: Accurately tracks yellow centerline + cyan solid borders across both `raw.mp4` (pink board) and `2026110811243200.mp4` (dark mat, including yellow rumble strips and severely motion-blurred turning frames).
- **Tests**: `pytest -v` -> `41 passed` (10 core + 13 simulator + 6 telemetry + 12 autonomy including multi-track/theme closed-loop races and motion-blur + black-frame dropout survival).

## 3. Delay Compensation & Full-Lock Cornering Checkpoint
- **Smith Predictor (Forward Pose Prediction)** (`src/autonomy/control.py`, `configs/controller.yaml`):
  - Maintains a rolling command history (`_cmd_history`) covering the measured WiFi/RTSP loop delay (`delay_compensation_s = 0.40 s`, `delay_comp_gain = 0.80`, `predicted_max_speed_mps = 0.75`).
  - On each frame, integrates in-flight `(wheel, speed)` commands via a midpoint bicycle model from `(0, 0, 0)` (zero cumulative drift) and transforms the delayed lookahead target `(ld, x_obs)` into the car's predicted current frame `(s_eff, x_eff)` before computing Pure Pursuit curvature (`2 * L * sin(alpha) / ld_eff`).
  - Added `notify_executed_command(cmd)` (wired in `src/app/engine.py` and `src/car/runner.py`) so the predictor always integrates the actual post-scaling speed (after Web UI `auto_speed_pct` and `car_calibration.yaml` `speed_scale`), preventing phantom yaw over-prediction at lower speeds.
- **Full-Lock 90° Corner Authority + Calm Straights**:
  - Real white-board recordings (`172316`, `172455`) revealed that `L = 0.04 m` with `lookahead = 0.24..0.38 m` and `steering_gain = 1.0` mathematically capped steering at `~67%` / `~33%` even on 90° turns.
  - Tuned `steering_gain = 2.8`, `heading_gain = 0.06`, `steer_expo = 0.50`, `steer_ema_alpha = 0.45`, `steer_rate_limit = 260.0`, and delay-aware speed bounds `min_speed_pct = 38%`, `max_speed_pct = 70%`.
  - On real 90° board turns, peak wheel authority increased from `66%`/`33%` to **`96.3%` right / `4.4%` left** while keeping straights calm (`<= 8.7%` deviation).
- **Verification**:
  - **400 ms Simulator (5 tracks, fast `0.75 m/s` & slow `0.40 m/s` cars, 280–400 ms latency, blur + 4% black frames)**: **`0` off-track frames**, mean lateral offset `0.07–0.10`.
  - **Physical Track (hand-drawn tight home board)**: Cleanly clears corners at `40–60%` speed with minimal exits; slight overshoot only at `80–100%` on tight corners.
  - **Automated Suite**: `pytest -v` -> **`70 passed`** (including `test_smith_predictor_counter_steers_in_flight_turn_commands` and `test_sharp_90_deg_corner_reaches_full_steering_lock_and_syncs_executed_speed`).

## 4. Sharp 14 cm Track Structural Fixes & Tuning (`exp/sharp-track-optimization`)
- **Non-Parameter Structural Fixes** (found via failure-strip inspection on the calibrated 1:1 `3.0×6.5 cm` car & `14 cm` lab tracks at `400 ms` delay):
  1. **Lone solid-border-as-centerline swap** (`src/autonomy/perception.py`, `_assign_lane_roles`): when only a single solid/curb line remains visible (both `left_b` and `right_b` `None`), previously `(True) ^ (True)` evaluated `False` and mislabeled the outer border as the centerline. Now classifies it strictly as `left_b` or `right_b` via diagonal sweep slope (`x_top - x_bottom > 8 px` → left, `< -8 px` → right, else `prior_cx`).
  2. **Board-edge step rejection** (`src/autonomy/perception.py`, `_compute_contrast_map`): switched `dark_on_light` response from `max(0, bg - gray)` to `cv2.morphologyEx(gray_f, cv2.MORPH_BLACKHAT, ellipse(15, 15))` so one-sided physical cardboard-to-floor edges are suppressed while thin drawn lines remain crisp (`100%` valid frames on `183628`/`183733` at `145–156 FPS`, `77.2%` on `raw.mp4` at `163 FPS`).
  3. **Smith Predictor sign-lock guard** (`src/autonomy/control.py`): when the camera clearly sees the road off to one side (`|lookahead| > 0.30` or `|x_obs| > 0.06`), prediction may damp `x_eff` to `0.0` but never flip its sign into the opposite ditch.
  4. **Blind-apex hairpin coast recovery** (`src/autonomy/control.py`): added `hairpin_coast_frames = 12` (`0.48 s`). When `rejection_reason == "lane_lost"` during a committed turn (`|wheel - 50| >= 30`), holds lock at gentle crawl speed (`max(min_speed_pct * 0.75, speed * 0.94)`) so the nose swings back onto the lane; straights and `black_or_flat_frame` still fail-safe stop at `max_invalid_coast_frames = 5`.
  5. **Renderer speedup** (`src/simulator/renderer.py`): pre-generated an 8-frame `int16` Gaussian noise pool in `FpvRenderer.__init__`.
- **Tuned `P2` Parameters** (`configs/controller.yaml`): `max_steer_deg: 19.0`, `predicted_max_speed_mps: 0.40`, `lookahead_min_m: 0.16`, `lookahead_max_m: 0.24`, `lookahead_lateral_scale_m: 0.24`, `steering_gain: 2.4`, `heading_gain: 0.08`, `steer_expo: 0.45`, `min_speed_pct: 28.0`, `max_speed_pct: 65.0`, `speed_curvature_gain: 2.2`, `speed_steer_gain: 1.8`, `speed_heading_gain: 1.5`, `delay_compensation_s: 0.40`, `delay_comp_gain: 0.65`.
- **True-Meter Smith Predictor Anti-Zigzag Fix (`CH04`)** (`src/autonomy/control.py`, `configs/controller.yaml`):
  - **Root cause of straight-line `0 ↔ 100` zigzag & low-speed inward corner exits**: `lookahead_lateral_scale_m = 0.24` (plus large `heading_gain = 0.08` and `lateral_centering_gain = 0.06`) inflated `x_obs` to ~2.5× the true camera ground-plane coordinates (`Z ≈ 0.148 m`, `X_half ≈ 0.142 m` at `h = 3 cm`, `88°` HFOV, `lookahead_row_ratio = 0.34`), while the Smith Predictor integrated in 1× physical meters and was scaled by `delay_comp_gain = 0.65` — cancelling only ~26% of the 400 ms delay. On top of that, the sign-lock guard (`|look| > 0.30 or |x_obs| > 0.06`) blocked normal counter-steering across zero on straights and gentle curves.
  - **Fix**: Aligned `(lookahead_min_m, lookahead_max_m) = 0.148 m` and `lookahead_lateral_scale_m = 0.142 m` with true camera ground geometry, set `delay_comp_gain = 1.0`, lowered straight-line gains (`steering_gain = 1.35`, `lateral_centering_gain = 0.030`, `heading_gain = 0.012`, `steer_expo = 0.48`), shifted extra heading turn-in strictly inside real corners (`eff_heading_gain = heading_gain + 0.072 * corner_intensity * corner_turnin_gain`), and restricted the sign-lock guard strictly to extreme hairpins (`|lookahead| > 0.80`).
  - **Verification (400 ms delay)**: `0` off-track on `c_circuit` (60/80/100%, `lat = 0.123–0.196`, `sw = 4–17`), `lab_c_sharp` (60/80%, `lat = 0.176–0.202`, `sw = 4–7`; 100% dropped from `50 → 25` off-track), `gp_serpentine` (80/100% 60s, `lat = 0.078–0.146`), and `c_circuit` 80% stayed `0` off-track across `300 ms` and `500 ms` delay mismatch. `66/66` fast `pytest` tests passed.
- **Dec 21 Real Lab Board Fixes (Self-Oscillation & Inner-Curve Perception)** (`src/app/engine.py`, `src/car/runner.py`, `src/autonomy/control.py`, `src/autonomy/perception.py`, `configs/controller.yaml`):
  - **Real wall-clock `dt` & AutoDelay cap** (`engine.py`, `runner.py`): replaced hardcoded `dt = 1 / source.fps` (`0.04s`) with measured per-frame wall-clock `loop_dt` (`~0.055s` at 17–18 FPS, which had been stretching the Smith Predictor window by +45%); subtracted `80 ms` cold-start motor stiction when `measured_s > 0.35 s` and capped auto-delay compensation at `0.48 s`.
  - **Unconditionally stable Smith Predictor** (`control.py`, `controller.yaml`): reduced `delay_comp_gain` (`1.0 → 0.55`), `steering_gain` (`1.35 → 1.20`), and raised `corner_turnin_gain` (`0.55 → 0.65`) so internal Smith feedback gain stays `< 1.0` even when a real car moves slower than `0.40 m/s` (eliminated `1.2 s` straight-line self-oscillation on `140042`: `ptp` dropped `65.8 → 16.4` at `0.50 s` delay with zero center crossings).
  - **Inner-curve perception fixes** (`perception.py`): prefer lower-half chains (`y_bottom >= 0.48 * roi_h`) and ignore 2–3 pt edge-clipped specks; close the `fill_ratio ∈ (0.84, 0.88)` solid-border dead zone (`> 0.84 and gaps <= 2 → solid`); block backward corner-extension hooks opposite to an existing bend (`|curve_dx| > 22 px`); require vertical overlap (`>= -8 px`) when pairing solid borders.
- **Dec 24 Healthy Lab Car Calibration (`בניה`) & High-Speed Stability (`3_SMOOTH_SAFE`)** (`src/simulator/physics.py`, `src/autonomy/control.py`, `configs/controller.yaml`):
  - **Measured real-world physics from 20 synced `overhead.mp4` + `original.mp4` recordings**: after `exp/low-latency` (`a3fdf7f`), in-motion E2E loop delay dropped to **`~220–240 ms` (6 frames @ 25 FPS, `r = 0.87–0.91`)** on both cars; healthy car (`בניה`) runs at **`0.66–0.79 m/s` @ 60%** (`max_speed_mps ≈ 0.85 m/s`, **2–2.5× faster** than user's worn car `0.38–0.44 m/s`) with tighter turning (`R_p25 = 9.4–11.5 cm`, `max_steer_deg ≈ 21.5°`, **3.3× faster yaw rate**).
  - **Simulator updated**: `max_speed_mps = 0.85`, `max_steer_deg = 21.5`, `throttle_tau_s = 0.11`, `steer_tau_s = 0.06`, `command_latency_steps = 6` (`sim_delay_ms = 240`).
  - **Controller upgraded**: decoupled fixed camera ground lookahead (`lookahead_min_m = 0.148 m` for 1:1 Smith Predictor transform) from speed-adaptive Pure Pursuit denominator (`lookahead_max_m = 0.308 m`, growing on high-speed straights to damp zigzag and shrinking inside corners for full lock), added early lookahead corner braking (`speed_lookahead_gain = 1.6`), and aligned defaults (`delay_compensation_s = 0.24`, `delay_comp_gain = 0.65`, `predicted_max_speed_mps = 0.75`, `min/max_speed_pct = 22/58`).
  - **Benchmark (6-scenario fast+slow matrix)**: off-track frames slashed **`844 → 1` (99.88% reduction)**, total laps **`7 → 10`** (`4.0 laps/min` on `c_circuit` and `lab_c_sharp` at 70% & 100%, `0` off-track on `gp_serpentine` at `0.30 m/s`, and `0` off-track on the slow `0.40 m/s` car).
- **Dec 24 Turn-Authority Fix for `weak_in_turns` & Slower Cars** (`src/app/engine.py`, `src/autonomy/control.py`, `configs/controller.yaml`):
  - **Root cause**: `notify_executed_command(cmd)` was receiving the post-corner-boost throttle (`~55%` instead of `~25%`), causing the Smith Predictor (`predicted_max_speed_mps = 0.75`) to hallucinate 2–3× ground speed mid-corner and collapse full-lock steering (`sat%` dropped from `42.6%` to `5–15%` across `אביה_ישן` and `מבשר`).
  - **Fix**: feed pre-boost `unboosted_cmd` to `notify_executed_command()`, automatically call `controller.set_predicted_max_speed(0.38)` when `active_cal.weak_in_turns` is enabled (keeping `0.75` for fast cars like `בניה`), fade `ld_pp` straight damping cleanly above `corner_signal = 0.35`, increase corner `lock_taper` (`0.25 → 0.40`), and raise `steering_gain` (`1.15 → 1.25`) + `corner_turnin_gain` (`0.70 → 0.80`).
  - **Verification**: on real failed runs `182928`/`183014`/`193134`/`193446`, `sat%` recovered from `8–15%` to `31–43%` (hitting `100%`/`0%` on missed turns while straights stayed calm); in sim, `0` off-track on `c_fast100/70`, `lab_f70`, `gp_f100`, `c_slow100`, and `lab_s100`.
