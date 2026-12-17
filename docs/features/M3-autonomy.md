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
