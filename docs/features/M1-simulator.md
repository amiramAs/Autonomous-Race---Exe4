# M1: FPV Race-Mat Simulator

## 1. Plan
- **Goal**: Build a fast, realistic Python+OpenCV FPV simulator matching both real track families (`dark_mat` and `pink_board`/`white_board`), exposing exact `GroundTruth`, headless fast mode, optional perturbations, and interactive manual keyboard driving.
- **Contracts**:
  - `FpvSimulator` implements `VideoSource` (`read() -> Frame`) and `CarActuator` (`send(ControlCommand)`), plus `step(cmd) -> (Frame | None, GroundTruth)` and `get_ground_truth() -> GroundTruth`.
  - Normalized inputs: `wheel in [0, 100]` (`50` straight, `<50` left, `>50` right), `speed in [0, 100]` (`0` stop, `100` max forward).
  - Track themes: `dark_mat`, `pink_board`, `white_board`.
- **Files**:
  - `configs/tracks/c_circuit.yaml`, `configs/tracks/oval_hairpin.yaml`, `configs/tracks/figure_s.yaml`
  - `src/core/display.py`
  - `src/simulator/track.py`, `src/simulator/physics.py`, `src/simulator/renderer.py`, `src/simulator/env.py`, `src/simulator/manual.py`, `src/simulator/__init__.py`
  - `tests/test_simulator.py`
- **Subtasks**:
  - [x] Track spline loader with periodic Gaussian smoothing, Ground Truth projection/lap counter, and cusp-free 3-theme high-res mat generator.
  - [x] RC bicycle physics engine tuned to mini RC car limits (`0.75 m/s`, `20 deg` max steer, first-order lag, configurable command latency).
  - [x] Perspective FPV camera renderer (16:9 `640x360`, low mount, ~52% horizon classroom backdrop, optional turn motion blur / brightness jitter / black frames).
  - [x] `FpvSimulator` environment (real-time + headless fast mode + top-down debug view) and High-DPI 1:1 hold-to-drive manual keyboard driver (`py -m src.simulator.manual`) with live speed adjustment and live theme cycling.
- **Done Criteria & Edge Cases**:
  - All unit & integration tests pass in `pytest`, including physical drivability verification (`min_track_radius >= 1.10 * car_min_turn_radius`) across all 3 tracks.
  - Visual inspection of rendered `dark_mat`, `pink_board`, and `white_board` FPV frames + top-down layouts confirms realistic match to sample videos.

## 2. Result & Verification
- **Built**:
  - `src/simulator/track.py` (`Track` with closed Catmull-Rom + periodic Gaussian smoothing, Ground Truth projection, cusp-free 3-theme rendering, and top-down minimap) and 3 YAML tracks (`c_circuit.yaml` default matching classroom layout, `oval_hairpin.yaml`, `figure_s.yaml`).
  - `src/simulator/physics.py` (`CarPhysics` kinematic bicycle model tuned to realistic mini RC turning radius `~0.385 m` and `0.75 m/s` max speed, with FIFO command delay).
  - `src/simulator/renderer.py` (`FpvRenderer` 3x3 ground-plane homography, 360° indoor classroom horizon backdrop, optional yaw motion blur / exposure jitter / noise / black-frame dropout).
  - `src/simulator/env.py` (`FpvSimulator` implementing `VideoSource` + `CarActuator`, lap counter, headless mode, live theme cycling).
  - `src/simulator/manual.py` + `src/core/display.py`: Windows Per-Monitor High-DPI 1:1 HUD (`WINDOW_AUTOSIZE`), real-time hold-to-drive controls with automatic return to `0%` throttle / `50%` steering on release, live speed cap adjustment (`+`/`-`, `1`–`9`, `0`, `--speed`), and live theme toggle (`T`).
- **Tests**: `pytest -v` -> `23 passed in 3.39s` (10 core contract tests + 13 simulator tests including physical turn-radius drivability across all 3 tracks and manual auto-zero controls).
- **Notes / Limits**: Hold-to-drive uses Win32 `GetAsyncKeyState` on Windows (safe no-op fallback on other OSes); `c_circuit.yaml` is the default track for manual runs.
