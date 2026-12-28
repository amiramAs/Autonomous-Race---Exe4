# M1: FPV Race-Mat Simulator

## 1. Plan
- **Goal**: Build a fast, realistic Python+OpenCV FPV simulator matching both real track families (`dark_mat` and `pink_board`/`white_board`), exposing exact `GroundTruth`, headless fast mode, realistic indoor optics/scenery, and interactive manual keyboard driving.
- **Contracts**:
  - `FpvSimulator` implements `VideoSource` (`read() -> Frame`) and `CarActuator` (`send(ControlCommand)`), plus `step(cmd) -> (Frame | None, GroundTruth)` and `get_ground_truth() -> GroundTruth`.
  - Normalized inputs: `wheel in [0, 100]` (`50` straight, `<50` left, `>50` right), `speed in [0, 100]` (`0` stop, `100` max forward).
  - Track themes: `dark_mat`, `pink_board`, `white_board`.
- **Files**:
  - `configs/tracks/c_circuit.yaml`, `configs/tracks/lab_c_sharp.yaml`, `configs/tracks/gp_serpentine.yaml`
  - `src/core/display.py`
  - `src/simulator/track.py`, `src/simulator/decorations.py`, `src/simulator/world_props.py`, `src/simulator/physics.py`, `src/simulator/renderer.py`, `src/simulator/env.py`, `src/simulator/manual.py`, `src/simulator/__init__.py`
  - `src/simulator/assets/rc_car_top.png`
  - `tests/test_simulator.py`
- **Subtasks**:
  - [x] Track spline loader with periodic Gaussian smoothing, 1:1 physical scaling (`13 cm` road width), Ground Truth projection + strict `>1`-wheel off-track judging, lap counter, 3-theme mat generator, GP floor artwork (`decorations.py`), and top-down RC car sprite minimap.
  - [x] RC bicycle physics engine calibrated to measured lab RC cars (`3.0x6.5 cm` body, `4.0 cm` wheelbase, `0.85 m/s` max speed, `21.5 deg` max steer, first-order lag, live-adjustable command latency defaulting to `6` steps / `240 ms` at `25 FPS`).
  - [x] Perspective FPV camera renderer (`640x360`, `H=3.0 cm`, `88 deg` HFOV, `-0.8 deg` pitch / ~51.3% horizon, 360° classroom backdrop, randomized 3D roadside props & floor glare/shadows via `world_props.py`, progressive distance blur, vignette, barrel distortion LUT, chroma softness, fused SIMD uint8 pipeline).
  - [x] `FpvSimulator` environment (real-time + headless fast mode + top-down debug view) and High-DPI 1:1 hold-to-drive manual keyboard driver (`py -m src.simulator.manual`) with live speed adjustment and live theme cycling.
- **Done Criteria & Edge Cases**:
  - All simulator unit & integration tests pass in `pytest`, including multi-wheel off-track checks, 3D scenery clearance (props never overlap road), and manual auto-zero controls.
  - Visual inspection of rendered `dark_mat`, `pink_board`, and `white_board` FPV frames + top-down layouts confirms realistic match to sample videos.

## 2. Result & Verification
- **Built**:
  - `src/simulator/track.py` + `src/simulator/decorations.py` + `src/simulator/assets/rc_car_top.png`: Closed Catmull-Rom + periodic Gaussian smoothing, automatic 1:1 physical scaling (`target_road_width_m = 0.13 m`), `count_wheels_outside()` (`>1` wheel outside road triggers `is_off_track`), 3 visual themes (`dark_mat`, `pink_board`, `white_board`), `gp_mat` artwork (pond, parking bay, tire barriers, chevrons, checkered start), and real-car top-down sprite minimap across 3 tracks (`c_circuit.yaml`, `lab_c_sharp.yaml`, `gp_serpentine.yaml`, replacing early `oval_hairpin`/`figure_s` prototypes).
  - `src/simulator/physics.py`: `CarPhysics` kinematic bicycle model calibrated to healthy physical lab car (`car_width_m=0.03`, `car_length_m=0.065`, `wheelbase_m=0.04`, `max_speed_mps=0.85`, `max_steer_deg=21.5`, `throttle_tau_s=0.11`, `steer_tau_s=0.06`, `command_latency_steps=6` / `240 ms`, live `set_command_latency_steps()`).
  - `src/simulator/renderer.py` + `src/simulator/world_props.py`: `FpvRenderer` calibrated to real FPV camera (`H=3.0 cm`, `88 deg` HFOV, `pitch=-0.8 deg`), 360° classroom panorama, randomized 3D roadside props (`close_legs`, `person_far`, `office_chair`, `table`, `tree`, `backpack`), overhead floor glare & room shadows, progressive distance blur + vignette fused into one SIMD uint8 pass, fixed-point `CV_16SC2` barrel distortion LUT (~2.8x rendering speedup), and pre-generated Gaussian noise pool.
  - `src/simulator/env.py` + `src/simulator/manual.py` + `src/core/display.py`: `FpvSimulator` (`VideoSource` + `CarActuator`, `randomize_scenery` on reset, headless mode, live theme cycling) and Windows High-DPI 1:1 hold-to-drive manual CLI (`py -m src.simulator.manual`).
- **Tests**: `tests/test_simulator.py` -> **`20 passed`** (covering tracks, themes, 12 cm scaling, multi-wheel off-track, physics latency, 3D scenery clearance, barrel/optics rendering, sprite minimap, and manual auto-zero controls).
- **Notes / Limits**: Hold-to-drive uses Win32 `GetAsyncKeyState` on Windows (safe no-op fallback on other OSes); `c_circuit.yaml` is the default track for manual runs.
