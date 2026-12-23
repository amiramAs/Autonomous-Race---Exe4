# M4.1: Physical WiFi RC Car Adapter (RTSP + UDP Heartbeat)

## 1. Plan
- **Goal**: Build Component 4 (`src/car/`) implementing low-latency RTSP video reception and ~20Hz UDP heartbeat control compatible with the reference `naomital/my-car-control` firmware, with automatic fail-safe stop and zero changes to M3 autonomy code.
- **Contracts**:
  - `CarProtocolConfig` + `command_to_bytes(ControlCommand)` + `build_udp_packet(steer_byte, throttle_byte) -> bytes` (16-byte packet: byte 9 steering, byte 10 throttle, byte 14 XOR checksum of bytes 9,10,11).
  - `WifiCarActuator(CarActuator)`: UDP sender + background ~20Hz heartbeat thread + immediate stop burst (`0x80, 0x80`) on `stop()`, `close()`, or exception.
  - `RtspVideoSource(VideoSource)`: background latest-frame reader thread draining OpenCV capture buffer to prevent RTSP latency buildup, with stream-timeout detection.
  - `RealCarRunner` CLI (`py -m src.car.runner`): wires `RtspVideoSource` + `ContrastLanePerception` + `PurePursuitController` + `OverlayRenderer` + optional `RaceRecorder` + `WifiCarActuator`, with instant `Space` Emergency Stop and `G` arm/disarm toggle.
- **Files**:
  - `src/car/protocol.py`, `src/car/actuator.py`, `src/car/video_source.py`, `src/car/runner.py`, `src/car/__init__.py`
  - `tests/test_car.py`
- **Subtasks**:
  - [x] Implement 16-byte UDP packet builder, XOR checksum, and normalized `ControlCommand` -> firmware byte mapping (`protocol.py`).
  - [x] Implement `WifiCarActuator` with 20Hz heartbeat thread and fail-safe stop bursts (`actuator.py`).
  - [x] Implement threaded latest-frame `RtspVideoSource` with timeout safety (`video_source.py`).
  - [x] Implement `RealCarRunner` CLI with safe standby/arm toggle, `Space` emergency stop, and optional recording (`runner.py`).
  - [x] Write automated offline tests in `tests/test_car.py` using a real localhost UDP socket and fake slow/fast capture source (no physical car required).
- **Done Criteria & Edge Cases**:
  - Exact byte match against `naomital/my-car-control` (`center=0x80`, `stop=0x80`, checksum `b[9]^b[10]^b[11]`).
  - Localhost UDP test verifies 20Hz heartbeat transmission, immediate command dispatch, and guaranteed neutral stop packet on exception/exit.
  - Threaded RTSP reader drops stale buffered frames and returns latest frame with timeout returning `None`.

## 2. Result & Verification
- **Built**:
  - `src/car/protocol.py`: `CarProtocolConfig`, `command_to_bytes`, `build_udp_packet`, `build_stop_packet` matching `naomital/my-car-control` (`172.16.11.1:23458`, 16-byte packet, XOR checksum on bytes 9,10,11).
  - `src/car/actuator.py`: `WifiCarActuator(CarActuator)` with background ~20Hz UDP heartbeat thread, immediate send on change, and fail-safe neutral stop bursts on `stop()`, `close()`, or crash.
  - `src/car/video_source.py`: `RtspVideoSource(VideoSource)` with background latest-frame draining thread preventing OpenCV RTSP buffer lag and clean timeout/disconnect detection.
  - `src/car/runner.py`: `RealCarRunner` CLI (`py -m src.car.runner`) starting in safe `STANDBY` (`G` to arm/disarm, `Space` instant E-Stop, `--dry-run`, `--output` synchronized recording).
  - `src/car/calibration.py` + `configs/car_calibration.yaml`: YAML calibration loader/saver (`steering_center` trim, min/max lock, `invert_steering`/`invert_throttle`, `throttle_min_forward` deadzone, `throttle_max_forward` cap, and `speed_scale`).
  - `src/car/calibrate.py`: High-DPI interactive hardware sanity-check & calibration CLI (`py -m src.car.calibrate`) supporting live RTSP view or `--no-video` UDP-only mode and one-key `K` YAML saving.
- **Tests**: `pytest tests/test_car.py -v` -> `6 passed in 1.10s` (UDP protocol/checksum, localhost 20Hz heartbeat & crash fail-safe stop, threaded latest-frame RTSP dropping, runner standby/recording, and YAML calibration roundtrip + speed scaling).
- **Next (M4.3)**: KISS Smartphone Web App (`src/app/`) after live physical car tests.

## 3. Low-Latency RTSP Pipeline, Delay Measurement & Web Control Updates
- **Direct FFmpeg Low-Latency RTSP Backend (`src/car/video_source.py`)**:
  - Replaced default multi-threaded OpenCV H.264 decoding (`850–900 ms` UDP / `1,568 ms` TCP video lag) with a direct single-threaded `ffmpeg` stdout pipe (`backend="auto"` with automatic fallback to OpenCV UDP/TCP): `-err_detect ignore_err -fflags nobuffer -flags low_delay -threads 1 -max_delay 0 -rtsp_transport udp -fps_mode passthrough -flush_packets 1`.
  - Waits for the first IDR frame in `open()` (`first_frame_timeout_s = 6.0 s`) and terminates the subprocess before closing stdout/stderr pipes to prevent Windows `FileIO` close deadlocks.
  - Slashed measured real-car glass-to-glass video delay to **`230–303 ms`** (`3.3x` faster than OpenCV UDP, `5.8x` faster than TCP).
- **Interactive Delay Measurement Tool (`src/car/measure_delay.py`)**:
  - Visual millisecond reference clock (`SS.mmm` + 100 ms blocks) beside live RTSP feed (`SPACE` freezes & saves PNG snapshot; `B`/`L`/`T` toggle backend, low-latency, and UDP/TCP live).
  - Optional `--motor-test` mode measuring full UDP -> motor -> RTSP end-to-end latency with adaptive `MotionSpikeDetector` and automatic safety stop (measured `~380–450 ms` E2E on pool cars).
- **Web App & Simulator Responsiveness (`src/app/`, `src/simulator/physics.py`)**:
  - Immediate zero-ramp UDP dispatch inside `set_manual_input()` for `REAL • MANUAL` mode, plus resilient RTSP hiccup recovery/auto-reconnect in `_loop_real_car()`.
  - Added live **Simulated Delay (`sim_delay_ms`: `100–1000 ms`, default `400 ms`)** slider and presets to the Web Simulator UI (`CarPhysics.set_command_latency_steps()`).
  - **Auto-Delay Startup Pulse (`measure_startup_delay_s`)**: Automatically runs one short forward pulse at the start of every real-car autonomous run (toggleable via `Auto-Measure Delay on Start`, default ON) and dynamically adapts `PurePursuitController`'s delay-compensation buffer (`delay_compensation_s` / frame count) to the active car.
  - **Web Steering Calibration & Per-Car Presets (`configs/cars/*.yaml`)**: Interactive steering byte tester (`POST /api/car/calibration/test`, motor stays at neutral `0x80`), one-click Left / Center / Right limit capture + Invert toggle, and named preset save/load selector (`POST /api/car/calibration/save`) for rotating lab cars.
  - **Default Recording ON for Real Car Mode**: Switching Web UI to `Real Car` automatically enables session recording (`original.mp4`, `overlay.mp4`, `commands.csv`).
- **PC-Side Low-Latency Pipeline (`exp/low-latency`)**:
  - Verified live against `172.16.11.1` (`rtsp_demo`) that `/live/ch00_1` is the only active RTSP stream (`H.264 Baseline`, `1280x720`, `24.96 FPS`, `~1.9 Mbps`, `GOP=25`, `has_b_frames=0`, no `SET_PARAMETER` / sub-stream).
  - Vectorized `ContrastLanePerception` (`_LineChain.xs_at_ys`, cached sorted coordinates, `cv2.dilate` row-max, single HSV conversion, Python scalar clamping) — reduced live `perception + control` time from **`25.4 ms` median (`48.1 ms` max)** down to **`6.3–9.0 ms` median (`16.7 ms` max)** with identical output (`< 1e-6`).
  - Offloaded `OverlayRenderer`, `RaceRecorder`, and Web JPEG encoding to a dedicated background thread (`real-postproc-worker`) in `AppSessionManager._loop_real_car()` with clean flush-and-close on stop so disk/UI work never blocks `perception -> control -> UDP` dispatch.
  - Added fast-probe & `fast_bilinear` scaling flags to `build_ffmpeg_pipe_cmd()` (`-flags2 fast -probesize 32768 -analyzeduration 200000 -sws_flags fast_bilinear`), cutting RTSP startup time from `~2.5–3.5 s` to `~1.5–1.7 s`.
- **Tests**: `pytest tests/test_car.py tests/test_app.py -v` -> **`22 passed`**.
