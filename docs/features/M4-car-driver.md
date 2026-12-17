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
