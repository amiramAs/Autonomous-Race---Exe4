"""Offline unit and integration tests for Component 4: WiFi RC Car Adapter (UDP + RTSP)."""

from __future__ import annotations

import os
import shutil
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.car import (
    CarCalibration,
    CarProtocolConfig,
    RealCarRunner,
    RtspVideoSource,
    WifiCarActuator,
    build_ffmpeg_pipe_cmd,
    build_ffmpeg_rtsp_options,
    build_stop_packet,
    build_udp_packet,
    command_to_bytes,
    load_car_calibration,
    save_car_calibration,
)
from src.car.measure_delay import MotionSpikeDetector, compute_frame_diff, measure_startup_delay_s, render_clock_panel
from src.core import ControlCommand


class _FakeCapture:
    """In-memory VideoCapture substitute for deterministic offline RTSP reader tests."""

    def __init__(self, frames: list[np.ndarray], delay_s: float = 0.005, fps: float = 25.0) -> None:
        self._frames = frames
        self._delay_s = delay_s
        self._fps = fps
        self._idx = 0
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        img = self._frames[self._idx]
        self._idx += 1
        return True, img

    def release(self) -> None:
        self._opened = False


def test_udp_packet_matches_reference_protocol_and_xor_checksum() -> None:
    cfg = CarProtocolConfig()

    # Neutral stop packet must match BASE_PACKET exactly
    stop_pkt = build_stop_packet(cfg)
    assert len(stop_pkt) == 16
    assert stop_pkt == bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")

    # Custom steering + throttle -> verify offsets & XOR checksum (b[9] ^ b[10] ^ b[11])
    pkt = build_udp_packet(0x90, 0x8A, cfg)
    assert pkt[9] == 0x90
    assert pkt[10] == 0x8A
    assert pkt[11] == 0x80
    assert pkt[14] == (0x90 ^ 0x8A ^ 0x80)


def test_command_to_bytes_mapping_and_inversions() -> None:
    cfg = CarProtocolConfig()

    # Neutral stop
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=0.0), cfg) == (0x80, 0x80)
    # Full left & full right
    assert command_to_bytes(ControlCommand(wheel=0.0, speed=0.0), cfg)[0] == cfg.steering_min
    assert command_to_bytes(ControlCommand(wheel=100.0, speed=0.0), cfg)[0] == cfg.steering_max
    # Max forward & max reverse
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=100.0), cfg)[1] == cfg.throttle_max_forward
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=-100.0), cfg)[1] == cfg.throttle_max_reverse
    assert cfg.throttle_max_reverse < cfg.throttle_min_reverse < cfg.throttle_stop
    # Deadzone around 0 returns exact neutral stop
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=-0.3), cfg)[1] == cfg.throttle_stop
    # Mid reverse interpolates linearly between min_reverse and max_reverse
    mid_rev = command_to_bytes(ControlCommand(wheel=50.0, speed=-50.0), cfg)[1]
    assert cfg.throttle_max_reverse < mid_rev < cfg.throttle_min_reverse

    # Inverted steering swaps left/right and inverted throttle swaps forward/reverse around stop
    inv_cfg = CarProtocolConfig(invert_steering=True, invert_throttle=True)
    assert command_to_bytes(ControlCommand(wheel=100.0, speed=0.0), inv_cfg)[0] == inv_cfg.steering_min
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=100.0), inv_cfg)[1] < inv_cfg.throttle_stop
    assert command_to_bytes(ControlCommand(wheel=50.0, speed=-100.0), inv_cfg)[1] > inv_cfg.throttle_stop


def test_wifi_car_actuator_real_localhost_udp_heartbeat_and_failsafe_stop() -> None:
    # Bind an ephemeral local UDP receiver socket (zero hardware needed!)
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(0.2)
    port = server.getsockname()[1]

    received: list[bytes] = []
    done = threading.Event()

    def _receiver() -> None:
        while not done.is_set():
            try:
                data, _ = server.recvfrom(64)
                received.append(data)
            except socket.timeout:
                continue
            except OSError:
                break

    rx_thread = threading.Thread(target=_receiver, daemon=True)
    rx_thread.start()

    cfg = CarProtocolConfig(car_ip="127.0.0.1", control_port=port, heartbeat_hz=40.0, stop_burst_count=2)
    actuator = WifiCarActuator(cfg)

    try:
        with pytest.raises(RuntimeError):
            with actuator:
                actuator.send(ControlCommand(wheel=75.0, speed=60.0))
                time.sleep(0.14)  # Allow several heartbeat ticks at 40Hz
                raise RuntimeError("simulated crash during autonomous run")
        time.sleep(0.05)
    finally:
        done.set()
        server.close()
        rx_thread.join(timeout=0.5)

    stop_pkt = build_stop_packet(cfg)
    assert len(received) >= 5  # Initial stop + drive + heartbeats + final stop burst
    # At least one drive packet with non-neutral steering and throttle was sent
    assert any(pkt[9] > 0x80 and pkt[10] > 0x80 for pkt in received)
    # Final packets after crash MUST be fail-safe stop packets!
    assert received[-1] == stop_pkt
    assert received[-2] == stop_pkt


def test_rtsp_video_source_latest_frame_drops_stale_frames() -> None:
    # Produce 20 frames rapidly with unique brightness values = frame index
    frames = [np.full((180, 320, 3), i * 10, dtype=np.uint8) for i in range(1, 21)]
    fake_cap = _FakeCapture(frames, delay_s=0.0, fps=25.0)
    src = RtspVideoSource("rtsp://fake/stream", read_timeout_s=0.5, capture_factory=lambda _: fake_cap)

    with src:
        # Let background reader drain several frames before consumer reads
        time.sleep(0.05)
        f1 = src.read()
        assert f1 is not None
        assert f1.frame_id >= 1
    assert src.frames_dropped >= 1


def test_real_car_runner_standby_armed_and_recording(tmp_path: Path) -> None:
    # Build 6 simple road frames
    frames = []
    for _ in range(6):
        img = np.full((180, 320, 3), (46, 37, 33), dtype=np.uint8)
        cv2.line(img, (160, 175), (160, 105), (170, 170, 165), 4)
        frames.append(img)

    fake_cap = _FakeCapture(frames, delay_s=0.01, fps=25.0)
    src = RtspVideoSource("rtsp://fake/stream", read_timeout_s=0.5, capture_factory=lambda _: fake_cap)
    actuator = WifiCarActuator(CarProtocolConfig(), dry_run=True)

    out_dir = tmp_path / "real_run"
    runner = RealCarRunner(source=src, actuator=actuator)
    processed = runner.run(armed=False, output_dir=out_dir, show=False)

    assert processed >= 1
    # In STANDBY mode, actuator must stay stopped and fail-safe stop at exit
    assert actuator.latest_command == ControlCommand.stop()
    assert (out_dir / "original.mp4").exists()
    assert (out_dir / "overlay.mp4").exists()
    assert (out_dir / "commands.csv").exists()


def test_car_calibration_yaml_roundtrip_and_speed_scaling(tmp_path: Path) -> None:
    # Default shipped config loads cleanly
    default_cal = load_car_calibration(Path("configs/car_calibration.yaml"))
    assert default_cal.protocol.car_ip == "172.16.11.1"
    assert default_cal.protocol.control_port == 23458
    assert 0.1 <= default_cal.speed_scale <= 1.5

    # Save modified calibration & reload verbatim (including reverse bounds)
    custom_proto = CarProtocolConfig(
        car_ip="192.168.4.1",
        control_port=12345,
        rtsp_url="rtsp://192.168.4.1/live/ch00_1",
        steering_center=131,
        invert_steering=True,
        throttle_min_forward=138,
        throttle_max_forward=168,
        throttle_min_reverse=120,
        throttle_max_reverse=88,
    )
    custom_cal = CarCalibration(protocol=custom_proto, speed_scale=0.65)
    out_yaml = tmp_path / "my_car.yaml"
    save_car_calibration(out_yaml, custom_cal)

    reloaded = load_car_calibration(out_yaml)
    assert reloaded == custom_cal

    scaled = reloaded.scale_command(ControlCommand(wheel=60.0, speed=80.0))
    assert scaled.wheel == pytest.approx(60.0)
    assert scaled.speed == pytest.approx(52.0)
    scaled_rev = reloaded.scale_command(ControlCommand(wheel=40.0, speed=-80.0))
    assert scaled_rev.wheel == pytest.approx(40.0)
    assert scaled_rev.speed == pytest.approx(-52.0)
    assert reloaded.scale_command(ControlCommand.stop()) == ControlCommand.stop()

    # Legacy YAML without min_reverse / max_reverse loads safe defaults below stop
    legacy_yaml = tmp_path / "legacy_car.yaml"
    legacy_yaml.write_text("throttle:\n  stop: 128\n  min_forward: 134\n  max_forward: 164\n", encoding="utf-8")
    legacy_cal = load_car_calibration(legacy_yaml)
    assert legacy_cal.protocol.throttle_max_reverse < legacy_cal.protocol.throttle_min_reverse < 128

    # Weak-in-turns mode boosts throttle proportionally to steering angle (autonomous only) & preserves stops
    weak_cal = CarCalibration(protocol=custom_proto, speed_scale=1.0, weak_in_turns=True)
    save_car_calibration(out_yaml, weak_cal)
    reloaded_weak = load_car_calibration(out_yaml)
    assert reloaded_weak.weak_in_turns is True
    assert reloaded_weak.scale_command(ControlCommand(wheel=50.0, speed=50.0)).speed == pytest.approx(50.0)
    assert reloaded_weak.scale_command(ControlCommand(wheel=100.0, speed=25.0)).speed == pytest.approx(55.0)
    assert reloaded_weak.scale_command(ControlCommand(wheel=0.0, speed=25.0)).speed == pytest.approx(55.0)
    assert reloaded_weak.scale_command(ControlCommand(wheel=100.0, speed=25.0), apply_turn_boost=False).speed == pytest.approx(25.0)
    assert reloaded_weak.scale_command(ControlCommand.stop()) == ControlCommand.stop()


def test_build_ffmpeg_rtsp_options_and_validation() -> None:
    udp_ll = build_ffmpeg_rtsp_options(transport="udp", low_latency=True)
    assert "rtsp_transport;udp" in udp_ll
    assert "fflags;nobuffer" in udp_ll
    assert "flags;low_delay" in udp_ll
    assert "max_delay;0" in udp_ll

    tcp_default = build_ffmpeg_rtsp_options(transport="TCP", low_latency=False)
    assert tcp_default == "rtsp_transport;tcp"

    with pytest.raises(ValueError):
        build_ffmpeg_rtsp_options(transport="http")


def test_rtsp_ffmpeg_fallback_from_udp_to_tcp_and_env_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "sentinel;keep")
    seen_calls: list[tuple[str | None, int | None]] = []

    class _ClosedFakeCapture(_FakeCapture):
        def __init__(self) -> None:
            super().__init__([])
            self._opened = False

    def _fake_opener(url: str, backend: int | None):
        seen_calls.append((os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"), backend))
        if len(seen_calls) == 1:
            return _ClosedFakeCapture()  # Simulate UDP rejected / blocked
        return _FakeCapture([np.zeros((120, 160, 3), dtype=np.uint8)], delay_s=0.0)

    src = RtspVideoSource("rtsp://fake/stream", low_latency=True, rtsp_transport="udp", backend="opencv")
    cap = src._open_capture_with_fallback("rtsp://fake/stream", opener=_fake_opener)

    assert cap is not None and cap.isOpened()
    assert len(seen_calls) == 2
    assert "rtsp_transport;udp" in (seen_calls[0][0] or "")
    assert "rtsp_transport;tcp" in (seen_calls[1][0] or "")
    assert src.active_transport == "tcp"
    # Global environment variable must be restored after opening
    assert os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == "sentinel;keep"


def test_motion_spike_detector_and_clock_panel_rendering() -> None:
    detector = MotionSpikeDetector(baseline_window=10, min_abs_diff=3.5, sigma_multiplier=5.0)
    # Build textured stationary frame with tiny noise
    rng = np.random.default_rng(42)
    base = np.full((180, 320, 3), 60, dtype=np.uint8)
    cv2.rectangle(base, (100, 50), (220, 150), (220, 220, 220), -1)

    prev = base
    for _ in range(12):
        noise = rng.integers(-1, 2, size=base.shape, dtype=np.int16)
        noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        diff = compute_frame_diff(prev, noisy)
        assert not detector.is_motion_detected(diff)
        detector.update_baseline(diff)
        prev = noisy

    # Now shift the scene significantly (simulating first moving car frame)
    moved = np.roll(base, shift=18, axis=1)
    move_diff = compute_frame_diff(prev, moved)
    assert detector.is_motion_detected(move_diff)

    # Render reference clock panel and check exact shape and non-empty digits
    panel = render_clock_panel(12.345, frame_count=7, width=560, height=420)
    assert panel.shape == (420, 560, 3)
    assert panel.dtype == np.uint8
    assert float(panel.mean()) > 20.0


def test_ffmpeg_pipe_cmd_and_real_video_decode(tmp_path: Path) -> None:
    cmd = build_ffmpeg_pipe_cmd("rtsp://172.16.11.1/live/ch00_1", width=320, height=180, transport="udp", low_latency=True)
    assert "-threads" in cmd and "1" in cmd
    assert "-rtsp_transport" in cmd and "udp" in cmd
    assert "-flush_packets" in cmd
    assert "-flags2" in cmd and "fast" in cmd
    assert "-probesize" in cmd and "-analyzeduration" in cmd
    assert "-sws_flags" in cmd and "fast_bilinear" in cmd

    with pytest.raises(ValueError):
        RtspVideoSource("rtsp://fake", backend="unknown")

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed on PATH")

    # Create a tiny self-contained MP4 and verify RtspVideoSource(backend='ffmpeg_pipe') decodes it cleanly
    mp4_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 90))
    for i in range(6):
        img = np.full((90, 160, 3), 40 + i * 30, dtype=np.uint8)
        writer.write(img)
    writer.release()

    src = RtspVideoSource(
        str(mp4_path),
        resize=(160, 90),
        read_timeout_s=2.0,
        backend="ffmpeg_pipe",
        low_latency=True,
    )
    with src:
        assert src.active_backend == "ffmpeg_pipe"
        frame = src.read()
        assert frame is not None
        assert frame.image.shape == (90, 160, 3)


def test_measure_startup_delay_pulse_detects_motion_and_stops() -> None:
    base = np.full((180, 320, 3), 50, dtype=np.uint8)
    cv2.rectangle(base, (90, 40), (230, 150), (225, 225, 225), -1)
    moved = np.roll(base, shift=22, axis=1)

    class _PulseSimSource:
        fps = 25.0

        def __init__(self) -> None:
            self.fid = 0
            self.pulse_seen_at: int | None = None

        def read(self):
            from src.core import Frame

            time.sleep(0.025)
            # Deliver stationary frames until 3 frames AFTER pulse is sent, then shift scene
            img = moved if (self.pulse_seen_at is not None and self.fid >= self.pulse_seen_at + 3) else base
            f = Frame(image=img.copy(), frame_id=self.fid, timestamp=self.fid / 25.0, fps=25.0)
            self.fid += 1
            return f

    src = _PulseSimSource()

    class _PulseActuator:
        def __init__(self) -> None:
            self.commands: list[ControlCommand] = []
            self.stop_calls = 0

        def send(self, cmd: ControlCommand) -> None:
            self.commands.append(cmd)
            if cmd.speed > 0.0 and src.pulse_seen_at is None:
                src.pulse_seen_at = src.fid

        def stop(self) -> None:
            self.stop_calls += 1

    act = _PulseActuator()
    measured = measure_startup_delay_s(src, act, pulse_speed=85.0, baseline_frames=4, settle_frames=2, max_wait_s=1.0)
    assert measured is not None
    assert 0.12 <= measured <= 0.75
    assert any(c.speed >= 80.0 for c in act.commands)
    assert act.stop_calls >= 2


def test_car_calibration_wifi_ssid_roundtrip_and_auto_matching(tmp_path: Path) -> None:
    from src.car.wifi import match_car_config_by_wifi

    cars_dir = tmp_path / "configs" / "cars"
    default_cfg = tmp_path / "configs" / "car_calibration.yaml"
    save_car_calibration(default_cfg, CarCalibration(protocol=CarProtocolConfig(), speed_scale=1.0, wifi_ssid=""))
    save_car_calibration(
        cars_dir / "בניה.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=113), speed_scale=0.7, wifi_ssid="WIFI_FPV_1111"),
    )
    save_car_calibration(
        cars_dir / "עינב.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=108), speed_scale=1.0, wifi_ssid="4821"),
    )

    # Round-trip preserves wifi_ssid
    reloaded = load_car_calibration(cars_dir / "בניה.yaml")
    assert reloaded.wifi_ssid == "WIFI_FPV_1111"

    # Exact case-insensitive match
    matched_path, ok = match_car_config_by_wifi("wifi_fpv_1111", cars_dir=cars_dir, default_config_path=default_cfg)
    assert ok is True
    assert matched_path == cars_dir / "בניה.yaml"

    # Suffix match (last 4 digits stored in config)
    matched_path2, ok2 = match_car_config_by_wifi("Flow-5G-4821", cars_dir=cars_dir, default_config_path=default_cfg)
    assert ok2 is True
    assert matched_path2 == cars_dir / "עינב.yaml"

    # Unknown WiFi or disconnected -> falls back to Default
    fallback_path, ok3 = match_car_config_by_wifi("UNKNOWN_CAR_9999", cars_dir=cars_dir, default_config_path=default_cfg)
    assert ok3 is False
    assert fallback_path == default_cfg

    fallback_none, ok4 = match_car_config_by_wifi(None, cars_dir=cars_dir, default_config_path=default_cfg)
    assert ok4 is False
    assert fallback_none == default_cfg

    # All shipped car config files load cleanly and expose wifi_ssid attribute
    for shipped in [Path("configs/car_calibration.yaml"), *sorted(Path("configs/cars").glob("*.yaml"))]:
        cal = load_car_calibration(shipped)
        assert isinstance(cal.wifi_ssid, str)




