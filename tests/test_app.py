"""Automated offline tests for the Unified Web Control Center GUI (Task 4.5)."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.app import AppSessionManager, create_app
from src.autonomy import PurePursuitController
from src.core.interfaces import CarActuator, VideoSource
from src.core.models import WHEEL_CENTER, ControlCommand, Frame
from src.telemetry import WebcamDeviceInfo, WebcamVideoSource


def _wait_until(predicate, timeout: float = 4.0, interval: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _make_sample_video(path: Path, num_frames: int = 12, fps: float = 25.0) -> Path:
    """Create a small synthetic dark-road FPV MP4 clip for offline recording tests."""
    w, h = 320, 180
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            img = np.full((h, w, 3), (45, 45, 48), dtype=np.uint8)
            img[: h // 2, :] = (160, 165, 175)  # sky/ceiling
            # Solid borders + dashed centerline
            cv2.line(img, (60, h - 1), (125, h // 2 + 10), (245, 245, 245), 3)
            cv2.line(img, (w - 60, h - 1), (w - 125, h // 2 + 10), (245, 245, 245), 3)
            for y in range(h // 2 + 15, h, 24):
                shift = (i * 4) % 24
                y1 = min(h - 1, y + shift)
                y2 = min(h - 1, y1 + 10)
                cv2.line(img, (w // 2, y1), (w // 2, y2), (245, 245, 245), 3)
            writer.write(img)
    finally:
        writer.release()
    return path


class _FakeVideoSource(VideoSource):
    """Deterministic in-memory VideoSource for real-car session tests."""

    def __init__(self, max_frames: int | None = None, fps: float = 30.0) -> None:
        self.max_frames = max_frames
        self._fps = fps
        self._fid = 0
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def read(self) -> Frame | None:
        if self.max_frames is not None and self._fid >= self.max_frames:
            return None
        img = np.full((180, 320, 3), (50, 50, 54), dtype=np.uint8)
        cv2.line(img, (160, 100), (160, 178), (245, 245, 245), 4)
        fid = self._fid
        self._fid += 1
        time.sleep(0.01)
        return Frame(image=img, frame_id=fid, timestamp=fid / self._fps, fps=self._fps)

    def close(self) -> None:
        self.closed = True

    @property
    def fps(self) -> float:
        return self._fps


class _MockActuator(CarActuator):
    """In-memory CarActuator capturing commands and fail-safe stop calls."""

    def __init__(self) -> None:
        self.connected = False
        self.closed = False
        self.commands: list[ControlCommand] = []
        self.stop_calls = 0

    def connect(self) -> None:
        self.connected = True

    def send(self, command: ControlCommand) -> None:
        self.commands.append(command)

    def stop(self) -> None:
        self.stop_calls += 1

    def close(self) -> None:
        self.closed = True


def test_options_discovers_tracks_and_themes() -> None:
    mgr = AppSessionManager()
    opts = mgr.get_options()
    track_ids = {t["id"] for t in opts["tracks"]}
    assert {"c_circuit", "lab_c_sharp", "gp_serpentine"}.issubset(track_ids)
    assert opts["themes"] == ["dark_mat", "pink_board", "white_board"]
    assert opts["source_modes"] == ["sim", "real", "recording"]
    assert opts["drive_modes"] == ["autonomous", "manual"]
    assert "car_ip" in opts["calibration"]


def test_simulator_autonomous_live_overlay_and_track_switch() -> None:
    mgr = AppSessionManager()
    try:
        mgr.start(
            {
                "source_mode": "sim",
                "drive_mode": "autonomous",
                "overlay_enabled": True,
                "track_path": "configs/tracks/c_circuit.yaml",
                "theme": "dark_mat",
                "sim_fps": 30.0,
            }
        )
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= 5)
        st = mgr.get_status()
        assert st["running"] is True
        assert st["telemetry"]["speed"] > 0.0

        # Capture JPEG with overlay ON
        jpeg_on = mgr.get_latest_jpeg()
        assert jpeg_on.startswith(b"\xff\xd8")
        img_on = cv2.imdecode(np.frombuffer(jpeg_on, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img_on is not None

        # Toggle overlay OFF live without restarting
        mgr.update_settings({"overlay_enabled": False})
        prev_fid = mgr.get_status()["telemetry"]["frame_id"]
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= prev_fid + 3)
        jpeg_off = mgr.get_latest_jpeg()
        img_off = cv2.imdecode(np.frombuffer(jpeg_off, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img_off is not None
        # Top HUD area (left FPV panel top strip) differs significantly when overlay is turned off
        top_diff = float(np.mean(np.abs(img_on[:45, :300].astype(np.float32) - img_off[:45, :300].astype(np.float32))))
        assert top_diff > 5.0

        # Switch track and theme live
        initial_track = mgr.get_status()["track_name"]
        mgr.update_settings({"track_path": "configs/tracks/lab_c_sharp.yaml", "theme": "pink_board"})
        assert _wait_until(lambda: mgr.get_status()["track_name"] != initial_track)
        st2 = mgr.get_status()
        assert st2["running"] is True
        assert st2["config"]["theme"] == "pink_board"
    finally:
        mgr.shutdown()


def test_simulator_autonomous_speed_selector_live_and_clamping() -> None:
    mgr = AppSessionManager()
    try:
        # Clamping checks
        assert mgr.update_settings({"auto_speed_pct": 5.0})["config"]["auto_speed_pct"] == 10.0
        assert mgr.update_settings({"auto_speed_pct": 180.0})["config"]["auto_speed_pct"] == 100.0

        mgr.start(
            {
                "source_mode": "sim",
                "drive_mode": "autonomous",
                "auto_speed_pct": 100.0,
                "track_path": "configs/tracks/c_circuit.yaml",
                "sim_fps": 30.0,
            }
        )
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= 6)
        full_speed = mgr.get_status()["telemetry"]["speed"]
        cfg_max_speed = PurePursuitController().config.max_speed_pct
        assert full_speed > cfg_max_speed * 0.65

        # Dial autonomous speed down live to 35% without restarting
        mgr.update_settings({"auto_speed_pct": 35.0})
        prev_fid = mgr.get_status()["telemetry"]["frame_id"]
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= prev_fid + 4)
        scaled_speed = mgr.get_status()["telemetry"]["speed"]
        assert 5.0 < scaled_speed < full_speed * 0.55
    finally:
        mgr.shutdown()


def test_simulator_manual_controls_and_deadman_timeout() -> None:
    mgr = AppSessionManager(manual_timeout_s=0.15)
    try:
        mgr.start(
            {
                "source_mode": "sim",
                "drive_mode": "manual",
                "overlay_enabled": False,
                "manual_target_speed": 70.0,
                "sim_fps": 40.0,
            }
        )
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= 2)

        # Hold gas + steer right
        for _ in range(5):
            mgr.set_manual_input(forward=True, right=True)
            time.sleep(0.03)

        assert _wait_until(
            lambda: mgr.get_status()["telemetry"]["speed"] > 15.0 and mgr.get_status()["telemetry"]["wheel"] > 55.0
        )

        # Stop sending input -> dead-man timeout must smoothly bring speed to 0 and wheel to center
        assert _wait_until(
            lambda: mgr.get_status()["telemetry"]["speed"] == 0.0
            and abs(mgr.get_status()["telemetry"]["wheel"] - WHEEL_CENTER) < 1.0,
            timeout=3.0,
        )
    finally:
        mgr.shutdown()


def test_recording_mode_playback_and_race_recorder_triplet(tmp_path: Path) -> None:
    video_path = _make_sample_video(tmp_path / "clip.mp4", num_frames=10, fps=30.0)
    mgr = AppSessionManager(project_root=tmp_path)
    try:
        mgr.start(
            {
                "source_mode": "recording",
                "video_path": str(video_path),
                "loop_video": False,
                "overlay_enabled": True,
                "record_enabled": True,
                "record_name": "test_run_01",
            }
        )
        assert _wait_until(lambda: not mgr.get_status()["running"], timeout=4.0)
        st = mgr.get_status()
        assert st["state"] == "stopped"
        assert st["last_error"] is None

        out_dir = tmp_path / "recordings" / "test_run_01"
        assert (out_dir / "original.mp4").exists()
        assert (out_dir / "overlay.mp4").exists()
        csv_path = out_dir / "commands.csv"
        assert csv_path.exists()

        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["time", "frame", "wheel", "speed"]
        assert len(rows) == 11  # header + 10 frames
    finally:
        mgr.shutdown()


def test_real_car_mode_manual_and_emergency_stop_failsafe(tmp_path: Path) -> None:
    fake_source = _FakeVideoSource(max_frames=None, fps=30.0)
    mock_actuator = _MockActuator()

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
        manual_timeout_s=0.5,
    )
    try:
        # Switching to Real Car defaults record_enabled=True; switching back to sim resets it to False
        st_real = mgr.update_settings({"source_mode": "real"})
        assert st_real["config"]["record_enabled"] is True
        st_sim = mgr.update_settings({"source_mode": "sim"})
        assert st_sim["config"]["record_enabled"] is False

        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "manual",
                "overlay_enabled": True,
                "manual_target_speed": 80.0,
            }
        )
        assert mgr.get_status()["config"]["record_enabled"] is True
        assert _wait_until(lambda: len(mock_actuator.commands) >= 2)

        mgr.set_manual_input(forward=True, left=True)
        assert _wait_until(lambda: any(c.speed > 5.0 and c.wheel < 48.0 for c in mock_actuator.commands))

        st = mgr.emergency_stop()
        assert st["running"] is False
        assert st["state"] == "estopped"
        assert mock_actuator.stop_calls >= 1
        assert mock_actuator.closed is True
        assert fake_source.closed is True
    finally:
        mgr.shutdown()


def test_real_car_disconnect_triggers_failsafe_stop(tmp_path: Path) -> None:
    fake_source = _FakeVideoSource(max_frames=2, fps=30.0)
    mock_actuator = _MockActuator()

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
    )
    try:
        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "autonomous",
                "auto_delay_calibration": False,
                "record_enabled": False,
            }
        )
        assert _wait_until(lambda: not mgr.get_status()["running"], timeout=3.0)
        st = mgr.get_status()
        assert st["state"] == "error"
        assert st["last_error"] is not None and "disconnected" in st["last_error"].lower()
        assert mock_actuator.stop_calls >= 1
    finally:
        mgr.shutdown()


def test_real_car_auto_delay_pulse_updates_controller_and_telemetry(tmp_path: Path) -> None:
    base = np.full((180, 320, 3), (50, 50, 54), dtype=np.uint8)
    cv2.rectangle(base, (90, 40), (230, 150), (235, 235, 235), -1)
    moved = np.roll(base, shift=24, axis=1)

    class _PulseVideoSource(_FakeVideoSource):
        def __init__(self) -> None:
            super().__init__(max_frames=None, fps=25.0)
            self.pulse_fid: int | None = None

        def read(self) -> Frame | None:
            time.sleep(0.02)
            img = moved if (self.pulse_fid is not None and self._fid >= self.pulse_fid + 3) else base
            fid = self._fid
            self._fid += 1
            return Frame(image=img.copy(), frame_id=fid, timestamp=fid / self._fps, fps=self._fps)

    src = _PulseVideoSource()

    class _PulseMockActuator(_MockActuator):
        def send(self, command: ControlCommand) -> None:
            super().send(command)
            if command.speed > 0.0 and src.pulse_fid is None:
                src.pulse_fid = src._fid

    act = _PulseMockActuator()
    created_controllers = []

    from src.autonomy import PurePursuitController

    def _ctrl_factory() -> PurePursuitController:
        c = PurePursuitController()
        created_controllers.append(c)
        return c

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: src,
        real_actuator_factory=lambda _cal, _dry: act,
        controller_factory=_ctrl_factory,
    )
    try:
        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "autonomous",
                "auto_delay_calibration": True,
                "record_enabled": False,
            }
        )
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["measured_delay_ms"] is not None, timeout=4.0)
        tel = mgr.get_status()["telemetry"]
        assert 120.0 <= tel["measured_delay_ms"] <= 750.0
        assert tel["delay_frames"] >= 3
        assert created_controllers
        assert created_controllers[0].config.delay_compensation_s == round(tel["measured_delay_ms"] / 1000.0, 4) or (
            abs(created_controllers[0].config.delay_compensation_s - tel["measured_delay_ms"] / 1000.0) < 0.01
        )
    finally:
        mgr.shutdown()


def test_car_steering_calibration_endpoints_and_named_presets(tmp_path: Path) -> None:
    mgr = AppSessionManager(project_root=tmp_path)
    mgr.update_settings({"car_dry_run": True})
    app = create_app(mgr)

    with TestClient(app) as client:
        cal_res = client.get("/api/car/calibration")
        assert cal_res.status_code == 200
        assert cal_res.json()["calibration"]["steering_center"] == 128

        # Steering-only test packet keeps throttle safely at neutral 0x80
        test_res = client.post("/api/car/calibration/test", json={"steer_byte": 152})
        assert test_res.status_code == 200
        assert test_res.json()["steer_byte"] == 152
        assert test_res.json()["throttle_byte"] == 0x80

        # Invalid min >= max rejected cleanly
        bad_res = client.post(
            "/api/car/calibration/save",
            json={"preset_name": "bad", "steering_center": 128, "steering_min": 180, "steering_max": 100},
        )
        assert bad_res.status_code == 400

        # Save named preset -> persists YAML and appears in selectable car_presets
        save_res = client.post(
            "/api/car/calibration/save",
            json={
                "preset_name": "car_blue",
                "steering_center": 124,
                "steering_min": 72,
                "steering_max": 184,
                "invert_steering": True,
            },
        )
        assert save_res.status_code == 200
        body = save_res.json()
        assert body["path"] == "configs/cars/car_blue.yaml"
        assert (tmp_path / "configs" / "cars" / "car_blue.yaml").exists()
        assert body["calibration"]["steering_center"] == 124
        assert body["calibration"]["steering_min"] == 72
        assert body["calibration"]["steering_max"] == 184
        assert body["calibration"]["invert_steering"] is True

        preset_ids = [p["id"] for p in body["options"]["car_presets"]]
        assert "car_blue" in preset_ids

        # Reloading via GET /api/car/calibration returns the active saved preset
        reloaded = client.get("/api/car/calibration").json()["calibration"]
        assert reloaded["steering_center"] == 124
        assert reloaded["invert_steering"] is True
        assert reloaded["speed_scale"] == pytest.approx(1.0)

        # Short throttle pulse test (dry_run does not block or send UDP)
        pulse_res = client.post("/api/car/calibration/test-throttle", json={"throttle_byte": 146, "duration_s": 0.25})
        assert pulse_res.status_code == 200
        assert pulse_res.json()["throttle_byte"] == 146
        assert pulse_res.json()["duration_s"] == pytest.approx(0.25)

        # Reject invalid throttle bounds (min >= max)
        bad_t = client.post(
            "/api/car/calibration/save",
            json={
                "preset_name": "bad_t",
                "steering_center": 128,
                "steering_min": 64,
                "steering_max": 192,
                "throttle_min_forward": 165,
                "throttle_max_forward": 150,
            },
        )
        assert bad_t.status_code == 400

        # Reject invalid reverse throttle bounds (max_reverse >= min_reverse)
        bad_rev = client.post(
            "/api/car/calibration/save",
            json={
                "preset_name": "bad_rev",
                "steering_center": 128,
                "steering_min": 64,
                "steering_max": 192,
                "throttle_min_reverse": 100,
                "throttle_max_reverse": 115,
            },
        )
        assert bad_rev.status_code == 400

        # Save throttle bounds (forward + reverse) + speed_scale and reload
        save_t = client.post(
            "/api/car/calibration/save",
            json={
                "preset_name": "car_blue",
                "steering_center": 124,
                "steering_min": 72,
                "steering_max": 184,
                "invert_steering": True,
                "throttle_min_forward": 138,
                "throttle_max_forward": 172,
                "throttle_min_reverse": 120,
                "throttle_max_reverse": 88,
                "invert_throttle": True,
                "speed_scale": 0.85,
                "weak_in_turns": True,
            },
        )
        assert save_t.status_code == 200
        reloaded_t = client.get("/api/car/calibration").json()["calibration"]
        assert reloaded_t["throttle_min_forward"] == 138
        assert reloaded_t["throttle_max_forward"] == 172
        assert reloaded_t["throttle_min_reverse"] == 120
        assert reloaded_t["throttle_max_reverse"] == 88
        assert reloaded_t["invert_throttle"] is True
        assert reloaded_t["speed_scale"] == pytest.approx(0.85)
        assert reloaded_t["weak_in_turns"] is True


def test_real_car_manual_reverse_via_api(tmp_path: Path) -> None:
    fake_source = _FakeVideoSource(max_frames=None, fps=30.0)
    mock_actuator = _MockActuator()
    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
        wifi_ssid_provider=lambda: None,
    )
    app = create_app(mgr)
    with TestClient(app) as client:
        res = client.post(
            "/api/start",
            json={
                "source_mode": "real",
                "drive_mode": "manual",
                "manual_target_speed": 55.0,
                "record_enabled": False,
                "auto_delay_calibration": False,
            },
        )
        assert res.status_code == 200
        assert _wait_until(lambda: len(mock_actuator.commands) >= 1, timeout=2.0)

        rev_res = client.post("/api/manual", json={"reverse": True, "right": True})
        assert rev_res.status_code == 200
        assert _wait_until(
            lambda: any(c.speed < -10.0 and c.wheel > 55.0 for c in mock_actuator.commands),
            timeout=2.0,
        )

        # Simultaneous forward + reverse safely commands 0 speed
        both_res = client.post("/api/manual", json={"forward": True, "reverse": True})
        assert both_res.status_code == 200
        assert _wait_until(lambda: mock_actuator.commands[-1].speed == pytest.approx(0.0), timeout=1.0)


def test_missing_video_file_reports_clean_error() -> None:
    mgr = AppSessionManager()
    try:
        mgr.start({"source_mode": "recording", "video_path": "data/sample_videos/does_not_exist.mp4"})
        assert _wait_until(lambda: not mgr.get_status()["running"], timeout=3.0)
        st = mgr.get_status()
        assert st["state"] == "error"
        assert st["last_error"] is not None and "not found" in st["last_error"].lower()
    finally:
        mgr.shutdown()


def test_fastapi_endpoints_and_offline_static_assets() -> None:
    mgr = AppSessionManager()
    app = create_app(mgr)

    with TestClient(app) as client:
        # Offline-ready HTML & static assets (no external CDN URLs)
        res_home = client.get("/")
        assert res_home.status_code == 200
        assert "Autonomous Race" in res_home.text
        assert "http://" not in res_home.text and "https://" not in res_home.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # Options & status
        opts = client.get("/api/options").json()
        assert len(opts["tracks"]) >= 3
        st = client.get("/api/status").json()
        assert st["running"] is False

        # Validation error on invalid values
        assert client.post("/api/settings", json={"source_mode": "invalid_mode"}).status_code == 400
        assert client.post("/api/settings", json={"theme": "invalid_theme"}).status_code == 400

        # Start simulator via REST API
        res_start = client.post(
            "/api/start",
            json={"source_mode": "sim", "drive_mode": "autonomous", "overlay_enabled": True, "auto_speed_pct": 60},
        )
        assert res_start.status_code == 200
        assert res_start.json()["config"]["auto_speed_pct"] == 60.0
        assert _wait_until(lambda: client.get("/api/status").json()["telemetry"]["frame_id"] >= 3)

        # Update autonomous speed & simulator delay live via REST API
        res_spd = client.post("/api/settings", json={"auto_speed_pct": 80})
        assert res_spd.status_code == 200
        assert res_spd.json()["config"]["auto_speed_pct"] == 80.0
        assert res_spd.json()["config"]["sim_delay_ms"] == 240

        assert client.post("/api/settings", json={"sim_delay_ms": 50}).json()["config"]["sim_delay_ms"] == 100
        assert client.post("/api/settings", json={"sim_delay_ms": 1500}).json()["config"]["sim_delay_ms"] == 1000
        res_delay = client.post("/api/settings", json={"sim_delay_ms": 700})
        assert res_delay.status_code == 200
        assert res_delay.json()["config"]["sim_delay_ms"] == 700
        prev_fid = client.get("/api/status").json()["telemetry"]["frame_id"]
        assert _wait_until(lambda: client.get("/api/status").json()["telemetry"]["frame_id"] >= prev_fid + 2)

        # Snapshot JPEG works
        snap = client.get("/api/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content.startswith(b"\xff\xd8")

        # Manual input & Reset endpoints
        assert client.post("/api/manual", json={"forward": True, "left": False, "right": False, "brake": False}).status_code == 200
        assert client.post("/api/reset").status_code == 200

        # Emergency stop
        res_estop = client.post("/api/estop")
        assert res_estop.status_code == 200
        assert res_estop.json()["state"] == "estopped"


class _FakeOverheadCap:
    """In-memory overhead webcam capture producing distinct blue-tinted frames."""

    def __init__(self, width: int = 160, height: int = 120) -> None:
        self.width = width
        self.height = height
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop_id == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.released:
            return False, None
        time.sleep(0.01)
        return True, np.full((self.height, self.width, 3), (230, 70, 30), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_overhead_webcam_preview_and_real_car_synced_recording(tmp_path: Path) -> None:
    fake_car_source = _FakeVideoSource(max_frames=None, fps=30.0)
    mock_actuator = _MockActuator()
    created_caps: list[_FakeOverheadCap] = []

    def _oh_factory(idx: int, w: int, h: int) -> VideoSource:
        cap = _FakeOverheadCap(width=w, height=h)
        created_caps.append(cap)
        return WebcamVideoSource(device_index=idx, width=w, height=h, capture_factory=lambda _i: cap)

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_car_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
        overhead_source_factory=_oh_factory,
    )
    try:
        # Enable overhead webcam before starting the car session
        st = mgr.update_settings(
            {
                "overhead_enabled": True,
                "overhead_camera_index": 1,
                "overhead_width": 160,
                "overhead_height": 120,
            }
        )
        assert st["overhead"]["enabled"] is True
        assert st["overhead"]["active"] is True
        assert st["overhead"]["mode"] == "webcam"
        assert st["overhead"]["resolution"] == "160x120"
        assert mgr.get_latest_overhead_jpeg().startswith(b"\xff\xd8")

        # Start Real Car session with recording enabled
        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "manual",
                "record_enabled": True,
                "record_name": "dual_run",
            }
        )
        assert _wait_until(lambda: mgr.get_status()["telemetry"]["frame_id"] >= 6, timeout=4.0)
        assert mgr.get_status()["overhead"]["recording"] is True

        mgr.stop()

        out_dir = tmp_path / "recordings" / "dual_run"
        assert (out_dir / "original.mp4").exists()
        assert (out_dir / "overlay.mp4").exists()
        assert (out_dir / "overhead.mp4").exists()
        assert (out_dir / "commands.csv").exists()

        with (out_dir / "commands.csv").open("r", encoding="utf-8") as fh:
            csv_rows = len(list(csv.reader(fh))) - 1
        assert csv_rows >= 6

        for fname in ("original.mp4", "overlay.mp4", "overhead.mp4"):
            cap = cv2.VideoCapture(str(out_dir / fname))
            cnt = 0
            while cap.read()[0]:
                cnt += 1
            cap.release()
            assert cnt == csv_rows

        # Turning overhead off cleanly releases the webcam
        st_off = mgr.update_settings({"overhead_enabled": False})
        assert st_off["overhead"]["mode"] == "off"
        assert st_off["overhead"]["active"] is False
        assert created_caps and created_caps[0].released is True
    finally:
        mgr.shutdown()


def test_recording_mode_replays_sibling_overhead_video_in_sync(tmp_path: Path) -> None:
    run_dir = tmp_path / "recordings" / "saved_session"
    run_dir.mkdir(parents=True, exist_ok=True)
    orig_path = _make_sample_video(run_dir / "original.mp4", num_frames=10, fps=25.0)

    # Create distinct green sibling overhead.mp4
    oh_path = run_dir / "overhead.mp4"
    writer = cv2.VideoWriter(str(oh_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.full((120, 160, 3), (30, 220, 40), dtype=np.uint8))
    writer.release()

    mgr = AppSessionManager(project_root=tmp_path)
    try:
        mgr.start(
            {
                "source_mode": "recording",
                "video_path": str(orig_path),
                "loop_video": True,
                "record_enabled": False,
            }
        )
        assert _wait_until(
            lambda: mgr.get_status()["overhead"]["mode"] == "replay"
            and mgr.get_status()["overhead"]["active"]
            and mgr.get_status()["telemetry"]["frame_id"] >= 1,
            timeout=4.0,
        )
        oh_img = cv2.imdecode(np.frombuffer(mgr.get_latest_overhead_jpeg(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert oh_img is not None
        # Dominant green channel confirms sibling overhead.mp4 is streaming
        mean_bgr = oh_img.mean(axis=(0, 1))
        assert mean_bgr[1] > 180 and mean_bgr[0] < 80 and mean_bgr[2] < 80

        mgr.stop()
        assert mgr.get_status()["overhead"]["mode"] == "off"
        assert mgr.get_status()["overhead"]["active"] is False
    finally:
        mgr.shutdown()


def test_overhead_webcam_error_does_not_block_real_car(tmp_path: Path) -> None:
    fake_source = _FakeVideoSource(max_frames=None, fps=30.0)
    mock_actuator = _MockActuator()

    def _failing_oh(_idx: int, _w: int, _h: int) -> VideoSource:
        raise ConnectionError("Failed to open overhead webcam (Camera 2).")

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
        overhead_source_factory=_failing_oh,
    )
    try:
        st = mgr.update_settings({"overhead_enabled": True, "overhead_camera_index": 2})
        assert st["overhead"]["mode"] == "error"
        assert st["overhead"]["active"] is False
        assert "Camera 2" in (st["overhead"]["error"] or "")

        # Car session must still run normally despite broken webcam
        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "manual",
                "record_enabled": False,
            }
        )
        assert _wait_until(lambda: len(mock_actuator.commands) >= 3, timeout=3.0)
        assert mgr.get_status()["running"] is True
        mgr.stop()
    finally:
        mgr.shutdown()


def test_overhead_rest_endpoints_and_camera_scan(tmp_path: Path) -> None:
    fake_cams = [
        WebcamDeviceInfo(index=0, label="Camera 0 (640x480)", width=640, height=480, fps=30.0),
        WebcamDeviceInfo(index=1, label="Camera 1 (1280x720)", width=1280, height=720, fps=30.0),
    ]
    mgr = AppSessionManager(
        project_root=tmp_path,
        overhead_scanner=lambda _active: fake_cams,
    )
    app = create_app(mgr)

    with TestClient(app) as client:
        res_scan = client.get("/api/overhead/cameras")
        assert res_scan.status_code == 200
        cams = res_scan.json()["cameras"]
        assert len(cams) == 2
        assert cams[1]["label"] == "Camera 1 (1280x720)"

        res_snap = client.get("/api/overhead/snapshot.jpg")
        assert res_snap.status_code == 200
        assert res_snap.headers["content-type"] == "image/jpeg"
        assert res_snap.content.startswith(b"\xff\xd8")

        # Invalid camera index rejected cleanly
        assert client.post("/api/settings", json={"overhead_camera_index": -1}).status_code == 400
        assert client.post("/api/settings", json={"overhead_camera_index": 99}).status_code == 400


def test_real_car_status_exposes_car_name_and_wifi_last4_only_in_real_mode(tmp_path: Path) -> None:
    fake_source = _FakeVideoSource(max_frames=None, fps=30.0)
    mock_actuator = _MockActuator()

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: fake_source,
        real_actuator_factory=lambda _cal, _dry: mock_actuator,
        wifi_ssid_provider=lambda: "FPV_CAR_9374",
    )
    try:
        # In simulator mode, car_name and wifi_last4 must be None
        st_sim = mgr.get_status()
        assert st_sim["car_name"] is None
        assert st_sim["wifi_last4"] is None

        # In real car mode, status exposes car preset name and last 4 chars of WiFi SSID
        mgr.start(
            {
                "source_mode": "real",
                "drive_mode": "manual",
                "car_config_path": "configs/cars/בניה.yaml",
                "record_enabled": False,
            }
        )
        assert _wait_until(lambda: mgr.get_status()["wifi_last4"] == "9374", timeout=3.0)
        st_real = mgr.get_status()
        assert st_real["car_name"] == "בניה"
        assert st_real["wifi_last4"] == "9374"
        mgr.stop()
    finally:
        mgr.shutdown()


def test_real_car_auto_detects_config_from_wifi_and_falls_back_to_default(tmp_path: Path) -> None:
    from src.car.calibration import CarCalibration, save_car_calibration
    from src.car.protocol import CarProtocolConfig

    save_car_calibration(
        tmp_path / "configs" / "car_calibration.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=128), speed_scale=1.0, wifi_ssid=""),
    )
    save_car_calibration(
        tmp_path / "configs" / "cars" / "בניה.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=113), speed_scale=0.7, wifi_ssid="WIFI_FPV_1111"),
    )
    save_car_calibration(
        tmp_path / "configs" / "cars" / "מאור.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=105), speed_scale=0.9, wifi_ssid="2222"),
    )

    current_ssid = {"val": "WIFI_FPV_1111"}
    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=lambda _cal: _FakeVideoSource(max_frames=None, fps=30.0),
        real_actuator_factory=lambda _cal, _dry: _MockActuator(),
        wifi_ssid_provider=lambda: current_ssid["val"],
    )
    app = create_app(mgr)

    with TestClient(app) as client:
        # 1. Entering Real Car mode auto-matches בניה.yaml via exact SSID
        st1 = client.post("/api/settings", json={"source_mode": "real"}).json()
        assert st1["car_name"] == "בניה"
        assert st1["car_auto_matched"] is True
        assert st1["wifi_ssid"] == "WIFI_FPV_1111"
        assert st1["config"]["car_config_path"] == "configs/cars/בניה.yaml"

        # 2. Switching laptop to another car's WiFi & calling /api/car/detect-wifi matches מאור.yaml (last-4)
        current_ssid["val"] = "FPV-CAR-2222"
        det2 = client.post("/api/car/detect-wifi").json()
        assert det2["matched"] is True
        assert det2["car_name"] == "מאור"
        assert det2["car_config_path"] == "configs/cars/מאור.yaml"

        # 3. Connecting to an unknown car WiFi falls back to Default (configs/car_calibration.yaml)
        current_ssid["val"] = "UNKNOWN_CAR_9999"
        det3 = client.post("/api/car/detect-wifi").json()
        assert det3["matched"] is False
        assert det3["car_name"] == "Default"
        assert det3["car_config_path"] == "configs/car_calibration.yaml"

        # 4. Saving a new preset with wifi_ssid stores it and auto-matches immediately
        save_res = client.post(
            "/api/car/calibration/save",
            json={
                "preset_name": "new_car",
                "steering_center": 120,
                "steering_min": 64,
                "steering_max": 190,
                "wifi_ssid": "UNKNOWN_CAR_9999",
            },
        ).json()
        assert save_res["calibration"]["wifi_ssid"] == "UNKNOWN_CAR_9999"
        det4 = client.post("/api/car/detect-wifi").json()
        assert det4["matched"] is True
        assert det4["car_name"] == "new_car"
        assert det4["car_config_path"] == "configs/cars/new_car.yaml"


@pytest.mark.phase2
def test_web_ui_track_to_gate_arena_switcher_and_live_manual_session() -> None:
    mgr = AppSessionManager()
    app = create_app(mgr)
    with TestClient(app) as client:
        opts = client.get("/api/options").json()
        assert opts["arena_modes"] == ["track", "gates"]
        assert "lab_tiles" in opts["gate_floor_themes"]
        assert "dark_parquet" in opts["gate_floor_themes"]
        assert "white_surface" in opts["gate_floor_themes"]
        assert any(p["id"] == "car2_usb_relay" for p in opts["car_presets"])

        # Smartphone /traffic-light page and scannable ArUco #60 PNG endpoint
        tl_html = client.get("/traffic-light")
        assert tl_html.status_code == 200
        assert "/api/traffic-light/anchor.png" in tl_html.text

        tl_png = client.get("/api/traffic-light/anchor.png")
        assert tl_png.status_code == 200
        arr = np.frombuffer(tl_png.content, dtype=np.uint8)
        img_anchor = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert img_anchor is not None
        det = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100),
            cv2.aruco.DetectorParameters(),
        )
        _, ids, _ = det.detectMarkers(img_anchor)
        assert ids is not None and 60 in ids.flatten()

        # Switch to Gate Arena mode in Autonomous drive mode
        st = client.post(
            "/api/settings",
            json={
                "arena_mode": "gates",
                "drive_mode": "autonomous",
                "gate_floor_theme": "dark_parquet",
                "gate_difficulty": "standard",
                "gate_realism_profile": "realistic",
                "gate_traffic_light_mode": "green",
                "gate_seed": 42,
                "gate_race_mode": True,
                "gate_car_id": 2,
            },
        ).json()
        assert st["config"]["arena_mode"] == "gates"
        assert st["config"]["drive_mode"] == "autonomous"
        assert st["config"]["gate_floor_theme"] == "dark_parquet"
        assert st["config"]["gate_race_mode"] is True
        assert st["config"]["gate_car_id"] == 2

        # Start Gate Arena autonomous session and verify live mapping & telemetry
        start_res = client.post("/api/start")
        assert start_res.status_code == 200
        assert _wait_until(
            lambda: (client.get("/api/status").json()["telemetry"]["frame_id"] or 0) >= 3,
            timeout=3.0,
        )
        st_live = client.get("/api/status").json()
        assert st_live["telemetry"]["target_gate"] == 1
        assert st_live["telemetry"]["gate_count"] == 10
        assert st_live["telemetry"]["traffic_light_state"] == "green"
        assert st_live["telemetry"]["mapped_gates_count"] >= 1

        # Hot-switch floor & traffic light while running
        assert client.post("/api/settings", json={"gate_floor_theme": "white_surface", "gate_traffic_light_mode": "red"}).status_code == 200
        assert _wait_until(
            lambda: client.get("/api/status").json()["telemetry"]["traffic_light_state"] == "red",
            timeout=2.0,
        )

        # Switching back to Track mode stops the running Gate Arena session cleanly
        back = client.post("/api/settings", json={"arena_mode": "track"}).json()
        assert back["config"]["arena_mode"] == "track"
        assert back["running"] is False


@pytest.mark.phase2
def test_traffic_light_page_timing_and_cv_alignment() -> None:
    """Verify /traffic-light uses 2-8s random red, auto fullscreen on START, top-left reset to idle, and CV geometry."""
    from src.autonomy.gate_perception import GatePerception
    from src.core.models import Frame

    mgr = AppSessionManager()
    app = create_app(mgr)
    with TestClient(app) as client:
        res = client.get("/traffic-light")
        assert res.status_code == 200
        html = res.text
        assert "/api/traffic-light/anchor.png" in html
        assert "OFFLINE_ARUCO_60_SVG" in html
        assert 'parseSec("redMin", 2.0' in html
        assert 'parseSec("redMax", 8.0' in html
        assert 'id="btnAuto"' in html
        assert 'id="btnResetIdle"' in html
        assert "resetToIdle" in html
        assert "requestFullscreen" in html
        # No separate fullscreen, sound, or manual color switching buttons
        assert 'id="btnFullscreen"' not in html
        assert "AudioContext" not in html
        assert 'id="btnSound"' not in html
        assert 'id="btnRed"' not in html
        assert 'id="btnYellow"' not in html
        assert 'id="btnGreen"' not in html

        # Verify server-generated anti-bloom ArUco #60 anchor placed at the exact HTML CSS percentages
        # aligns cleanly with GatePerception._detect_traffic_light() for Red, Orange, and Green.
        assert "/api/traffic-light/anchor.png?v=2&white=192" in html
        anchor_res = client.get("/api/traffic-light/anchor.png")
        assert "no-cache" in anchor_res.headers.get("cache-control", "").lower()
        anchor_png = anchor_res.content
        marker = cv2.imdecode(np.frombuffer(anchor_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert marker is not None
        # Default anti-bloom white level is light gray (#c0c0c0 = 192), not blinding 255
        assert 180 <= int(np.max(marker)) <= 205
        assert int(np.min(marker)) == 0

        hw, hh = 140, 280
        perc = GatePerception()
        lamp_specs = {
            "red": (0.53125, (36, 36, 255), (16, 13, 44)),
            "yellow": (0.696875, (0, 186, 255), (8, 33, 45)),
            "green": (0.8625, (68, 230, 34), (20, 43, 12)),
        }
        for active in ("red", "yellow", "green"):
            perc.reset()
            canvas = np.full((360, 640, 3), 210, dtype=np.uint8)
            ox, oy = (640 - hw) // 2, (360 - hh) // 2
            canvas[oy : oy + hh, ox : ox + hw] = (24, 19, 16)
            ax = ox + int(round(hw * 0.125))
            ay = oy + int(round(hh * 0.025))
            aw = int(round(hw * 0.75))
            ah = int(round(hh * 0.375))
            canvas[ay : ay + ah, ax : ax + aw] = cv2.resize(marker, (aw, ah), interpolation=cv2.INTER_AREA)
            radius = int(round(hw * 0.14375))
            for name, (top_frac, lit_bgr, dim_bgr) in lamp_specs.items():
                cx = ox + hw // 2
                cy = oy + int(round(hh * top_frac))
                cv2.circle(canvas, (cx, cy), radius, lit_bgr if name == active else dim_bgr, -1, cv2.LINE_AA)

            obs = perc.process(Frame(image=canvas, timestamp=0.1, frame_id=1), target_gate=1).traffic_light
            assert obs.anchor_detected is True
            assert obs.raw_color == active


def test_default_real_source_factory_uses_valid_rtsp_transport() -> None:
    """Ensure AppSessionManager's default real_source_factory constructs RtspVideoSource with rtsp_transport."""
    from src.car.actuator import CarProtocolConfig
    from src.car.calibration import CarCalibration
    from src.car.video_source import RtspVideoSource

    mgr = AppSessionManager()
    wifi_cal = CarCalibration(protocol=CarProtocolConfig(car_ip="172.16.11.1", rtsp_url="rtsp://172.16.11.1/live/ch00_1"))
    src_wifi = mgr._real_source_factory(wifi_cal)
    assert isinstance(src_wifi, RtspVideoSource)
    assert src_wifi.rtsp_url == "rtsp://172.16.11.1/live/ch00_1"
    assert src_wifi.rtsp_transport == "udp"

    relay_cal = CarCalibration(protocol=CarProtocolConfig(car_ip="127.0.0.1", rtsp_url="rtsp://127.0.0.1:8554/live/ch00_1"))
    src_relay = mgr._real_source_factory(relay_cal)
    assert isinstance(src_relay, RtspVideoSource)
    assert src_relay.rtsp_url == "rtsp://127.0.0.1:8554/live/ch00_1"
    assert src_relay.rtsp_transport == "tcp"


def test_usb_relay_transport_decoupled_from_wifi_and_never_overridden(tmp_path: Path) -> None:
    """USB Relay mode keeps chosen car's calibration, uses 127.0.0.1:23459, and ignores PC WiFi changes."""
    from src.car.calibration import CarCalibration, save_car_calibration
    from src.car.protocol import CarProtocolConfig

    save_car_calibration(
        tmp_path / "configs" / "car_calibration.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=128), speed_scale=1.0, wifi_ssid=""),
    )
    save_car_calibration(
        tmp_path / "configs" / "car2_usb_relay.yaml",
        CarCalibration(
            protocol=CarProtocolConfig(
                car_ip="127.0.0.1",
                control_port=23459,
                rtsp_url="rtsp://127.0.0.1:8554/live/ch00_1",
            ),
        ),
    )
    save_car_calibration(
        tmp_path / "configs" / "cars" / "car_wifi.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=105), speed_scale=0.9, wifi_ssid="WIFI_FPV_1111"),
    )
    save_car_calibration(
        tmp_path / "configs" / "cars" / "car_usb.yaml",
        CarCalibration(protocol=CarProtocolConfig(steering_center=113), speed_scale=0.8, wifi_ssid="WIFI_FPV_2222"),
    )

    current_ssid = {"val": None}
    seen_cals: list[CarCalibration] = []

    def _src_factory(cal: CarCalibration) -> VideoSource:
        seen_cals.append(cal)
        return _FakeVideoSource(max_frames=None, fps=30.0)

    mgr = AppSessionManager(
        project_root=tmp_path,
        real_source_factory=_src_factory,
        real_actuator_factory=lambda _cal, _dry: _MockActuator(),
        wifi_ssid_provider=lambda: current_ssid["val"],
    )
    app = create_app(mgr)

    with TestClient(app) as client:
        # Select USB Relay transport + car_usb calibration preset (before PC connects to Car 1 WiFi)
        st = client.post(
            "/api/settings",
            json={
                "arena_mode": "gates",
                "source_mode": "real",
                "car_transport": "usb_relay",
                "car_config_path": "configs/cars/car_usb.yaml",
                "record_enabled": False,
            },
        ).json()
        assert st["config"]["car_transport"] == "usb_relay"
        assert st["config"]["car_config_path"] == "configs/cars/car_usb.yaml"
        assert st["wifi_ssid"] is None
        assert st["wifi_last4"] is None

        # Effective calibration merges car_usb steering/throttle with USB Relay 127.0.0.1:23459 endpoints
        cal = client.get("/api/car/calibration").json()["calibration"]
        assert cal["steering_center"] == 113
        assert cal["speed_scale"] == pytest.approx(0.8)
        assert cal["car_ip"] == "127.0.0.1"
        assert cal["control_port"] == 23459
        assert cal["rtsp_url"] == "rtsp://127.0.0.1:8554/live/ch00_1"

        # Now PC connects to Car 1's WiFi ("WIFI_FPV_1111") -> pressing Start on port 8001 MUST NOT switch preset!
        current_ssid["val"] = "WIFI_FPV_1111"
        det = client.post("/api/car/detect-wifi").json()
        assert det["skipped"] is True
        assert det["car_config_path"] == "configs/cars/car_usb.yaml"

        start_res = client.post("/api/start", json={"drive_mode": "manual", "record_enabled": False})
        assert start_res.status_code == 200
        assert _wait_until(lambda: len(seen_cals) >= 1, timeout=3.0)
        assert seen_cals[-1].protocol.car_ip == "127.0.0.1"
        assert seen_cals[-1].protocol.control_port == 23459
        assert seen_cals[-1].protocol.steering_center == 113
        assert client.get("/api/status").json()["config"]["car_config_path"] == "configs/cars/car_usb.yaml"
        client.post("/api/stop")

        # Switching back to PC WiFi transport re-enables WiFi detection; manual selection stays locked across WiFi change
        client.post("/api/settings", json={"car_transport": "wifi", "car_config_path": "configs/cars/car_usb.yaml"})
        current_ssid["val"] = "WIFI_FPV_1111"
        client.post("/api/start", json={"drive_mode": "manual", "record_enabled": False})
        assert _wait_until(lambda: len(seen_cals) >= 2, timeout=3.0)
        assert seen_cals[-1].protocol.car_ip == "172.16.11.1"
        assert seen_cals[-1].protocol.steering_center == 113  # Manual lock preserved!
        client.post("/api/stop")





