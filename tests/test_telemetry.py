"""Unit and integration tests for Component 3: Overlay, RaceRecorder, and PassiveRunner."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import ControlCommand, Frame, LaneState
from src.telemetry import (
    CSV_HEADER,
    OverlayRenderer,
    PassiveRunner,
    PassthroughBaselineController,
    PassthroughBaselinePerception,
    RaceRecorder,
    VideoFileSource,
    WebcamDeviceInfo,
    WebcamVideoSource,
    list_available_webcams,
)


def _make_sample_video(path: Path, n_frames: int = 12, fps: float = 25.0, black_indices: set[int] | None = None) -> None:
    black_indices = black_indices or set()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    assert writer.isOpened()
    for i in range(n_frames):
        if i in black_indices:
            img = np.zeros((180, 320, 3), dtype=np.uint8)
        else:
            img = np.full((180, 320, 3), (46, 37, 33), dtype=np.uint8)
            cv2.line(img, (160, 175), (160, 95), (165, 165, 160), 5)
        writer.write(img)
    writer.release()


@pytest.mark.parametrize("shape", [(360, 640, 3), (1080, 1920, 3)])
def test_overlay_renders_valid_and_rejected_without_mutating_input(shape: tuple[int, int, int]) -> None:
    renderer = OverlayRenderer()
    raw = np.full(shape, (50, 45, 40), dtype=np.uint8)
    raw_copy = raw.copy()
    frame = Frame(image=raw, frame_id=3, timestamp=0.12, fps=25.0)
    h, w = shape[:2]

    valid_state = LaneState(
        is_valid=True,
        lateral_offset=0.1,
        heading_error=0.05,
        centerline_points=[(w // 2, int(h * 0.90)), (w // 2 + 20, int(h * 0.65))],
        confidence=0.92,
    )
    cmd = ControlCommand(wheel=55.0, speed=62.5)
    out = renderer.render(frame, valid_state, cmd, measured_fps=28.4, mode="SIM", lap=1, elapsed_time=14.2)

    assert out.shape == shape
    assert out.dtype == np.uint8
    assert np.array_equal(frame.image, raw_copy)  # Input frame untouched
    # Yellow centerline pixel (high G & R, low B) must appear along the line
    center_px = out[int(h * 0.90), w // 2]
    assert int(center_px[1]) > 200 and int(center_px[2]) > 200 and int(center_px[0]) < 60

    # Rejected frame renders cleanly without raising
    bad_out = renderer.render(frame, LaneState.invalid("black_frame"), ControlCommand.stop())
    assert bad_out.shape == shape

    # Reverse command renders cleanly without raising
    rev_out = renderer.render(frame, valid_state, ControlCommand(wheel=35.0, speed=-60.0), mode="SIM / MANUAL")
    assert rev_out.shape == shape


def test_overlay_single_centerline_point() -> None:
    renderer = OverlayRenderer()
    frame = Frame(image=np.zeros((360, 640, 3), dtype=np.uint8), frame_id=0, timestamp=0.0)
    state = LaneState(is_valid=True, centerline_points=[(320, 250)], confidence=0.8)
    out = renderer.render(frame, state, ControlCommand(wheel=45.0, speed=30.0))
    px = out[250, 320]
    assert int(px[1]) > 200 and int(px[2]) > 200


def test_race_recorder_writes_synchronized_videos_and_csv(tmp_path: Path) -> None:
    run_dir = tmp_path / "race_01"
    renderer = OverlayRenderer()
    n_frames = 15
    fps = 25.0

    with RaceRecorder(run_dir, fps=fps) as rec:
        for i in range(n_frames):
            img = np.full((180, 320, 3), (40 + i, 40, 40), dtype=np.uint8)
            frame = Frame(image=img, frame_id=i, timestamp=10.0 + i / fps, fps=fps)
            cmd = ControlCommand(wheel=50.0 + i * 0.5, speed=45.0)
            ovl = renderer.render(frame, LaneState(is_valid=True, confidence=0.9), cmd)
            rec.record(frame, ovl, cmd)

    assert rec.frames_recorded == n_frames
    assert rec.original_video_path.exists()
    assert rec.overlay_video_path.exists()
    assert rec.csv_path.exists()

    # Check CSV exact schema & values
    with rec.csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_HEADER
    assert len(rows) == n_frames + 1
    assert rows[1][0] == "0.000"
    assert rows[1][1] == "0"
    assert float(rows[1][2]) == pytest.approx(50.0)
    assert float(rows[1][3]) == pytest.approx(45.0)

    # Check both videos contain exact same number of readable frames
    for vpath in (rec.original_video_path, rec.overlay_video_path):
        cap = cv2.VideoCapture(str(vpath))
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        assert count == n_frames


def test_video_file_source_missing_file_raises(tmp_path: Path) -> None:
    src = VideoFileSource(tmp_path / "does_not_exist.mp4")
    with pytest.raises(FileNotFoundError):
        src.open()


def test_passive_runner_end_to_end_with_rejected_frames(tmp_path: Path) -> None:
    input_mp4 = tmp_path / "input.mp4"
    out_dir = tmp_path / "passive_out"
    _make_sample_video(input_mp4, n_frames=10, fps=25.0, black_indices={3, 7})

    source = VideoFileSource(input_mp4)
    runner = PassiveRunner(
        perception=PassthroughBaselinePerception(),
        controller=PassthroughBaselineController(),
    )
    summary = runner.run(source, output_dir=out_dir, show=False)

    assert summary.total_frames == 10
    assert summary.valid_frames == 8
    assert summary.rejected_frames == 2
    assert summary.rejected_ratio == pytest.approx(0.2)
    assert summary.avg_fps > 10.0
    assert summary.output_dir == out_dir
    assert "Passive Run Summary" in summary.format_report()

    # Verify recorded CSV has 10 rows and black frames got speed=0.0
    with (out_dir / "commands.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 11
    assert float(rows[4][3]) == pytest.approx(0.0)  # frame 3 (black)
    assert float(rows[8][3]) == pytest.approx(0.0)  # frame 7 (black)
    assert float(rows[1][3]) == pytest.approx(40.0)  # frame 0 (valid)


class _FakeWebcamCapture:
    """In-memory VideoCapture stand-in for offline WebcamVideoSource tests."""

    def __init__(self, *, opened: bool = True, width: int = 160, height: int = 120, fps: float = 30.0) -> None:
        self._opened = opened
        self.width = width
        self.height = height
        self.fps = fps
        self.released = False
        self._count = 0

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        img = np.full((self.height, self.width, 3), (200, 80, (self._count * 10) % 255), dtype=np.uint8)
        self._count += 1
        return True, img

    def release(self) -> None:
        self.released = True


def test_webcam_video_source_reads_and_closes_cleanly() -> None:
    cap = _FakeWebcamCapture(opened=True, width=160, height=120, fps=30.0)
    src = WebcamVideoSource(device_index=1, width=160, height=120, capture_factory=lambda _idx: cap)

    with src:
        assert src.is_alive is True
        assert src.frame_size == (160, 120)
        latest = src.read_latest()
        assert latest is not None
        assert latest.width == 160 and latest.height == 120
        nxt = src.read()
        assert nxt is not None
        assert nxt.width == 160 and nxt.height == 120
        info = src.device_info()
        assert info.index == 1 and info.width == 160 and info.height == 120

    assert cap.released is True
    assert src.is_alive is False


def test_webcam_video_source_open_failure_raises() -> None:
    src = WebcamVideoSource(device_index=3, capture_factory=lambda _idx: _FakeWebcamCapture(opened=False))
    with pytest.raises(ConnectionError, match="Camera 3"):
        src.open()


def test_list_available_webcams_skips_active_device() -> None:
    probed: list[int] = []

    def _factory(idx: int) -> _FakeWebcamCapture:
        probed.append(idx)
        return _FakeWebcamCapture(opened=(idx in (0, 2)), width=640, height=480, fps=30.0)

    active = WebcamDeviceInfo(index=1, label="Camera 1 (1280x720)", width=1280, height=720, fps=30.0)
    devices = list_available_webcams(max_index=4, active_device=active, capture_factory=_factory)

    assert 1 not in probed  # Active camera was NOT reopened/disturbed
    assert [d.index for d in devices] == [0, 1, 2]
    assert devices[1].label == "Camera 1 (1280x720)"


def test_race_recorder_writes_synchronized_overhead_video(tmp_path: Path) -> None:
    run_dir = tmp_path / "race_with_overhead"
    renderer = OverlayRenderer()
    n_frames = 10
    fps = 25.0

    with RaceRecorder(run_dir, fps=fps) as rec:
        for i in range(n_frames):
            img = np.full((180, 320, 3), (40, 40, 40), dtype=np.uint8)
            frame = Frame(image=img, frame_id=i, timestamp=i / fps, fps=fps)
            cmd = ControlCommand(wheel=50.0, speed=50.0)
            ovl = renderer.render(frame, LaneState(is_valid=True, confidence=0.9), cmd)
            oh_img = np.full((120, 160, 3), (220, 50, 30), dtype=np.uint8)
            oh_frame = Frame(image=oh_img, frame_id=i, timestamp=i / fps, fps=30.0)
            rec.record(frame, ovl, cmd, overhead_frame=oh_frame)

    assert rec.frames_recorded == n_frames
    assert rec.overhead_frames_recorded == n_frames
    assert rec.overhead_video_path.exists()

    cap = cv2.VideoCapture(str(rec.overhead_video_path))
    count = 0
    w, h = 0, 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        h, w = im.shape[:2]
        count += 1
    cap.release()
    assert count == n_frames
    assert (w, h) == (160, 120)


def test_race_recorder_overhead_mid_run_backfill_and_drop_hold(tmp_path: Path) -> None:
    run_dir = tmp_path / "race_overhead_mid"
    renderer = OverlayRenderer()
    fps = 25.0

    with RaceRecorder(run_dir, fps=fps) as rec:
        for i in range(8):
            img = np.full((180, 320, 3), (45, 45, 45), dtype=np.uint8)
            frame = Frame(image=img, frame_id=i, timestamp=i / fps, fps=fps)
            cmd = ControlCommand(wheel=50.0, speed=40.0)
            ovl = renderer.render(frame, LaneState(is_valid=True, confidence=0.9), cmd)
            oh = np.full((120, 160, 3), (30, 210, 40), dtype=np.uint8) if (3 <= i <= 5) else None
            rec.record(frame, ovl, cmd, overhead_frame=oh)

    assert rec.frames_recorded == 8
    assert rec.overhead_frames_recorded == 8
    cap = cv2.VideoCapture(str(rec.overhead_video_path))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 8


def test_overlay_draws_lane_safety_margins_lookahead_and_real_car_wifi_badge() -> None:
    renderer = OverlayRenderer(safety_margin_ratio=0.40)
    raw = np.full((360, 640, 3), (42, 42, 46), dtype=np.uint8)
    frame = Frame(image=raw, frame_id=12, timestamp=1.5, fps=30.0)
    state = LaneState(
        is_valid=True,
        lateral_offset=0.12,
        heading_error=-0.08,
        centerline_points=[(320, 350), (332, 260), (344, 210)],
        left_border_points=[(120, 350), (210, 260), (260, 210)],
        right_border_points=[(520, 350), (454, 260), (428, 210)],
        lane_left_edge_points=[(120, 350), (210, 260), (260, 210)],
        lane_right_edge_points=[(520, 350), (454, 260), (428, 210)],
        lookahead_point=(332, 260),
        confidence=0.96,
    )
    cmd = ControlCommand(wheel=64.0, speed=52.0)

    out_sim = renderer.render(frame, state, cmd, measured_fps=30.0, mode="SIM:AUTONOMOUS:dark_mat", lap=1, elapsed_time=1.5)
    out_real = renderer.render(
        frame,
        state,
        cmd,
        measured_fps=30.0,
        mode="REAL:AUTONOMOUS",
        elapsed_time=1.5,
        car_name="אביה_ישן",
        wifi_last4="4821",
    )

    assert out_real.shape == raw.shape
    # Safe center lane pixel (just left of centerline at y=300) should be tinted greener than raw asphalt
    safe_px = out_real[300, 295]
    assert int(safe_px[1]) > int(raw[300, 295, 1]) + 15
    # Left safety margin shoulder pixel (between left border and 40% inner guard at y=300) should be amber-tinted (R > B)
    margin_px = out_real[300, 200]
    assert int(margin_px[2]) > int(margin_px[0]) + 25
    # Target reticle white center dot at lookahead_point (332, 260)
    reticle_px = out_real[260, 332]
    assert int(reticle_px[0]) > 220 and int(reticle_px[1]) > 220 and int(reticle_px[2]) > 220
    # Real-car HUD row 1 differs from sim HUD row 1 due to car name + WiFi last-4 badge
    row1_diff = float(np.mean(np.abs(out_real[:28, 95:320].astype(np.float32) - out_sim[:28, 95:320].astype(np.float32))))
    assert row1_diff > 5.0


def test_wifi_ssid_parsing_and_car_preset_name() -> None:
    from src.car.wifi import car_preset_display_name, extract_wifi_last4, parse_netsh_ssid

    sample_netsh = """
    There is 1 interface on the system:
        Name                   : Wi-Fi
        State                  : connected
        SSID                   : WIFI_FPV_4821
        BSSID                  : ec:58:ea:29:b5:ec
    """
    ssid = parse_netsh_ssid(sample_netsh)
    assert ssid == "WIFI_FPV_4821"
    assert extract_wifi_last4(ssid) == "4821"
    assert extract_wifi_last4("AB") == "AB"
    assert extract_wifi_last4("   ") is None
    assert car_preset_display_name("configs/cars/אביה_ישן.yaml") == "אביה_ישן"
    assert car_preset_display_name("configs/car_calibration.yaml") == "Default"
    assert car_preset_display_name(None) is None
