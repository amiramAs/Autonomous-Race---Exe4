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
