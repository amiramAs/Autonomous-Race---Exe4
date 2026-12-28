"""Synchronized race recorder saving original.mp4, overlay.mp4, and commands.csv (FR-OVL-02)."""

from __future__ import annotations

import csv
from pathlib import Path
from types import TracebackType
from typing import IO, Any

import cv2
import numpy as np

from src.core.models import ControlCommand, Frame

CSV_HEADER = ("time", "frame", "wheel", "speed")


class RaceRecorder:
    """Records synchronized original video, overlay video, and per-frame commands CSV."""

    def __init__(
        self,
        output_dir: str | Path,
        fps: float = 25.0,
        frame_size: tuple[int, int] | None = None,  # (width, height)
        fourcc: str = "mp4v",
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.output_dir = Path(output_dir)
        self.fps = float(fps)
        self._frame_size = frame_size
        self._fourcc_str = fourcc

        self._orig_writer: cv2.VideoWriter | None = None
        self._ovl_writer: cv2.VideoWriter | None = None
        self._overhead_writer: cv2.VideoWriter | None = None
        self._overhead_size: tuple[int, int] | None = None
        self._last_overhead_img: np.ndarray | None = None
        self._csv_file: IO[str] | None = None
        self._csv_writer: Any = None
        self._gates_mapper: Any = None
        self._start_timestamp: float | None = None
        self.frames_recorded: int = 0
        self.overhead_frames_recorded: int = 0
        self._is_open = False

    @property
    def original_video_path(self) -> Path:
        return self.output_dir / "original.mp4"

    @property
    def overlay_video_path(self) -> Path:
        return self.output_dir / "overlay.mp4"

    @property
    def overhead_video_path(self) -> Path:
        return self.output_dir / "overhead.mp4"

    @property
    def csv_path(self) -> Path:
        return self.output_dir / "commands.csv"

    @property
    def gates_map_csv_path(self) -> Path:
        return self.output_dir / "gates_map.csv"

    def set_gates_mapper(self, mapper: Any) -> None:
        """Attach a Phase 2 GateArenaMapper so gates_map.csv is saved alongside commands.csv."""
        self._gates_mapper = mapper
        if self._is_open and mapper is not None and hasattr(mapper, "write_csv"):
            mapper.write_csv(self.gates_map_csv_path)

    def open(self) -> None:
        """Create output directory and open the CSV log (video writers open lazily on first frame if size unset)."""
        if self._is_open:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(CSV_HEADER)
        if self._frame_size is not None:
            self._open_video_writers(self._frame_size)
        self._is_open = True

    def _open_video_writers(self, size: tuple[int, int]) -> None:
        fourcc = cv2.VideoWriter_fourcc(*self._fourcc_str)
        self._orig_writer = cv2.VideoWriter(str(self.original_video_path), fourcc, self.fps, size)
        self._ovl_writer = cv2.VideoWriter(str(self.overlay_video_path), fourcc, self.fps, size)
        if not self._orig_writer.isOpened() or not self._ovl_writer.isOpened():
            raise RuntimeError(f"Failed to initialize VideoWriter in {self.output_dir} with codec {self._fourcc_str!r}.")
        self._frame_size = size

    def _open_overhead_writer(self, size: tuple[int, int]) -> None:
        fourcc = cv2.VideoWriter_fourcc(*self._fourcc_str)
        self._overhead_writer = cv2.VideoWriter(str(self.overhead_video_path), fourcc, self.fps, size)
        if not self._overhead_writer.isOpened():
            raise RuntimeError(
                f"Failed to initialize overhead VideoWriter in {self.output_dir} with codec {self._fourcc_str!r}."
            )
        self._overhead_size = size

    def record(
        self,
        frame: Frame,
        overlay_image: np.ndarray,
        command: ControlCommand,
        overhead_frame: Frame | np.ndarray | None = None,
    ) -> None:
        """Write one synchronized frame across original.mp4, overlay.mp4, commands.csv, and optional overhead.mp4."""
        if not self._is_open:
            self.open()

        h, w = frame.image.shape[:2]
        if self._orig_writer is None:
            self._open_video_writers((w, h))

        assert self._frame_size is not None
        expected_w, expected_h = self._frame_size
        orig_img = frame.image
        if (w, h) != (expected_w, expected_h):
            orig_img = cv2.resize(orig_img, (expected_w, expected_h))
        ovl_img = overlay_image
        if (ovl_img.shape[1], ovl_img.shape[0]) != (expected_w, expected_h):
            ovl_img = cv2.resize(ovl_img, (expected_w, expected_h))

        assert self._orig_writer is not None and self._ovl_writer is not None and self._csv_writer is not None
        self._orig_writer.write(orig_img)
        self._ovl_writer.write(ovl_img)

        ov_img = overhead_frame.image if isinstance(overhead_frame, Frame) else overhead_frame
        if ov_img is not None:
            oh, ow = ov_img.shape[:2]
            if self._overhead_writer is None:
                self._open_overhead_writer((ow, oh))
                if self.frames_recorded > 0:
                    blank = np.zeros((oh, ow, 3), dtype=np.uint8)
                    for _ in range(self.frames_recorded):
                        assert self._overhead_writer is not None
                        self._overhead_writer.write(blank)
                        self.overhead_frames_recorded += 1
            assert self._overhead_size is not None and self._overhead_writer is not None
            exp_ow, exp_oh = self._overhead_size
            if (ow, oh) != (exp_ow, exp_oh):
                ov_img = cv2.resize(ov_img, (exp_ow, exp_oh))
            self._overhead_writer.write(ov_img)
            self._last_overhead_img = ov_img
            self.overhead_frames_recorded += 1
        elif self._overhead_writer is not None and self._overhead_size is not None:
            fallback = (
                self._last_overhead_img
                if self._last_overhead_img is not None
                else np.zeros((self._overhead_size[1], self._overhead_size[0], 3), dtype=np.uint8)
            )
            self._overhead_writer.write(fallback)
            self.overhead_frames_recorded += 1

        if self._start_timestamp is None:
            self._start_timestamp = frame.timestamp
        rel_time = max(0.0, frame.timestamp - self._start_timestamp)

        self._csv_writer.writerow(
            [
                f"{rel_time:.3f}",
                self.frames_recorded,
                f"{command.wheel:.2f}",
                f"{command.speed:.2f}",
            ]
        )
        self.frames_recorded += 1
        if self._gates_mapper is not None and (self.frames_recorded % 25 == 0) and hasattr(self._gates_mapper, "write_csv"):
            self._gates_mapper.write_csv(self.gates_map_csv_path)

    def close(self) -> None:
        """Flush and close video writers, commands.csv, and optional gates_map.csv cleanly."""
        if self._gates_mapper is not None and hasattr(self._gates_mapper, "write_csv"):
            try:
                self._gates_mapper.write_csv(self.gates_map_csv_path)
            except Exception:
                pass
        if self._orig_writer is not None:
            self._orig_writer.release()
            self._orig_writer = None
        if self._ovl_writer is not None:
            self._ovl_writer.release()
            self._ovl_writer = None
        if self._overhead_writer is not None:
            self._overhead_writer.release()
            self._overhead_writer = None
        self._overhead_size = None
        self._last_overhead_img = None
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        self._is_open = False

    def __enter__(self) -> RaceRecorder:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
