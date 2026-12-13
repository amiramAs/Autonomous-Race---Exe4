"""VideoFileSource implementing VideoSource over pre-recorded MP4/AVI videos."""

from __future__ import annotations

from pathlib import Path

import cv2

from src.core.interfaces import VideoSource
from src.core.models import Frame


class VideoFileSource(VideoSource):
    """Sequential VideoSource backed by an OpenCV VideoCapture file reader."""

    def __init__(
        self,
        path: str | Path,
        max_frames: int | None = None,
        resize: tuple[int, int] | None = None,  # (width, height)
    ) -> None:
        self.path = Path(path)
        self.max_frames = max_frames
        self.resize = resize
        self._cap: cv2.VideoCapture | None = None
        self._fps: float = 25.0
        self._frame_id: int = 0

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._fps = fps if fps > 0.0 else 25.0
        self._cap = cap
        self._frame_id = 0

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("VideoFileSource must be opened before calling read().")
        if self.max_frames is not None and self._frame_id >= self.max_frames:
            return None
        ok, img = self._cap.read()
        if not ok or img is None:
            return None
        if self.resize is not None and (img.shape[1], img.shape[0]) != self.resize:
            img = cv2.resize(img, self.resize, interpolation=cv2.INTER_AREA)
        fid = self._frame_id
        self._frame_id += 1
        return Frame(image=img, frame_id=fid, timestamp=fid / self._fps, fps=self._fps)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps
