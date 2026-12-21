"""Threaded latest-frame USB/overhead webcam VideoSource (Task 4.6 / Phase 2 F1 ready)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from src.core.interfaces import VideoSource
from src.core.models import Frame

_DSHOW_VIDEO_RE = re.compile(r'"([^"]+)"\s+\(video\)\s*$')


@dataclass(frozen=True)
class WebcamDeviceInfo:
    """Metadata describing a detected local webcam device."""

    index: int
    label: str
    width: int = 0
    height: int = 0
    fps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 1),
        }


def _open_webcam_capture(index: int) -> cv2.VideoCapture:
    """Open a local webcam index, preferring DirectShow on Windows for fast reliable init."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(int(index))


def _list_windows_dshow_video_names(ffmpeg_bin: str | None = None) -> list[str]:
    """Enumerate Windows DirectShow video device names in OpenCV CAP_DSHOW index order via ffmpeg."""
    if sys.platform != "win32":
        return []
    resolved = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved:
        return []
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [resolved, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            creationflags=creationflags,
            check=False,
        )
    except Exception:
        return []

    names: list[str] = []
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    for line in combined.splitlines():
        m = _DSHOW_VIDEO_RE.search(line.strip())
        if m:
            names.append(m.group(1).strip())
    return names


def list_available_webcams(
    max_index: int = 5,
    *,
    active_device: WebcamDeviceInfo | None = None,
    capture_factory: Callable[[int], Any] | None = None,
) -> list[WebcamDeviceInfo]:
    """Probe webcam indices [0, max_index) without disrupting an already-open device."""
    # Fast, non-disruptive Windows DirectShow enumeration with real friendly names when ffmpeg is present
    if capture_factory is None and sys.platform == "win32":
        dshow_names = _list_windows_dshow_video_names()
        if dshow_names:
            devices: list[WebcamDeviceInfo] = []
            for idx, name in enumerate(dshow_names[: max(len(dshow_names), int(max_index))]):
                if active_device is not None and idx == active_device.index:
                    res_str = (
                        f" ({active_device.width}x{active_device.height})"
                        if (active_device.width > 0 and active_device.height > 0)
                        else ""
                    )
                    devices.append(
                        WebcamDeviceInfo(
                            index=idx,
                            label=f"Camera {idx}: {name}{res_str}",
                            width=active_device.width,
                            height=active_device.height,
                            fps=active_device.fps,
                        )
                    )
                else:
                    devices.append(
                        WebcamDeviceInfo(
                            index=idx,
                            label=f"Camera {idx}: {name}",
                            width=0,
                            height=0,
                            fps=0.0,
                        )
                    )
            return devices

    devices = []
    opener = capture_factory or _open_webcam_capture

    prev_log_level: int | None = None
    cv_logging = getattr(getattr(cv2, "utils", None), "logging", None)
    if cv_logging is not None and hasattr(cv_logging, "getLogLevel") and hasattr(cv_logging, "setLogLevel"):
        try:
            prev_log_level = int(cv_logging.getLogLevel())
            cv_logging.setLogLevel(cv_logging.LOG_LEVEL_SILENT)
        except Exception:
            prev_log_level = None

    try:
        for idx in range(max(0, int(max_index))):
            if active_device is not None and idx == active_device.index:
                devices.append(active_device)
                continue
            cap: Any = None
            try:
                cap = opener(idx)
                if cap is not None and cap.isOpened():
                    w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
                    h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    res_str = f" ({w}x{h})" if (w > 0 and h > 0) else ""
                    devices.append(
                        WebcamDeviceInfo(
                            index=idx,
                            label=f"Camera {idx}{res_str}",
                            width=w,
                            height=h,
                            fps=fps if 1.0 <= fps <= 120.0 else 0.0,
                        )
                    )
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
    finally:
        if prev_log_level is not None and cv_logging is not None:
            try:
                cv_logging.setLogLevel(prev_log_level)
            except Exception:
                pass

    return devices


class WebcamVideoSource(VideoSource):
    """Background-threaded local webcam VideoSource keeping the newest frame with zero lag.

    Implements the standard ``VideoSource`` contract (ready for Phase 2 overhead perception)
    and adds non-blocking ``read_latest()`` for zero-latency parallel recording alongside FPV.
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        width: int | None = 640,
        height: int | None = 480,
        nominal_fps: float = 30.0,
        read_timeout_s: float = 2.0,
        first_frame_timeout_s: float = 6.0,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        if int(device_index) < 0:
            raise ValueError(f"device_index must be >= 0, got {device_index}")
        self.device_index = int(device_index)
        self.requested_width = int(width) if width is not None else None
        self.requested_height = int(height) if height is not None else None
        self._fps = float(nominal_fps)
        self._measured_fps: float = 0.0
        self.read_timeout_s = float(read_timeout_s)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self._capture_factory = capture_factory

        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()

        self._latest_image: np.ndarray | None = None
        self._latest_timestamp: float = 0.0
        self._latest_seq: int = 0
        self._last_delivered_seq: int = 0
        self._start_time: float = 0.0
        self._stream_ended: bool = False
        self._last_error: str = ""
        self.frames_captured: int = 0

    def _reader_loop(self) -> None:
        last_t: float | None = None
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            try:
                ok, img = cap.read()
            except Exception as exc:
                with self._cond:
                    self._last_error = str(exc)
                    self._stream_ended = True
                    self._cond.notify_all()
                break

            if not ok or img is None:
                with self._cond:
                    if not self._stop_event.is_set():
                        self._last_error = f"Webcam {self.device_index} stream disconnected."
                    self._stream_ended = True
                    self._cond.notify_all()
                break

            now = time.perf_counter()
            if last_t is not None:
                dt = max(now - last_t, 1e-6)
                inst_fps = min(120.0, 1.0 / dt)
                self._measured_fps = inst_fps if self._measured_fps <= 0.0 else (0.85 * self._measured_fps + 0.15 * inst_fps)
            last_t = now

            with self._cond:
                self._latest_image = img
                self._latest_timestamp = now - self._start_time
                self._latest_seq += 1
                self.frames_captured += 1
                self._cond.notify_all()

    def _wait_for_first_frame(self, timeout_s: float) -> bool:
        deadline = time.perf_counter() + max(0.1, float(timeout_s))
        with self._cond:
            while self._latest_seq == 0 and not self._stream_ended and not self._stop_event.is_set():
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=min(0.05, remaining))
            return self._latest_seq > 0 and self._latest_image is not None

    def open(self) -> None:
        """Open the webcam device and start background latest-frame capture."""
        if self._cap is not None:
            return
        opener = self._capture_factory or _open_webcam_capture
        cap = opener(self.device_index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            raise ConnectionError(f"Failed to open overhead webcam (Camera {self.device_index}).")

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.requested_width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
            if self.requested_height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
            if self._fps > 0:
                cap.set(cv2.CAP_PROP_FPS, float(self._fps))
        except Exception:
            pass

        detected_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 5.0 <= detected_fps <= 120.0:
            self._fps = detected_fps

        with self._cond:
            self._cap = cap
            self._stop_event.clear()
            self._stream_ended = False
            self._last_error = ""
            self._latest_image = None
            self._latest_timestamp = 0.0
            self._latest_seq = 0
            self._last_delivered_seq = 0
            self._measured_fps = 0.0
            self.frames_captured = 0
            self._start_time = time.perf_counter()

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"overhead-webcam-{self.device_index}",
            daemon=True,
        )
        self._thread.start()

        if not self._wait_for_first_frame(self.first_frame_timeout_s):
            err = self._last_error or f"Overhead webcam (Camera {self.device_index}) delivered no frames."
            self.close()
            raise ConnectionError(err)

    def read(self) -> Frame | None:
        """Block up to read_timeout_s for the next fresh frame (standard VideoSource API)."""
        if self._cap is None:
            raise RuntimeError("WebcamVideoSource must be opened before calling read().")

        deadline = time.perf_counter() + self.read_timeout_s
        with self._cond:
            while True:
                if self._latest_seq > self._last_delivered_seq and self._latest_image is not None:
                    img = self._latest_image.copy()
                    seq = self._latest_seq
                    ts = self._latest_timestamp
                    self._last_delivered_seq = seq
                    return Frame(image=img, frame_id=seq - 1, timestamp=ts, fps=self._fps)
                if self._stream_ended or self._stop_event.is_set():
                    return None
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=min(0.05, remaining))

    def read_latest(self) -> Frame | None:
        """Immediately return the most recent captured Frame without blocking, or None."""
        with self._cond:
            if self._cap is None or self._stream_ended or self._latest_image is None:
                return None
            return Frame(
                image=self._latest_image.copy(),
                frame_id=max(0, self._latest_seq - 1),
                timestamp=self._latest_timestamp,
                fps=self._fps,
            )

    def wait_for_latest(self, last_seq: int, timeout: float = 0.4) -> tuple[int, Frame | None]:
        """Wait for a frame newer than last_seq (used by live MJPEG preview)."""
        deadline = time.perf_counter() + max(0.01, float(timeout))
        with self._cond:
            while self._latest_seq == last_seq and not self._stream_ended and not self._stop_event.is_set():
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=min(0.05, remaining))
            if self._latest_image is None:
                return self._latest_seq, None
            return self._latest_seq, Frame(
                image=self._latest_image.copy(),
                frame_id=max(0, self._latest_seq - 1),
                timestamp=self._latest_timestamp,
                fps=self._fps,
            )

    def close(self) -> None:
        """Stop capture thread and release the webcam cleanly."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._thread = None
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def measured_fps(self) -> float:
        return self._measured_fps if self._measured_fps > 0.0 else self._fps

    @property
    def is_alive(self) -> bool:
        return self._cap is not None and not self._stream_ended and not self._stop_event.is_set()

    @property
    def frame_size(self) -> tuple[int, int] | None:
        with self._cond:
            if self._latest_image is None:
                return None
            h, w = self._latest_image.shape[:2]
            return (int(w), int(h))

    @property
    def last_error(self) -> str:
        with self._cond:
            return self._last_error

    def device_info(self) -> WebcamDeviceInfo:
        size = self.frame_size
        w, h = size if size is not None else (0, 0)
        res_str = f" ({w}x{h})" if (w > 0 and h > 0) else ""
        return WebcamDeviceInfo(
            index=self.device_index,
            label=f"Camera {self.device_index}{res_str}",
            width=w,
            height=h,
            fps=self.measured_fps,
        )
