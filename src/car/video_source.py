"""Threaded latest-frame RTSP VideoSource preventing OpenCV buffer latency buildup (FR-CAR-01)."""

from __future__ import annotations

from collections import deque
import os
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

VALID_RTSP_TRANSPORTS: tuple[str, ...] = ("udp", "tcp")
VALID_RTSP_BACKENDS: tuple[str, ...] = ("auto", "ffmpeg_pipe", "opencv")
_FFMPEG_ENV_LOCK = threading.Lock()


def build_ffmpeg_rtsp_options(*, transport: str = "udp", low_latency: bool = True) -> str:
    """Build an OPENCV_FFMPEG_CAPTURE_OPTIONS string for RTSP capture."""
    norm_transport = transport.strip().lower()
    if norm_transport not in VALID_RTSP_TRANSPORTS:
        raise ValueError(f"Unsupported rtsp_transport {transport!r}; expected one of {VALID_RTSP_TRANSPORTS}.")

    options = [f"rtsp_transport;{norm_transport}"]
    if low_latency:
        options.extend(
            [
                "fflags;nobuffer",
                "flags;low_delay",
                "max_delay;0",
                "reorder_queue_size;0",
            ]
        )
    return "|".join(options)


def build_ffmpeg_pipe_cmd(
    url: str,
    *,
    width: int = 640,
    height: int = 360,
    transport: str = "udp",
    low_latency: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build a direct FFmpeg command that disables H.264 multi-thread frame buffering."""
    norm_transport = transport.strip().lower()
    if norm_transport not in VALID_RTSP_TRANSPORTS:
        raise ValueError(f"Unsupported rtsp_transport {transport!r}; expected one of {VALID_RTSP_TRANSPORTS}.")

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-err_detect", "ignore_err"]
    if low_latency:
        cmd.extend(
            [
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-flags2",
                "fast",
                "-probesize",
                "32768",
                "-analyzeduration",
                "200000",
                "-threads",
                "1",
                "-max_delay",
                "0",
            ]
        )
    if url.lower().startswith("rtsp://"):
        cmd.extend(["-rtsp_transport", norm_transport])

    cmd.extend(
        [
            "-i",
            url,
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-sws_flags",
            "fast_bilinear",
            "-vf",
            f"scale={int(width)}:{int(height)}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
        ]
    )
    if low_latency:
        cmd.extend(["-flush_packets", "1"])
    cmd.append("pipe:1")
    return cmd


class _FfmpegPipeCapture:
    """VideoCapture-compatible direct FFmpeg stdout reader avoiding OpenCV H.264 frame-thread lag."""

    def __init__(
        self,
        url: str,
        *,
        width: int = 640,
        height: int = 360,
        transport: str = "udp",
        low_latency: bool = True,
        nominal_fps: float = 25.0,
        ffmpeg_bin: str | None = None,
    ) -> None:
        resolved_bin = ffmpeg_bin or shutil.which("ffmpeg")
        if not resolved_bin:
            raise FileNotFoundError("ffmpeg executable not found on PATH.")
        self.width = int(width)
        self.height = int(height)
        self._frame_bytes = self.width * self.height * 3
        self._fps = float(nominal_fps)
        self._closed = False
        self.stderr_lines: deque[str] = deque(maxlen=8)
        self.cmd = build_ffmpeg_pipe_cmd(
            url,
            width=self.width,
            height=self.height,
            transport=transport,
            low_latency=low_latency,
            ffmpeg_bin=resolved_bin,
        )
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="ffmpeg-stderr", daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        err = self._proc.stderr
        if err is None:
            return
        try:
            for raw in iter(err.readline, b""):
                line = raw.decode(errors="replace").strip()
                if line:
                    self.stderr_lines.append(line)
        except Exception:
            pass

    @property
    def last_error(self) -> str:
        return " | ".join(self.stderr_lines)

    def isOpened(self) -> bool:
        return not self._closed and self._proc.stdout is not None and self._proc.poll() is None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return self._fps
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._closed or self._proc.stdout is None:
            return False, None
        buf = bytearray(self._frame_bytes)
        view = memoryview(buf)
        got = 0
        try:
            while got < self._frame_bytes:
                chunk = self._proc.stdout.read(self._frame_bytes - got)
                if not chunk:
                    return False, None
                n = len(chunk)
                view[got : got + n] = chunk
                got += n
        except (OSError, ValueError):
            return False, None
        frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
        return True, frame

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Terminate/kill ffmpeg FIRST so any reader thread blocked on stdout.read() receives EOF
        # immediately (closing stdout before terminating can deadlock on Windows FileIO).
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=0.5)
        except Exception:
            pass
        try:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
        except Exception:
            pass
        try:
            if self._proc.stderr is not None:
                self._proc.stderr.close()
        except Exception:
            pass


def _open_cv_capture(url: str, backend: int | None) -> cv2.VideoCapture:
    if backend is None:
        return cv2.VideoCapture(url)
    return cv2.VideoCapture(url, backend)


class RtspVideoSource(VideoSource):
    """Background-threaded RTSP reader that always returns the newest frame with minimal buffer lag."""

    def __init__(
        self,
        rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1",
        *,
        nominal_fps: float = 25.0,
        read_timeout_s: float = 2.5,
        first_frame_timeout_s: float = 6.0,
        resize: tuple[int, int] | None = None,
        low_latency: bool = True,
        rtsp_transport: str = "udp",
        backend: str = "auto",
        capture_factory: Callable[[str], Any] | None = None,
    ) -> None:
        norm_transport = rtsp_transport.strip().lower()
        if norm_transport not in VALID_RTSP_TRANSPORTS:
            raise ValueError(
                f"Unsupported rtsp_transport {rtsp_transport!r}; expected one of {VALID_RTSP_TRANSPORTS}."
            )
        norm_backend = backend.strip().lower()
        if norm_backend not in VALID_RTSP_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_RTSP_BACKENDS}.")

        self.rtsp_url = rtsp_url
        self._fps = float(nominal_fps)
        self.read_timeout_s = float(read_timeout_s)
        self.first_frame_timeout_s = float(first_frame_timeout_s)
        self.resize = resize
        self.low_latency = bool(low_latency)
        self.rtsp_transport = norm_transport
        self.backend = norm_backend
        self.active_backend: str = norm_backend
        self.active_transport: str = norm_transport
        self.active_ffmpeg_options: str = ""
        self._custom_capture_factory = capture_factory

        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_ready = threading.Event()
        self._lock = threading.Lock()

        self._latest_image: np.ndarray | None = None
        self._latest_seq: int = 0
        self._last_delivered_seq: int = 0
        self._start_time: float = 0.0
        self.frames_captured: int = 0
        self.frames_dropped: int = 0
        self._stream_ended: bool = False

    def _open_capture_with_fallback(
        self,
        url: str,
        *,
        opener: Callable[[str, int | None], Any] = _open_cv_capture,
    ) -> Any:
        """Open RTSP stream with low-latency FFmpeg options and automatic transport/default fallback."""
        if self.backend in ("auto", "ffmpeg_pipe") and shutil.which("ffmpeg"):
            w, h = self.resize if self.resize is not None else (640, 360)
            try:
                cap = _FfmpegPipeCapture(
                    url,
                    width=w,
                    height=h,
                    transport=self.rtsp_transport,
                    low_latency=self.low_latency,
                    nominal_fps=self._fps,
                )
                if cap.isOpened():
                    self.active_backend = "ffmpeg_pipe"
                    self.active_transport = self.rtsp_transport
                    self.active_ffmpeg_options = " ".join(cap.cmd)
                    return cap
                cap.release()
            except Exception:
                pass

        alt_transport = "tcp" if self.rtsp_transport == "udp" else "udp"
        attempts: list[tuple[str, str, int | None]] = [
            (
                self.rtsp_transport,
                build_ffmpeg_rtsp_options(transport=self.rtsp_transport, low_latency=self.low_latency),
                cv2.CAP_FFMPEG,
            ),
            (
                alt_transport,
                build_ffmpeg_rtsp_options(transport=alt_transport, low_latency=self.low_latency),
                cv2.CAP_FFMPEG,
            ),
            ("default", "", None),
        ]

        last_cap: Any = None
        for transport_label, ffmpeg_opts, backend in attempts:
            with _FFMPEG_ENV_LOCK:
                prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                try:
                    if ffmpeg_opts:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_opts
                    else:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    cap = opener(url, backend)
                finally:
                    if prev_opts is None:
                        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                    else:
                        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts

            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.active_backend = "opencv"
                self.active_transport = transport_label
                self.active_ffmpeg_options = ffmpeg_opts
                return cap

            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                last_cap = cap

        return last_cap

    def _default_capture_factory(self, url: str) -> Any:
        return self._open_capture_with_fallback(url)

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, img = cap.read()
            if not ok or img is None:
                self._stream_ended = True
                self._frame_ready.set()
                break
            if self.resize is not None and (img.shape[1], img.shape[0]) != self.resize:
                img = cv2.resize(img, self.resize, interpolation=cv2.INTER_AREA)
            with self._lock:
                if self._latest_seq > self._last_delivered_seq:
                    self.frames_dropped += 1
                self._latest_image = img
                self._latest_seq += 1
                self.frames_captured += 1
            self._frame_ready.set()

    def _start_reader_thread(self, cap: Any) -> None:
        detected_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if 5.0 <= detected_fps <= 120.0:
            self._fps = detected_fps

        self._cap = cap
        self._stop_event.clear()
        self._frame_ready.clear()
        self._stream_ended = False
        self._latest_image = None
        self._latest_seq = 0
        self._last_delivered_seq = 0
        self.frames_captured = 0
        self.frames_dropped = 0
        self._start_time = time.perf_counter()

        self._thread = threading.Thread(target=self._reader_loop, name="car-rtsp-reader", daemon=True)
        self._thread.start()

    def _wait_for_first_frame(self, timeout_s: float) -> bool:
        """Wait until the reader thread delivers at least one frame or the stream ends."""
        deadline = time.perf_counter() + max(0.1, float(timeout_s))
        while True:
            with self._lock:
                if self._latest_seq > 0 and self._latest_image is not None:
                    return True
                if self._stream_ended:
                    return False
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return False
            self._frame_ready.wait(timeout=min(0.05, remaining))

    def open(self) -> None:
        """Connect to the RTSP camera stream and start background latest-frame draining."""
        factory = self._custom_capture_factory or self._default_capture_factory
        cap = factory(self.rtsp_url)
        if cap is None or not cap.isOpened():
            raise ConnectionError(f"Failed to open RTSP video stream: {self.rtsp_url}")

        self._start_reader_thread(cap)

        # ffmpeg subprocess returns before RTSP handshake & first IDR keyframe finish (~1-3s).
        # Wait for the first frame so callers' first read() does not prematurely time out,
        # and automatically fall back to OpenCV if ffmpeg_pipe fails to produce a frame.
        if self._custom_capture_factory is None and self.active_backend == "ffmpeg_pipe":
            if not self._wait_for_first_frame(self.first_frame_timeout_s):
                self.close()
                if self.backend == "auto":
                    prev_backend = self.backend
                    self.backend = "opencv"
                    try:
                        cv_cap = self._open_capture_with_fallback(self.rtsp_url)
                    finally:
                        self.backend = prev_backend
                    if cv_cap is None or not cv_cap.isOpened():
                        raise ConnectionError(f"Failed to open RTSP video stream: {self.rtsp_url}")
                    self._start_reader_thread(cv_cap)
                else:
                    raise ConnectionError(
                        f"FFmpeg pipe did not receive a frame within {self.first_frame_timeout_s:.1f}s: {self.rtsp_url}"
                    )

    def read(self) -> Frame | None:
        """Wait up to read_timeout_s for a fresh frame and return it, or None on disconnect/timeout."""
        if self._cap is None:
            raise RuntimeError("RtspVideoSource must be opened before calling read().")

        deadline = time.perf_counter() + self.read_timeout_s
        while True:
            with self._lock:
                if self._latest_seq > self._last_delivered_seq and self._latest_image is not None:
                    img = self._latest_image.copy()
                    seq = self._latest_seq
                    self._last_delivered_seq = seq
                    self._frame_ready.clear()
                    return Frame(
                        image=img,
                        frame_id=seq - 1,
                        timestamp=time.perf_counter() - self._start_time,
                        fps=self._fps,
                    )
                if self._stream_ended:
                    return None

            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return None
            self._frame_ready.wait(timeout=min(0.05, remaining))

    def close(self) -> None:
        """Stop reader thread and release capture cleanly without blocking on stalled pipes."""
        self._stop_event.set()
        self._frame_ready.set()
        cap = self._cap
        # For subprocess pipes, terminate the child process first to unblock stdout.read() immediately
        if isinstance(cap, _FfmpegPipeCapture):
            try:
                if cap._proc.poll() is None:
                    cap._proc.terminate()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if cap is not None:
            try:
                cap.release()
            finally:
                self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def is_alive(self) -> bool:
        """Return True while the RTSP capture is open and the stream has not ended."""
        return self._cap is not None and not self._stream_ended

    @property
    def last_error(self) -> str:
        """Return the last backend diagnostic error (if any)."""
        cap = self._cap
        if cap is not None and hasattr(cap, "last_error"):
            return str(cap.last_error)
        return ""
