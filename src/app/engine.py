"""Thread-safe session orchestrator for the Unified Web Control Center (Task 4.5).

Unifies Simulator, Real Car, and Recording (Passive) modes behind one engine with:
- Live Autonomous / Manual driving switch (Simulator & Real Car)
- Live Overlay ON/OFF toggle (without restarting the active run)
- Live Simulator track & surface theme switching
- Synchronized race recording (original.mp4, overlay.mp4, commands.csv)
- Safe dead-man manual timeout and instant Emergency Stop fail-safe
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np
import yaml

from src.autonomy import ContrastLanePerception, PurePursuitController
from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration, save_car_calibration
from src.car.measure_delay import measure_startup_delay_s
from src.car.protocol import CarProtocolConfig, build_udp_packet
from src.car.video_source import RtspVideoSource
from src.core.interfaces import CarActuator, Controller, Perception, VideoSource
from src.core.models import WHEEL_CENTER, ControlCommand, Frame, GroundTruth, LaneState
from src.simulator import SUPPORTED_THEMES, CarPhysicsConfig, FpvSimulator, TrackTheme
from src.simulator.manual import update_manual_controls
from src.telemetry import OverlayRenderer, RaceRecorder, VideoFileSource

SourceMode = Literal["sim", "real", "recording"]
DriveMode = Literal["autonomous", "manual"]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}
VALID_SOURCE_MODES: tuple[SourceMode, ...] = ("sim", "real", "recording")
VALID_DRIVE_MODES: tuple[DriveMode, ...] = ("autonomous", "manual")


@dataclass
class SessionConfig:
    """Mutable configuration controlled by the Web GUI."""

    source_mode: SourceMode = "sim"
    drive_mode: DriveMode = "autonomous"
    overlay_enabled: bool = True
    track_path: str = "configs/tracks/c_circuit.yaml"
    theme: TrackTheme = "dark_mat"
    video_path: str = ""
    loop_video: bool = True
    record_enabled: bool = False
    record_name: str = ""
    auto_speed_pct: float = 100.0
    manual_target_speed: float = 60.0
    car_config_path: str = "configs/car_calibration.yaml"
    car_dry_run: bool = False
    auto_delay_calibration: bool = True
    sim_fps: float = 25.0
    sim_delay_ms: int = 400


@dataclass
class ManualInputState:
    """Latest keyboard/touch control state with timestamp for dead-man timeout."""

    forward: bool = False
    brake: bool = False
    left: bool = False
    right: bool = False
    updated_at: float = 0.0


@dataclass
class TelemetrySnapshot:
    """Live telemetry pushed to the Web UI status endpoint."""

    fps: float = 0.0
    frame_id: int = 0
    wheel: float = WHEEL_CENTER
    speed: float = 0.0
    frame_valid: bool = True
    rejection_reason: str | None = None
    confidence: float = 0.0
    lap: int | None = None
    elapsed_time: float = 0.0
    lateral_offset: float | None = None
    speed_mps: float | None = None
    is_off_track: bool = False
    measured_delay_ms: float | None = None
    delay_frames: int | None = None


def _encode_jpeg(image: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame.")
    return buf.tobytes()


def _render_idle_frame(title: str = "READY", subtitle: str = "Select mode and press Start") -> bytes:
    canvas = np.full((360, 640, 3), (18, 20, 26), dtype=np.uint8)
    # Subtle grid accents
    for x in range(0, 640, 40):
        cv2.line(canvas, (x, 0), (x, 360), (26, 29, 38), 1)
    for y in range(0, 360, 40):
        cv2.line(canvas, (0, y), (640, y), (26, 29, 38), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(title, font, 1.05, 2)
    cv2.putText(canvas, title, ((640 - tw) // 2, 168), font, 1.05, (235, 240, 248), 2, cv2.LINE_AA)

    (sw, _), _ = cv2.getTextSize(subtitle, font, 0.58, 1)
    cv2.putText(canvas, subtitle, ((640 - sw) // 2, 205), font, 0.58, (148, 163, 184), 1, cv2.LINE_AA)
    return _encode_jpeg(canvas, quality=85)


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h == target_h:
        return image
    scale = target_h / float(h)
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, target_h), interpolation=interp)


def _compose_sim_display(fpv_img: np.ndarray, minimap_img: np.ndarray, height: int = 360) -> np.ndarray:
    fpv_disp = _resize_to_height(fpv_img, height)
    mini_disp = cv2.resize(minimap_img, (height, height), interpolation=cv2.INTER_AREA)
    sep = np.full((height, 2, 3), (52, 58, 70), dtype=np.uint8)
    return np.hstack([fpv_disp, sep, mini_disp])


class AppSessionManager:
    """Orchestrates live Simulator, Real Car, and Recording sessions for the Web GUI."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        perception_factory: Callable[[], Perception] = ContrastLanePerception,
        controller_factory: Callable[[], Controller] = PurePursuitController,
        real_source_factory: Callable[[CarCalibration], VideoSource] | None = None,
        real_actuator_factory: Callable[[CarCalibration, bool], CarActuator] | None = None,
        manual_timeout_s: float = 0.6,
        sim_display_height: int = 360,
        video_display_height: int = 450,
    ) -> None:
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
        self._perception_factory = perception_factory
        self._controller_factory = controller_factory
        self._real_source_factory = real_source_factory or (lambda cal: RtspVideoSource(rtsp_url=cal.protocol.rtsp_url))
        self._real_actuator_factory = real_actuator_factory or (
            lambda cal, dry_run: WifiCarActuator(cal.protocol, dry_run=dry_run)
        )
        self.manual_timeout_s = max(0.1, float(manual_timeout_s))
        self.sim_display_height = int(sim_display_height)
        self.video_display_height = int(video_display_height)

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._config = SessionConfig()
        self._manual = ManualInputState()
        self._telemetry = TelemetrySnapshot()

        self._state: str = "idle"  # idle | running | stopped | estopped | error
        self._last_error: str | None = None
        self._active_track_name: str = ""
        self._active_recording_dir: str | None = None
        self._active_actuator: CarActuator | None = None
        self._active_calibration: CarCalibration | None = None

        # Pending live commands applied safely inside the worker loop
        self._pending_reset: bool = False
        self._pending_track_reload: bool = False
        self._pending_theme_change: bool = False
        self._pending_drive_mode_change: bool = False
        self._pending_delay_change: bool = False

        # Frame broadcast buffer
        self._latest_jpeg: bytes = _render_idle_frame()
        self._frame_seq: int = 1

        # Auto-select first discovered track and video if available
        options = self.get_options()
        if options["tracks"] and not self._resolve_path(self._config.track_path).exists():
            self._config.track_path = options["tracks"][0]["path"]
        if options["videos"]:
            self._config.video_path = options["videos"][0]["path"]

    # --- Discovery & Configuration Helpers ---

    def _resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)

    def _to_rel_posix(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def _discover_tracks(self) -> list[dict[str, str]]:
        tracks_dir = self.project_root / "configs" / "tracks"
        if not tracks_dir.exists():
            return []
        result: list[dict[str, str]] = []
        for path in sorted(tracks_dir.glob("*.yaml")):
            label = path.stem.replace("_", " ").title()
            try:
                with path.open("r", encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh) or {}
                if isinstance(raw, dict) and raw.get("name"):
                    label = str(raw["name"])
            except Exception:
                pass
            result.append({"path": self._to_rel_posix(path), "name": label, "id": path.stem})
        return result

    def _discover_videos(self) -> list[dict[str, str]]:
        videos: list[dict[str, str]] = []
        seen: set[str] = set()

        def _scan(base: Path, prefix: str) -> None:
            if not base.exists():
                return
            for p in sorted(base.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                rel = self._to_rel_posix(p)
                if rel in seen:
                    continue
                seen.add(rel)
                sub = p.relative_to(base).as_posix()
                videos.append({"path": rel, "label": f"{prefix}: {sub}"})

        _scan(self.project_root / "data" / "sample_videos", "Sample")
        _scan(self.project_root / "recordings", "Recording")
        return videos

    def _load_calibration(self, path_str: str) -> CarCalibration:
        cfg_path = self._resolve_path(path_str)
        if cfg_path.exists():
            return load_car_calibration(cfg_path)
        return CarCalibration(protocol=CarProtocolConfig())

    def _discover_car_presets(self) -> list[dict[str, str]]:
        """Discover default car calibration plus named presets in configs/cars/*.yaml."""
        presets: list[dict[str, str]] = [
            {
                "id": "default",
                "name": "Default (car_calibration)",
                "path": "configs/car_calibration.yaml",
            }
        ]
        cars_dir = self.project_root / "configs" / "cars"
        if cars_dir.exists():
            for p in sorted(cars_dir.glob("*.yaml")):
                presets.append(
                    {
                        "id": p.stem,
                        "name": p.stem,
                        "path": self._to_rel_posix(p),
                    }
                )
        return presets

    @staticmethod
    def _serialize_calibration(cal: CarCalibration, path_str: str) -> dict[str, Any]:
        p = cal.protocol
        return {
            "path": path_str,
            "car_ip": p.car_ip,
            "control_port": p.control_port,
            "rtsp_url": p.rtsp_url,
            "speed_scale": cal.speed_scale,
            "steering_center": p.steering_center,
            "steering_min": p.steering_min,
            "steering_max": p.steering_max,
            "invert_steering": p.invert_steering,
            "throttle_stop": p.throttle_stop,
            "throttle_min_forward": p.throttle_min_forward,
            "throttle_max_forward": p.throttle_max_forward,
            "invert_throttle": p.invert_throttle,
        }

    def get_car_calibration(self) -> dict[str, Any]:
        """Return active physical car calibration fields and available presets."""
        with self._lock:
            cal_path = self._config.car_config_path
        cal = self._load_calibration(cal_path)
        return {
            "calibration": self._serialize_calibration(cal, cal_path),
            "car_presets": self._discover_car_presets(),
        }

    def test_car_steering(self, steer_byte: int, *, send_udp: bool = True) -> dict[str, Any]:
        """Safely transmit a steering-only (neutral throttle 0x80) UDP test packet to the physical car."""
        clamped_steer = max(0, min(255, int(steer_byte)))
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            if running and self._config.source_mode == "real" and self._config.drive_mode == "autonomous":
                raise RuntimeError("Stop autonomous driving before calibrating steering.")
            cal_path = self._config.car_config_path
            dry_run = self._config.car_dry_run
            active_actuator = self._active_actuator

        cal = self._load_calibration(cal_path)
        pkt = build_udp_packet(clamped_steer, cal.protocol.throttle_stop, cal.protocol)

        if send_udp and not dry_run:
            if isinstance(active_actuator, WifiCarActuator):
                with active_actuator._lock:
                    active_actuator._latest_packet = pkt
                active_actuator._transmit(pkt)
            else:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    addr = (cal.protocol.car_ip, cal.protocol.control_port)
                    for i in range(3):
                        sock.sendto(pkt, addr)
                        if i < 2:
                            time.sleep(0.01)
                except OSError:
                    pass
                finally:
                    sock.close()

        return {
            "ok": True,
            "steer_byte": clamped_steer,
            "throttle_byte": cal.protocol.throttle_stop,
            "packet_hex": pkt.hex(" "),
        }

    def test_car_throttle(
        self,
        throttle_byte: int,
        *,
        duration_s: float = 0.25,
        steer_byte: int | None = None,
        send_udp: bool = True,
    ) -> dict[str, Any]:
        """Safely transmit a short forward throttle pulse and always follow with a neutral stop burst."""
        clamped_throttle = max(0, min(255, int(throttle_byte)))
        pulse_s = max(0.05, min(1.0, float(duration_s)))
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            if running and self._config.source_mode == "real" and self._config.drive_mode == "autonomous":
                raise RuntimeError("Stop autonomous driving before calibrating throttle.")
            cal_path = self._config.car_config_path
            dry_run = self._config.car_dry_run
            active_actuator = self._active_actuator

        cal = self._load_calibration(cal_path)
        clamped_steer = max(0, min(255, int(steer_byte))) if steer_byte is not None else cal.protocol.steering_center
        pulse_pkt = build_udp_packet(clamped_steer, clamped_throttle, cal.protocol)
        stop_pkt = build_udp_packet(cal.protocol.steering_center, cal.protocol.throttle_stop, cal.protocol)

        if send_udp and not dry_run:
            if isinstance(active_actuator, WifiCarActuator):
                try:
                    with active_actuator._lock:
                        active_actuator._latest_packet = pulse_pkt
                    active_actuator._transmit(pulse_pkt)
                    if clamped_throttle != cal.protocol.throttle_stop:
                        time.sleep(pulse_s)
                finally:
                    with active_actuator._lock:
                        active_actuator._latest_packet = stop_pkt
                    for i in range(max(1, cal.protocol.stop_burst_count)):
                        active_actuator._transmit(stop_pkt)
                        if i + 1 < cal.protocol.stop_burst_count:
                            time.sleep(0.01)
            else:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                addr = (cal.protocol.car_ip, cal.protocol.control_port)
                try:
                    end_t = time.perf_counter() + pulse_s
                    while True:
                        sock.sendto(pulse_pkt, addr)
                        if clamped_throttle == cal.protocol.throttle_stop or time.perf_counter() >= end_t:
                            break
                        time.sleep(0.04)
                except OSError:
                    pass
                finally:
                    try:
                        for i in range(max(1, cal.protocol.stop_burst_count)):
                            sock.sendto(stop_pkt, addr)
                            if i + 1 < cal.protocol.stop_burst_count:
                                time.sleep(0.01)
                    except OSError:
                        pass
                    sock.close()

        return {
            "ok": True,
            "steer_byte": clamped_steer,
            "throttle_byte": clamped_throttle,
            "duration_s": round(pulse_s, 3),
            "packet_hex": pulse_pkt.hex(" "),
        }

    def save_car_calibration_preset(
        self,
        *,
        preset_name: str | None = None,
        steering_center: int,
        steering_min: int,
        steering_max: int,
        invert_steering: bool = False,
        throttle_min_forward: int | None = None,
        throttle_max_forward: int | None = None,
        invert_throttle: bool | None = None,
        speed_scale: float | None = None,
    ) -> dict[str, Any]:
        """Validate and persist steering/throttle calibration to a named preset or active file."""
        s_min = max(0, min(255, int(steering_min)))
        s_max = max(0, min(255, int(steering_max)))
        s_center = max(0, min(255, int(steering_center)))
        if s_min >= s_max:
            raise ValueError(f"steering_min ({s_min}) must be less than steering_max ({s_max}).")

        with self._lock:
            curr_path_str = self._config.car_config_path

        base_cal = self._load_calibration(curr_path_str)
        t_min = (
            max(0, min(255, int(throttle_min_forward)))
            if throttle_min_forward is not None
            else base_cal.protocol.throttle_min_forward
        )
        t_max = (
            max(0, min(255, int(throttle_max_forward)))
            if throttle_max_forward is not None
            else base_cal.protocol.throttle_max_forward
        )
        if t_min >= t_max:
            raise ValueError(f"throttle_min_forward ({t_min}) must be less than throttle_max_forward ({t_max}).")
        t_inv = bool(invert_throttle) if invert_throttle is not None else base_cal.protocol.invert_throttle
        new_scale = max(0.1, min(1.5, float(speed_scale))) if speed_scale is not None else base_cal.speed_scale

        updated_proto = replace(
            base_cal.protocol,
            steering_center=s_center,
            steering_min=s_min,
            steering_max=s_max,
            invert_steering=bool(invert_steering),
            throttle_min_forward=t_min,
            throttle_max_forward=t_max,
            invert_throttle=t_inv,
        )
        updated_cal = CarCalibration(protocol=updated_proto, speed_scale=new_scale)

        raw_name = (preset_name or "").strip()
        if raw_name:
            safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in raw_name).strip("_")
            if not safe_name:
                raise ValueError("Preset name must contain letters or digits.")
            if safe_name.lower() == "default":
                out_path = self.project_root / "configs" / "car_calibration.yaml"
            else:
                out_path = self.project_root / "configs" / "cars" / f"{safe_name}.yaml"
        else:
            out_path = self._resolve_path(curr_path_str)

        save_car_calibration(out_path, updated_cal)
        rel_path = self._to_rel_posix(out_path)

        with self._lock:
            self._config.car_config_path = rel_path
            if self._active_calibration is not None:
                self._active_calibration = updated_cal
            if isinstance(self._active_actuator, WifiCarActuator):
                self._active_actuator.config = updated_proto

        return {
            "ok": True,
            "path": rel_path,
            "calibration": self._serialize_calibration(updated_cal, rel_path),
            "options": self.get_options(),
            "status": self.get_status(),
        }

    def get_options(self) -> dict[str, Any]:
        """Return selectable tracks, themes, recorded videos, and car calibration presets."""
        with self._lock:
            cal_path = self._config.car_config_path
        cal = self._load_calibration(cal_path)
        return {
            "source_modes": list(VALID_SOURCE_MODES),
            "drive_modes": list(VALID_DRIVE_MODES),
            "tracks": self._discover_tracks(),
            "themes": list(SUPPORTED_THEMES),
            "videos": self._discover_videos(),
            "car_presets": self._discover_car_presets(),
            "calibration": self._serialize_calibration(cal, cal_path),
        }

    def get_status(self) -> dict[str, Any]:
        """Return full current status, active configuration, and telemetry snapshot."""
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            cfg = asdict(self._config)
            tel = asdict(self._telemetry)
            return {
                "running": running,
                "state": self._state,
                "config": cfg,
                "track_name": self._active_track_name,
                "recording_dir": self._active_recording_dir,
                "last_error": self._last_error,
                "telemetry": tel,
            }

    # --- Frame Streaming Helpers ---

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def get_latest_jpeg(self) -> bytes:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    # --- Settings & Controls API ---

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply settings; hot-applies overlay, drive mode, track, theme, and recording live."""
        must_stop_running = False
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            cfg = self._config

            if "source_mode" in updates and updates["source_mode"] is not None:
                mode = str(updates["source_mode"])
                if mode not in VALID_SOURCE_MODES:
                    raise ValueError(f"Unsupported source_mode: {mode!r}")
                if mode != cfg.source_mode:
                    cfg.source_mode = mode  # type: ignore[assignment]
                    # Default recording ON when entering Real Car mode, OFF when leaving (unless explicitly set)
                    if "record_enabled" not in updates or updates["record_enabled"] is None:
                        cfg.record_enabled = mode == "real"
                    if running:
                        must_stop_running = True

            if "drive_mode" in updates and updates["drive_mode"] is not None:
                dmode = str(updates["drive_mode"])
                if dmode not in VALID_DRIVE_MODES:
                    raise ValueError(f"Unsupported drive_mode: {dmode!r}")
                if dmode != cfg.drive_mode:
                    cfg.drive_mode = dmode  # type: ignore[assignment]
                    if running:
                        self._pending_drive_mode_change = True

            if "overlay_enabled" in updates and updates["overlay_enabled"] is not None:
                cfg.overlay_enabled = bool(updates["overlay_enabled"])

            if "track_path" in updates and updates["track_path"] is not None:
                tpath = str(updates["track_path"]).strip()
                if tpath and tpath != cfg.track_path:
                    cfg.track_path = tpath
                    if running and cfg.source_mode == "sim":
                        self._pending_track_reload = True

            if "theme" in updates and updates["theme"] is not None:
                theme = str(updates["theme"])
                if theme not in SUPPORTED_THEMES:
                    raise ValueError(f"Unsupported theme: {theme!r}. Expected one of {SUPPORTED_THEMES}")
                if theme != cfg.theme:
                    cfg.theme = theme  # type: ignore[assignment]
                    if running and cfg.source_mode == "sim":
                        self._pending_theme_change = True

            if "video_path" in updates and updates["video_path"] is not None:
                vpath = str(updates["video_path"]).strip()
                if vpath != cfg.video_path:
                    cfg.video_path = vpath
                    if running and cfg.source_mode == "recording":
                        must_stop_running = True

            if "loop_video" in updates and updates["loop_video"] is not None:
                cfg.loop_video = bool(updates["loop_video"])

            if "record_enabled" in updates and updates["record_enabled"] is not None:
                cfg.record_enabled = bool(updates["record_enabled"])

            if "record_name" in updates and updates["record_name"] is not None:
                cfg.record_name = str(updates["record_name"]).strip()

            if "auto_speed_pct" in updates and updates["auto_speed_pct"] is not None:
                val = float(updates["auto_speed_pct"])
                cfg.auto_speed_pct = max(10.0, min(100.0, val))

            if "manual_target_speed" in updates and updates["manual_target_speed"] is not None:
                val = float(updates["manual_target_speed"])
                cfg.manual_target_speed = max(10.0, min(100.0, val))

            if "car_config_path" in updates and updates["car_config_path"] is not None:
                new_cal_path = str(updates["car_config_path"]).strip() or "configs/car_calibration.yaml"
                if new_cal_path != cfg.car_config_path:
                    cfg.car_config_path = new_cal_path
                    if running and cfg.source_mode == "real":
                        new_cal = self._load_calibration(new_cal_path)
                        self._active_calibration = new_cal
                        if isinstance(self._active_actuator, WifiCarActuator):
                            self._active_actuator.config = new_cal.protocol

            if "car_dry_run" in updates and updates["car_dry_run"] is not None:
                dry = bool(updates["car_dry_run"])
                if dry != cfg.car_dry_run:
                    cfg.car_dry_run = dry
                    if running and cfg.source_mode == "real":
                        must_stop_running = True

            if "auto_delay_calibration" in updates and updates["auto_delay_calibration"] is not None:
                cfg.auto_delay_calibration = bool(updates["auto_delay_calibration"])

            if "sim_fps" in updates and updates["sim_fps"] is not None:
                cfg.sim_fps = max(5.0, min(60.0, float(updates["sim_fps"])))

            if "sim_delay_ms" in updates and updates["sim_delay_ms"] is not None:
                new_delay = max(100, min(1000, int(round(float(updates["sim_delay_ms"])))))
                if new_delay != cfg.sim_delay_ms:
                    cfg.sim_delay_ms = new_delay
                    if running and cfg.source_mode == "sim":
                        self._pending_delay_change = True

        if must_stop_running:
            self.stop()
        return self.get_status()

    @staticmethod
    def _direct_real_manual_command(
        *,
        forward: bool,
        brake: bool,
        left: bool,
        right: bool,
        target_speed: float,
    ) -> ControlCommand:
        """Immediate zero-ramp manual command for physical RC car control (eliminates virtual ramp lag)."""
        speed = 0.0 if (brake or not forward) else max(0.0, min(100.0, float(target_speed)))
        if left and not right:
            wheel = 0.0
        elif right and not left:
            wheel = 100.0
        else:
            wheel = WHEEL_CENTER
        return ControlCommand(wheel=wheel, speed=speed)

    def set_manual_input(
        self,
        *,
        forward: bool = False,
        brake: bool = False,
        left: bool = False,
        right: bool = False,
    ) -> None:
        """Update keyboard/touch manual control state and immediately transmit UDP in real-car manual mode."""
        fwd, brk, lft, rgt = bool(forward), bool(brake), bool(left), bool(right)
        immediate_actuator: CarActuator | None = None
        immediate_cmd: ControlCommand | None = None

        with self._lock:
            self._manual = ManualInputState(
                forward=fwd,
                brake=brk,
                left=lft,
                right=rgt,
                updated_at=time.monotonic(),
            )
            if (
                self._state == "running"
                and self._config.source_mode == "real"
                and self._config.drive_mode == "manual"
                and self._active_actuator is not None
                and self._active_calibration is not None
            ):
                raw_cmd = self._direct_real_manual_command(
                    forward=fwd,
                    brake=brk,
                    left=lft,
                    right=rgt,
                    target_speed=self._config.manual_target_speed,
                )
                immediate_cmd = self._active_calibration.scale_command(raw_cmd)
                immediate_actuator = self._active_actuator

        if immediate_actuator is not None and immediate_cmd is not None:
            try:
                immediate_actuator.send(immediate_cmd)
            except Exception:
                pass

    def reset_session(self) -> dict[str, Any]:
        """Request resetting the simulator car to the start line and resetting controller state."""
        with self._lock:
            self._pending_reset = True
            self._manual = ManualInputState()
        return self.get_status()

    def start(self, config_updates: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start (or restart) the active session with optional config updates."""
        if config_updates:
            self.update_settings(config_updates)

        # Always stop any existing session cleanly before starting a new one
        self.stop(render_idle=False)

        with self._lock:
            self._stop_event.clear()
            self._pending_reset = False
            self._pending_track_reload = False
            self._pending_theme_change = False
            self._pending_drive_mode_change = False
            self._pending_delay_change = False
            self._manual = ManualInputState()
            self._telemetry = TelemetrySnapshot()
            self._last_error = None
            self._active_recording_dir = None
            self._state = "running"

            worker = threading.Thread(target=self._run_worker, name="app-session-worker", daemon=True)
            self._worker = worker
            worker.start()

        return self.get_status()

    def stop(self, *, render_idle: bool = True) -> dict[str, Any]:
        """Stop the active session safely and guarantee actuator & recorder cleanup."""
        self._stop_event.set()
        with self._lock:
            worker = self._worker
            self._manual = ManualInputState()

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)

        with self._lock:
            self._worker = None
            if self._state == "running":
                self._state = "stopped"
            self._active_recording_dir = None
            self._telemetry.speed = 0.0
            self._telemetry.wheel = WHEEL_CENTER

        if render_idle:
            self._publish_jpeg(_render_idle_frame("STOPPED", "Select mode and press Start"))
        return self.get_status()

    def emergency_stop(self) -> dict[str, Any]:
        """Immediately command neutral stop to any connected actuator and halt the session."""
        with self._lock:
            actuator = self._active_actuator
            self._manual = ManualInputState()
            self._state = "estopped"
            self._last_error = None

        if actuator is not None:
            try:
                actuator.stop()
            except Exception:
                pass

        self.stop(render_idle=False)
        with self._lock:
            self._state = "estopped"
        self._publish_jpeg(_render_idle_frame("EMERGENCY STOP", "Motors stopped safely - press Start when ready"))
        return self.get_status()

    def shutdown(self) -> None:
        """Cleanly halt any running session on server shutdown."""
        self.stop(render_idle=False)

    # --- Internal Worker & Mode Loops ---

    def _read_manual_flags(self) -> tuple[bool, bool, bool, bool]:
        now = time.monotonic()
        with self._lock:
            m = self._manual
            if (now - m.updated_at) > self.manual_timeout_s:
                return False, False, False, False
            return m.forward, m.brake, m.left, m.right

    def _make_recording_dir(self, source_mode: str, custom_name: str) -> Path:
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in custom_name).strip("_")
        if not safe:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = f"gui_{source_mode}_{ts}"
        return self.project_root / "recordings" / safe

    def _sync_recorder(
        self,
        recorder: RaceRecorder | None,
        want_record: bool,
        fps: float,
        source_mode: str,
        custom_name: str,
    ) -> RaceRecorder | None:
        if want_record and recorder is None:
            out_dir = self._make_recording_dir(source_mode, custom_name)
            rec = RaceRecorder(out_dir, fps=fps)
            rec.open()
            with self._lock:
                self._active_recording_dir = self._to_rel_posix(out_dir)
            return rec
        if not want_record and recorder is not None:
            recorder.close()
            with self._lock:
                self._active_recording_dir = None
            return None
        return recorder

    @staticmethod
    def _scale_auto_command(cmd: ControlCommand, auto_speed_pct: float) -> ControlCommand:
        """Apply autonomous speed selector percentage (10..100%) while preserving full stops."""
        if cmd.speed <= 0.0:
            return cmd
        return ControlCommand(wheel=cmd.wheel, speed=cmd.speed * (auto_speed_pct / 100.0))

    def _run_worker(self) -> None:
        with self._lock:
            source_mode = self._config.source_mode
        try:
            if source_mode == "sim":
                self._loop_simulator()
            elif source_mode == "real":
                self._loop_real_car()
            elif source_mode == "recording":
                self._loop_recording()
            else:
                raise ValueError(f"Unknown source_mode: {source_mode}")
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                self._state = "error"
                self._active_recording_dir = None
            self._publish_jpeg(_render_idle_frame("SESSION ERROR", str(exc)[:70]))
        finally:
            with self._lock:
                self._active_actuator = None
                if self._state == "running":
                    self._state = "stopped"

    def _loop_simulator(self) -> None:
        perception = self._perception_factory()
        controller = self._controller_factory()
        overlay = OverlayRenderer()

        def _delay_steps(delay_ms: int, fps: float) -> int:
            return max(1, int(round((float(delay_ms) / 1000.0) * float(fps))))

        def _create_sim() -> FpvSimulator:
            with self._lock:
                tpath = self._resolve_path(self._config.track_path)
                theme = self._config.theme
                fps = self._config.sim_fps
                delay_ms = self._config.sim_delay_ms
            if not tpath.exists():
                raise FileNotFoundError(f"Track file not found: {tpath}")
            phys_cfg = CarPhysicsConfig(command_latency_steps=_delay_steps(delay_ms, fps))
            s = FpvSimulator.from_track_file(tpath, theme=theme, fps=fps, physics_config=phys_cfg)
            with self._lock:
                self._active_track_name = s.track.name
            return s

        sim = _create_sim()
        sim.open()
        controller.reset()

        manual_wheel = WHEEL_CENTER
        manual_speed = 0.0
        ema_fps = sim.fps
        recorder: RaceRecorder | None = None

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()

                # Apply any live settings changes atomically
                with self._lock:
                    drive_mode = self._config.drive_mode
                    overlay_on = self._config.overlay_enabled
                    want_record = self._config.record_enabled
                    rec_name = self._config.record_name
                    auto_speed_pct = self._config.auto_speed_pct
                    target_speed = self._config.manual_target_speed
                    do_reload = self._pending_track_reload
                    do_theme = self._pending_theme_change
                    do_reset = self._pending_reset
                    do_dmode = self._pending_drive_mode_change
                    do_delay = self._pending_delay_change
                    new_theme = self._config.theme
                    new_delay_ms = self._config.sim_delay_ms
                    self._pending_track_reload = False
                    self._pending_theme_change = False
                    self._pending_reset = False
                    self._pending_drive_mode_change = False
                    self._pending_delay_change = False

                if do_reload:
                    sim.close()
                    sim = _create_sim()
                    sim.open()
                    if hasattr(perception, "reset"):
                        perception.reset()
                    controller.reset()
                    manual_wheel = WHEEL_CENTER
                    manual_speed = 0.0
                elif do_theme:
                    sim.set_theme(new_theme)
                    if hasattr(perception, "reset"):
                        perception.reset()

                if do_delay:
                    sim.physics.set_command_latency_steps(_delay_steps(new_delay_ms, sim.fps))

                if do_reset:
                    sim.reset()
                    if hasattr(perception, "reset"):
                        perception.reset()
                    controller.reset()
                    manual_wheel = WHEEL_CENTER
                    manual_speed = 0.0
                elif do_dmode:
                    controller.reset()
                    manual_wheel = WHEEL_CENTER
                    manual_speed = 0.0

                recorder = self._sync_recorder(recorder, want_record, sim.fps, "sim", rec_name)

                frame = sim.read()
                assert frame is not None

                need_perception = (drive_mode == "autonomous") or overlay_on or (recorder is not None)
                state = perception.process(frame) if need_perception else LaneState(is_valid=True, confidence=1.0)

                if drive_mode == "autonomous":
                    cmd = self._scale_auto_command(controller.compute(state, sim.dt), auto_speed_pct)
                    if hasattr(controller, "notify_executed_command"):
                        controller.notify_executed_command(cmd)
                else:
                    fwd, brk, lft, rgt = self._read_manual_flags()
                    manual_wheel, manual_speed = update_manual_controls(
                        manual_wheel,
                        manual_speed,
                        forward=fwd,
                        brake=brk,
                        left=lft,
                        right=rgt,
                        dt=sim.dt,
                        target_speed=target_speed,
                    )
                    cmd = ControlCommand(wheel=manual_wheel, speed=manual_speed)

                _, gt = sim.step(cmd)

                proc_s = max(time.perf_counter() - t0, 1e-6)
                ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                mode_lbl = f"SIM:{drive_mode.upper()}:{sim.track.theme}"
                ovl_img: np.ndarray | None = None
                if overlay_on or recorder is not None:
                    ovl_img = overlay.render(
                        frame,
                        state,
                        cmd,
                        measured_fps=ema_fps,
                        mode=mode_lbl,
                        lap=gt.lap_count,
                        elapsed_time=gt.elapsed_time,
                    )

                if recorder is not None and ovl_img is not None:
                    recorder.record(frame, ovl_img, cmd)

                fpv_view = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                minimap = sim.render_top_down(size=self.sim_display_height)
                composed = _compose_sim_display(fpv_view, minimap, height=self.sim_display_height)
                self._publish_jpeg(_encode_jpeg(composed))

                self._update_telemetry(frame, state, cmd, ema_fps, gt=gt)

                elapsed = time.perf_counter() - t0
                sleep_s = (1.0 / sim.fps) - elapsed
                if sleep_s > 0.001:
                    self._stop_event.wait(timeout=sleep_s)
        finally:
            if recorder is not None:
                recorder.close()
            sim.close()

    def _loop_real_car(self) -> None:
        with self._lock:
            cal_path = self._config.car_config_path
            dry_run = self._config.car_dry_run
            self._active_track_name = "Physical Track"

        cal = self._load_calibration(cal_path)
        source = self._real_source_factory(cal)
        actuator = self._real_actuator_factory(cal, dry_run)
        perception = self._perception_factory()
        controller = self._controller_factory()
        overlay = OverlayRenderer()

        controller.reset()
        manual_wheel = WHEEL_CENTER
        manual_speed = 0.0
        recorder: RaceRecorder | None = None

        with self._lock:
            self._active_actuator = actuator
            self._active_calibration = cal
            init_drive_mode = self._config.drive_mode
            want_auto_delay = self._config.auto_delay_calibration

        consecutive_timeouts = 0
        reconnect_attempts = 0
        try:
            with source, actuator:
                dt = 1.0 / max(source.fps, 1.0)
                ema_fps = source.fps

                # Optional single-pulse end-to-end delay calibration at start of real autonomous run
                if init_drive_mode == "autonomous" and not dry_run and want_auto_delay and not self._stop_event.is_set():
                    def _show_delay_cal_frame(cal_frame: Frame, banner: str) -> None:
                        ovl = overlay.render(
                            cal_frame,
                            LaneState(is_valid=True, confidence=1.0),
                            ControlCommand.stop(),
                            measured_fps=source.fps,
                            mode=banner,
                            elapsed_time=cal_frame.timestamp,
                        )
                        self._publish_jpeg(_encode_jpeg(_resize_to_height(ovl, self.video_display_height)))

                    measured_s = measure_startup_delay_s(
                        source,
                        actuator,
                        pulse_speed=85.0,
                        stop_event=self._stop_event,
                        on_frame=_show_delay_cal_frame,
                    )
                    if measured_s is not None:
                        # Cold-start motor pulse includes ~80ms mechanical stiction above 350ms;
                        # cap at 0.48s so a sluggish battery never over-extends the Smith Predictor window.
                        eff_delay_s = min(0.48, measured_s - (0.08 if measured_s > 0.35 else 0.0))
                        if hasattr(controller, "set_delay_compensation"):
                            controller.set_delay_compensation(eff_delay_s)
                        delay_ms = round(measured_s * 1000.0, 1)
                        d_frames = max(1, int(round(eff_delay_s * source.fps)))
                        with self._lock:
                            self._telemetry.measured_delay_ms = delay_ms
                            self._telemetry.delay_frames = d_frames
                        print(
                            f"[AutoDelay] Measured E2E delay = {delay_ms:.0f} ms "
                            f"(using {eff_delay_s * 1000.0:.0f} ms / ~{d_frames} frames)"
                        )
                    else:
                        default_d = getattr(getattr(controller, "config", None), "delay_compensation_s", 0.40)
                        d_frames = max(1, int(round(float(default_d) * source.fps)))
                        with self._lock:
                            self._telemetry.measured_delay_ms = round(float(default_d) * 1000.0, 1)
                            self._telemetry.delay_frames = d_frames

                last_frame_t: float | None = None
                while not self._stop_event.is_set():
                    t0 = time.perf_counter()

                    with self._lock:
                        drive_mode = self._config.drive_mode
                        overlay_on = self._config.overlay_enabled
                        want_record = self._config.record_enabled
                        rec_name = self._config.record_name
                        auto_speed_pct = self._config.auto_speed_pct
                        target_speed = self._config.manual_target_speed
                        do_dmode = self._pending_drive_mode_change
                        self._pending_drive_mode_change = False

                    if do_dmode:
                        controller.reset()
                        manual_wheel = WHEEL_CENTER
                        manual_speed = 0.0
                        actuator.stop()

                    recorder = self._sync_recorder(recorder, want_record, source.fps, "real", rec_name)

                    frame = source.read()
                    if frame is None:
                        actuator.stop()
                        if self._stop_event.is_set():
                            break
                        if isinstance(source, RtspVideoSource):
                            if source.is_alive and consecutive_timeouts < 2:
                                consecutive_timeouts += 1
                                continue
                            if reconnect_attempts < 2:
                                reconnect_attempts += 1
                                consecutive_timeouts = 0
                                try:
                                    source.close()
                                    if reconnect_attempts == 2:
                                        source.backend = "opencv"
                                    source.open()
                                    continue
                                except Exception:
                                    pass
                        raise RuntimeError("RTSP video stream disconnected - fail-safe stop engaged.")

                    consecutive_timeouts = 0
                    now_t = time.perf_counter()
                    loop_dt = dt if last_frame_t is None else max(0.01, min(0.15, now_t - last_frame_t))
                    last_frame_t = now_t

                    need_perception = (drive_mode == "autonomous") or overlay_on or (recorder is not None)
                    state = perception.process(frame) if need_perception else LaneState(is_valid=True, confidence=1.0)

                    if drive_mode == "autonomous":
                        raw_cmd = self._scale_auto_command(controller.compute(state, loop_dt), auto_speed_pct)
                    else:
                        fwd, brk, lft, rgt = self._read_manual_flags()
                        raw_cmd = self._direct_real_manual_command(
                            forward=fwd,
                            brake=brk,
                            left=lft,
                            right=rgt,
                            target_speed=target_speed,
                        )
                        manual_wheel, manual_speed = raw_cmd.wheel, raw_cmd.speed

                    with self._lock:
                        active_cal = self._active_calibration or cal
                    cmd = active_cal.scale_command(raw_cmd)
                    if drive_mode == "autonomous" and hasattr(controller, "notify_executed_command"):
                        controller.notify_executed_command(cmd)
                    actuator.send(cmd)

                    proc_s = max(time.perf_counter() - t0, 1e-6)
                    ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                    suffix = ":DRY" if dry_run else ""
                    mode_lbl = f"REAL:{drive_mode.upper()}{suffix}"
                    ovl_img: np.ndarray | None = None
                    if overlay_on or recorder is not None:
                        ovl_img = overlay.render(
                            frame,
                            state,
                            cmd,
                            measured_fps=ema_fps,
                            mode=mode_lbl,
                            elapsed_time=frame.timestamp,
                        )

                    if recorder is not None and ovl_img is not None:
                        recorder.record(frame, ovl_img, cmd)

                    view_img = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                    disp = _resize_to_height(view_img, self.video_display_height)
                    self._publish_jpeg(_encode_jpeg(disp))

                    self._update_telemetry(frame, state, cmd, ema_fps)
        finally:
            with self._lock:
                self._active_actuator = None
                self._active_calibration = None
            if recorder is not None:
                recorder.close()
            try:
                actuator.stop()
            except Exception:
                pass

    def _loop_recording(self) -> None:
        with self._lock:
            vpath_str = self._config.video_path
        if not vpath_str:
            raise FileNotFoundError("No video file selected. Choose a recording before starting.")

        vpath = self._resolve_path(vpath_str)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        with self._lock:
            self._active_track_name = vpath.name

        perception = self._perception_factory()
        controller = self._controller_factory()
        overlay = OverlayRenderer()
        recorder: RaceRecorder | None = None

        try:
            while not self._stop_event.is_set():
                source = VideoFileSource(vpath)
                controller.reset()
                if hasattr(perception, "reset"):
                    perception.reset()

                with source:
                    dt = 1.0 / max(source.fps, 1.0)
                    ema_fps = source.fps
                    frame_period = 1.0 / max(source.fps, 1.0)

                    while not self._stop_event.is_set():
                        t0 = time.perf_counter()

                        with self._lock:
                            overlay_on = self._config.overlay_enabled
                            want_record = self._config.record_enabled
                            rec_name = self._config.record_name
                            auto_speed_pct = self._config.auto_speed_pct
                            do_reset = self._pending_reset
                            self._pending_reset = False

                        if do_reset:
                            break

                        recorder = self._sync_recorder(recorder, want_record, source.fps, "recording", rec_name)

                        frame = source.read()
                        if frame is None:
                            break

                        state = perception.process(frame)
                        cmd = self._scale_auto_command(controller.compute(state, dt), auto_speed_pct)

                        proc_s = max(time.perf_counter() - t0, 1e-6)
                        ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                        ovl_img: np.ndarray | None = None
                        if overlay_on or recorder is not None:
                            ovl_img = overlay.render(
                                frame,
                                state,
                                cmd,
                                measured_fps=ema_fps,
                                mode="RECORDING",
                                elapsed_time=frame.timestamp,
                            )

                        if recorder is not None and ovl_img is not None:
                            recorder.record(frame, ovl_img, cmd)

                        view_img = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                        disp = _resize_to_height(view_img, self.video_display_height)
                        self._publish_jpeg(_encode_jpeg(disp))

                        self._update_telemetry(frame, state, cmd, ema_fps)

                        elapsed = time.perf_counter() - t0
                        sleep_s = frame_period - elapsed
                        if sleep_s > 0.001:
                            self._stop_event.wait(timeout=sleep_s)

                with self._lock:
                    should_loop = self._config.loop_video
                if not should_loop:
                    break
        finally:
            if recorder is not None:
                recorder.close()

    def _update_telemetry(
        self,
        frame: Frame,
        state: LaneState,
        cmd: ControlCommand,
        fps: float,
        gt: GroundTruth | None = None,
    ) -> None:
        with self._lock:
            prev_delay_ms = self._telemetry.measured_delay_ms
            prev_delay_frames = self._telemetry.delay_frames
            self._telemetry = TelemetrySnapshot(
                fps=round(fps, 1),
                frame_id=frame.frame_id,
                wheel=round(cmd.wheel, 1),
                speed=round(cmd.speed, 1),
                frame_valid=state.is_valid,
                rejection_reason=state.rejection_reason,
                confidence=round(state.confidence, 2),
                lap=gt.lap_count if gt is not None else None,
                elapsed_time=round(gt.elapsed_time if gt is not None else frame.timestamp, 2),
                lateral_offset=round(gt.lateral_offset, 3) if gt is not None else round(state.lateral_offset, 3),
                speed_mps=round(gt.speed, 2) if gt is not None else None,
                is_off_track=bool(gt.is_off_track) if gt is not None else False,
                measured_delay_ms=prev_delay_ms,
                delay_frames=prev_delay_frames,
            )

