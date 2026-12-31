"""Thread-safe session orchestrator for the Unified Web Control Center (Task 4.5).

Unifies Simulator, Real Car, and Recording (Passive) modes behind one engine with:
- Live Autonomous / Manual driving switch (Simulator & Real Car)
- Live Overlay ON/OFF toggle (without restarting the active run)
- Live Simulator track & surface theme switching
- Synchronized race recording (original.mp4, overlay.mp4, commands.csv)
- Safe dead-man manual timeout and instant Emergency Stop fail-safe
"""

from __future__ import annotations

import queue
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

from src.autonomy import (
    ContrastLanePerception,
    GateArenaMapper,
    GateControllerConfig,
    GateNavigationController,
    GatePerception,
    PurePursuitController,
)
from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration, save_car_calibration
from src.car.measure_delay import measure_startup_delay_s
from src.car.protocol import CarProtocolConfig, build_udp_packet
from src.car.video_source import RtspVideoSource
from src.car.wifi import (
    car_preset_display_name,
    extract_wifi_last4,
    get_connected_wifi_ssid,
    match_car_config_by_wifi,
)
from src.core.interfaces import CarActuator, Controller, Perception, VideoSource
from src.core.models import WHEEL_CENTER, ControlCommand, Frame, GroundTruth, LaneState
from src.simulator import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_THEMES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
    ArenaFloorTheme,
    CarPhysicsConfig,
    FpvSimulator,
    GateArenaSimulator,
    GateLayoutDifficulty,
    RealismProfile,
    TrackTheme,
    TrafficLightMode,
)
from src.simulator.manual import update_manual_controls
from src.telemetry import (
    GateOverlayRenderer,
    OverlayRenderer,
    RaceRecorder,
    VideoFileSource,
    WebcamDeviceInfo,
    WebcamVideoSource,
    list_available_webcams,
)

SourceMode = Literal["sim", "real", "recording"]
DriveMode = Literal["autonomous", "manual"]
ArenaMode = Literal["track", "gates"]
CarTransport = Literal["wifi", "usb_relay"]

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov"}
VALID_SOURCE_MODES: tuple[SourceMode, ...] = ("sim", "real", "recording")
VALID_DRIVE_MODES: tuple[DriveMode, ...] = ("autonomous", "manual")
VALID_ARENA_MODES: tuple[ArenaMode, ...] = ("track", "gates")
VALID_CAR_TRANSPORTS: tuple[CarTransport, ...] = ("wifi", "usb_relay")


@dataclass
class SessionConfig:
    """Mutable configuration controlled by the Web GUI."""

    arena_mode: ArenaMode = "track"
    source_mode: SourceMode = "sim"
    drive_mode: DriveMode = "autonomous"
    overlay_enabled: bool = True
    track_path: str = "configs/tracks/c_circuit.yaml"
    theme: TrackTheme = "dark_mat"
    gate_floor_theme: ArenaFloorTheme = "lab_tiles"
    gate_difficulty: GateLayoutDifficulty = "standard"
    gate_realism_profile: RealismProfile = "realistic"
    gate_traffic_light_mode: TrafficLightMode = "auto"
    gate_seed: int = 42
    gate_race_mode: bool = False
    gate_car_id: int = 1
    gate_wait_for_traffic_light: bool = True
    video_path: str = ""
    loop_video: bool = True
    record_enabled: bool = False
    record_name: str = ""
    auto_speed_pct: float = 100.0
    manual_target_speed: float = 60.0
    car_transport: CarTransport = "wifi"
    car_config_path: str = "configs/car_calibration.yaml"
    car_dry_run: bool = False
    auto_delay_calibration: bool = True
    sim_fps: float = 25.0
    sim_delay_ms: int = 240
    overhead_enabled: bool = False
    overhead_camera_index: int = 0
    overhead_width: int = 640
    overhead_height: int = 480


@dataclass
class ManualInputState:
    """Latest keyboard/touch control state with timestamp for dead-man timeout."""

    forward: bool = False
    reverse: bool = False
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
    # Phase 2 Gate Arena telemetry (None / default in Track mode)
    target_gate: int | None = None
    gates_passed: int | None = None
    gate_count: int | None = None
    traffic_light_state: str | None = None
    false_start: bool = False
    gate_collision: bool = False
    gate_collision_count: int = 0
    wall_collision: bool = False
    race_finished: bool = False
    ctrl_mode: str | None = None
    mapped_gates_count: int = 0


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
        overhead_source_factory: Callable[[int, int, int], VideoSource] | None = None,
        overhead_scanner: Callable[[WebcamDeviceInfo | None], list[WebcamDeviceInfo]] | None = None,
        wifi_ssid_provider: Callable[[], str | None] | None = None,
        manual_timeout_s: float = 0.6,
        sim_display_height: int = 360,
        video_display_height: int = 450,
        overhead_display_height: int = 320,
        auto_stop_on_gate_finish: bool = True,
        gate_finish_hold_s: float = 1.5,
        on_gate_race_finished: Callable[[], None] | None = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
        self._perception_factory = perception_factory
        self._controller_factory = controller_factory
        self._real_source_factory = real_source_factory or (
            lambda cal: RtspVideoSource(
                rtsp_url=cal.protocol.rtsp_url,
                rtsp_transport="tcp" if cal.protocol.car_ip in ("127.0.0.1", "localhost") else "udp",
            )
        )
        self._real_actuator_factory = real_actuator_factory or (
            lambda cal, dry_run: WifiCarActuator(cal.protocol, dry_run=dry_run)
        )
        self._overhead_source_factory = overhead_source_factory or (
            lambda idx, w, h: WebcamVideoSource(device_index=idx, width=w, height=h)
        )
        self._overhead_scanner = overhead_scanner or (
            lambda active: list_available_webcams(max_index=5, active_device=active)
        )
        self._wifi_ssid_provider = wifi_ssid_provider or get_connected_wifi_ssid
        self.manual_timeout_s = max(0.1, float(manual_timeout_s))
        self.sim_display_height = int(sim_display_height)
        self.video_display_height = int(video_display_height)
        self.overhead_display_height = int(overhead_display_height)
        self.auto_stop_on_gate_finish = bool(auto_stop_on_gate_finish)
        self.gate_finish_hold_s = max(0.0, float(gate_finish_hold_s))
        self._on_gate_race_finished = on_gate_race_finished

        self._lock = threading.Lock()
        self._overhead_op_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._overhead_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._overhead_stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._overhead_worker: threading.Thread | None = None

        self._config = SessionConfig()
        self._manual = ManualInputState()
        self._telemetry = TelemetrySnapshot()

        self._state: str = "idle"  # idle | running | stopped | estopped | error
        self._last_error: str | None = None
        self._active_track_name: str = ""
        self._active_recording_dir: str | None = None
        self._active_actuator: CarActuator | None = None
        self._active_calibration: CarCalibration | None = None
        self._connected_wifi_ssid: str | None = None
        self._car_auto_matched: bool = False
        self._manual_preset_override_ssid: str | None = None
        self._manual_preset_locked: bool = False

        # Overhead camera state (independent of main car loop for safety & pre-start preview)
        self._overhead_source: VideoSource | None = None
        self._overhead_latest_frame: Frame | None = None
        self._overhead_mode: str = "off"  # off | webcam | replay | error
        self._overhead_active: bool = False
        self._overhead_error: str | None = None
        self._overhead_resolution: str | None = None
        self._overhead_fps: float = 0.0
        self._overhead_replay_active: bool = False

        # Pending live commands applied safely inside the worker loop
        self._pending_reset: bool = False
        self._pending_track_reload: bool = False
        self._pending_theme_change: bool = False
        self._pending_drive_mode_change: bool = False
        self._pending_delay_change: bool = False
        self._pending_gate_reload: bool = False
        self._pending_gate_floor_change: bool = False
        self._pending_gate_realism_change: bool = False
        self._pending_gate_light_change: bool = False

        # Frame broadcast buffers
        self._latest_jpeg: bytes = _render_idle_frame()
        self._frame_seq: int = 1
        self._overhead_jpeg: bytes = _render_idle_frame("OVERHEAD OFF", "Enable Overhead Webcam to preview")
        self._overhead_seq: int = 1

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
        """Discover default car calibration, optional USB relay preset, plus named presets in configs/cars/*.yaml."""
        presets: list[dict[str, str]] = [
            {
                "id": "default",
                "name": "Default (car_calibration)",
                "path": "configs/car_calibration.yaml",
            }
        ]
        usb_relay_cfg = self.project_root / "configs" / "car2_usb_relay.yaml"
        if usb_relay_cfg.exists():
            presets.append(
                {
                    "id": "car2_usb_relay",
                    "name": "Car 2 (Android USB Relay — 127.0.0.1)",
                    "path": "configs/car2_usb_relay.yaml",
                }
            )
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
    def _is_localhost_ip(car_ip: str | None) -> bool:
        return (car_ip or "").strip().lower() in ("127.0.0.1", "localhost")

    def _get_usb_relay_endpoint(self) -> tuple[str, int, str]:
        """Read Android USB relay network endpoint from configs/car2_usb_relay.yaml (or safe localhost defaults)."""
        relay_path = self.project_root / "configs" / "car2_usb_relay.yaml"
        if relay_path.exists():
            try:
                rcal = load_car_calibration(relay_path)
                p = rcal.protocol
                if self._is_localhost_ip(p.car_ip):
                    return p.car_ip, int(p.control_port), str(p.rtsp_url)
            except Exception:
                pass
        return "127.0.0.1", 23459, "rtsp://127.0.0.1:8554/live/ch00_1"

    def _apply_transport_to_calibration(self, cal: CarCalibration, transport: CarTransport) -> CarCalibration:
        """Override only network IP/ports when USB Relay transport is active, keeping per-car calibration intact."""
        if transport == "usb_relay":
            if self._is_localhost_ip(cal.protocol.car_ip):
                return cal
            ip, port, rtsp = self._get_usb_relay_endpoint()
            return replace(cal, protocol=replace(cal.protocol, car_ip=ip, control_port=port, rtsp_url=rtsp))
        return cal

    def _load_effective_calibration(self, path_str: str, transport: CarTransport | None = None) -> CarCalibration:
        base_cal = self._load_calibration(path_str)
        if transport is None:
            with self._lock:
                transport = self._config.car_transport
        return self._apply_transport_to_calibration(base_cal, transport)

    def _is_usb_relay_config(self, path_str: str, transport: CarTransport) -> bool:
        if transport == "usb_relay":
            return True
        return self._is_localhost_ip(self._load_calibration(path_str).protocol.car_ip)

    @staticmethod
    def _serialize_calibration(
        cal: CarCalibration,
        path_str: str,
        *,
        transport: CarTransport = "wifi",
    ) -> dict[str, Any]:
        p = cal.protocol
        return {
            "path": path_str,
            "transport": transport,
            "car_ip": p.car_ip,
            "control_port": p.control_port,
            "rtsp_url": p.rtsp_url,
            "wifi_ssid": cal.wifi_ssid,
            "speed_scale": cal.speed_scale,
            "weak_in_turns": cal.weak_in_turns,
            "steering_center": p.steering_center,
            "steering_min": p.steering_min,
            "steering_max": p.steering_max,
            "invert_steering": p.invert_steering,
            "throttle_stop": p.throttle_stop,
            "throttle_min_forward": p.throttle_min_forward,
            "throttle_max_forward": p.throttle_max_forward,
            "throttle_min_reverse": p.throttle_min_reverse,
            "throttle_max_reverse": p.throttle_max_reverse,
            "invert_throttle": p.invert_throttle,
        }

    def _apply_wifi_auto_detect(self, *, force: bool = False) -> tuple[str | None, bool, str]:
        """Detect connected WiFi SSID and auto-select matching car preset (never overrides USB relay or manual lock)."""
        with self._lock:
            curr_path = self._config.car_config_path
            curr_transport = self._config.car_transport
            manual_locked = self._manual_preset_locked

        if self._is_usb_relay_config(curr_path, curr_transport):
            with self._lock:
                self._connected_wifi_ssid = None
                self._car_auto_matched = False
            return None, False, curr_path

        ssid = self._wifi_ssid_provider()
        ssid_key = (ssid or "").strip()
        cars_dir = self.project_root / "configs" / "cars"
        default_path = self.project_root / "configs" / "car_calibration.yaml"
        matched_path, matched = match_car_config_by_wifi(ssid, cars_dir=cars_dir, default_config_path=default_path)
        matched_rel = self._to_rel_posix(matched_path)

        with self._lock:
            # Re-check transport under lock in case user switched to USB relay concurrently
            if self._config.car_transport == "usb_relay":
                self._connected_wifi_ssid = None
                self._car_auto_matched = False
                return None, False, self._config.car_config_path

            self._connected_wifi_ssid = ssid
            self._car_auto_matched = matched
            if force:
                self._manual_preset_locked = False
                self._manual_preset_override_ssid = None
                should_apply = True
            else:
                should_apply = (not self._manual_preset_locked) and (
                    (self._manual_preset_override_ssid is None) or (self._manual_preset_override_ssid != ssid_key)
                )
            if should_apply:
                self._config.car_config_path = matched_rel
                if self._worker is not None and self._worker.is_alive() and self._config.source_mode == "real":
                    new_cal = self._apply_transport_to_calibration(
                        self._load_calibration(matched_rel), self._config.car_transport
                    )
                    self._active_calibration = new_cal
                    if isinstance(self._active_actuator, WifiCarActuator):
                        self._active_actuator.config = new_cal.protocol
            elif manual_locked:
                self._car_auto_matched = False
            active_path = self._config.car_config_path
        return ssid, matched, active_path

    def detect_car_by_wifi(self) -> dict[str, Any]:
        """Force re-scan of host WiFi SSID and auto-select the matching car preset (skipped in USB Relay mode)."""
        with self._lock:
            curr_path = self._config.car_config_path
            curr_transport = self._config.car_transport
        if self._is_usb_relay_config(curr_path, curr_transport):
            return {
                "ok": True,
                "skipped": True,
                "reason": "USB Relay transport active — PC WiFi auto-detect is disabled.",
                "car_transport": "usb_relay",
                "wifi_ssid": None,
                "wifi_last4": None,
                "matched": False,
                "car_name": car_preset_display_name(curr_path),
                "car_config_path": curr_path,
                "options": self.get_options(),
                "status": self.get_status(),
            }

        ssid, matched, active_path = self._apply_wifi_auto_detect(force=True)
        return {
            "ok": True,
            "skipped": False,
            "car_transport": "wifi",
            "wifi_ssid": ssid,
            "wifi_last4": extract_wifi_last4(ssid),
            "matched": matched,
            "car_name": car_preset_display_name(active_path),
            "car_config_path": active_path,
            "options": self.get_options(),
            "status": self.get_status(),
        }

    def get_car_calibration(self) -> dict[str, Any]:
        """Return active physical car calibration fields and available presets."""
        with self._lock:
            cal_path = self._config.car_config_path
            transport = self._config.car_transport
        cal = self._load_effective_calibration(cal_path, transport)
        return {
            "calibration": self._serialize_calibration(cal, cal_path, transport=transport),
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
            transport = self._config.car_transport
            dry_run = self._config.car_dry_run
            active_actuator = self._active_actuator

        cal = self._load_effective_calibration(cal_path, transport)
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
            transport = self._config.car_transport
            dry_run = self._config.car_dry_run
            active_actuator = self._active_actuator

        cal = self._load_effective_calibration(cal_path, transport)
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
        throttle_min_reverse: int | None = None,
        throttle_max_reverse: int | None = None,
        invert_throttle: bool | None = None,
        speed_scale: float | None = None,
        weak_in_turns: bool | None = None,
        wifi_ssid: str | None = None,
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
        t_min_rev = (
            max(0, min(255, int(throttle_min_reverse)))
            if throttle_min_reverse is not None
            else base_cal.protocol.throttle_min_reverse
        )
        t_max_rev = (
            max(0, min(255, int(throttle_max_reverse)))
            if throttle_max_reverse is not None
            else base_cal.protocol.throttle_max_reverse
        )
        if t_max_rev >= t_min_rev:
            raise ValueError(
                f"throttle_max_reverse ({t_max_rev}) must be less than throttle_min_reverse ({t_min_rev})."
            )
        t_inv = bool(invert_throttle) if invert_throttle is not None else base_cal.protocol.invert_throttle
        new_scale = max(0.1, min(1.5, float(speed_scale))) if speed_scale is not None else base_cal.speed_scale
        new_weak_turns = bool(weak_in_turns) if weak_in_turns is not None else base_cal.weak_in_turns
        new_wifi_ssid = str(wifi_ssid).strip() if wifi_ssid is not None else base_cal.wifi_ssid

        updated_proto = replace(
            base_cal.protocol,
            steering_center=s_center,
            steering_min=s_min,
            steering_max=s_max,
            invert_steering=bool(invert_steering),
            throttle_min_forward=t_min,
            throttle_max_forward=t_max,
            throttle_min_reverse=t_min_rev,
            throttle_max_reverse=t_max_rev,
            invert_throttle=t_inv,
        )
        updated_cal = CarCalibration(
            protocol=updated_proto,
            speed_scale=new_scale,
            weak_in_turns=new_weak_turns,
            wifi_ssid=new_wifi_ssid,
        )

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
            transport = self._config.car_transport
            self._manual_preset_locked = True
            if self._connected_wifi_ssid is not None:
                self._manual_preset_override_ssid = (self._connected_wifi_ssid or "").strip()
            eff_cal = self._apply_transport_to_calibration(updated_cal, transport)
            if self._active_calibration is not None:
                self._active_calibration = eff_cal
            if isinstance(self._active_actuator, WifiCarActuator):
                self._active_actuator.config = eff_cal.protocol

        return {
            "ok": True,
            "path": rel_path,
            "calibration": self._serialize_calibration(eff_cal, rel_path, transport=transport),
            "options": self.get_options(),
            "status": self.get_status(),
        }

    def get_options(self) -> dict[str, Any]:
        """Return selectable tracks, themes, recorded videos, and car calibration presets."""
        with self._lock:
            cal_path = self._config.car_config_path
            transport = self._config.car_transport
        cal = self._load_effective_calibration(cal_path, transport)
        return {
            "arena_modes": list(VALID_ARENA_MODES),
            "source_modes": list(VALID_SOURCE_MODES),
            "drive_modes": list(VALID_DRIVE_MODES),
            "car_transports": list(VALID_CAR_TRANSPORTS),
            "tracks": self._discover_tracks(),
            "themes": list(SUPPORTED_THEMES),
            "gate_floor_themes": list(SUPPORTED_FLOOR_THEMES),
            "gate_difficulties": list(SUPPORTED_DIFFICULTIES),
            "gate_realism_profiles": list(SUPPORTED_REALISM_PROFILES),
            "gate_traffic_light_modes": list(SUPPORTED_TRAFFIC_LIGHT_MODES),
            "videos": self._discover_videos(),
            "car_presets": self._discover_car_presets(),
            "calibration": self._serialize_calibration(cal, cal_path, transport=transport),
        }

    def get_status(self) -> dict[str, Any]:
        """Return full current status, active configuration, telemetry snapshot, and overhead camera status."""
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            cfg = asdict(self._config)
            tel = asdict(self._telemetry)
            overhead_status = {
                "enabled": bool(cfg["overhead_enabled"]),
                "active": bool(self._overhead_active),
                "mode": self._overhead_mode,
                "camera_index": int(cfg["overhead_camera_index"]),
                "width": int(cfg["overhead_width"]),
                "height": int(cfg["overhead_height"]),
                "resolution": self._overhead_resolution,
                "fps": round(float(self._overhead_fps), 1),
                "error": self._overhead_error,
                "recording": bool(self._active_recording_dir and self._overhead_mode == "webcam" and self._overhead_active),
            }
            is_real = cfg["source_mode"] == "real"
            is_usb = cfg["car_transport"] == "usb_relay"
            return {
                "running": running,
                "state": self._state,
                "config": cfg,
                "track_name": self._active_track_name,
                "car_name": car_preset_display_name(cfg["car_config_path"]) if is_real else None,
                "car_transport": cfg["car_transport"] if is_real else None,
                "wifi_ssid": (self._connected_wifi_ssid if (is_real and not is_usb) else None),
                "wifi_last4": (extract_wifi_last4(self._connected_wifi_ssid) if (is_real and not is_usb) else None),
                "car_auto_matched": bool(self._car_auto_matched) if (is_real and not is_usb) else False,
                "recording_dir": self._active_recording_dir,
                "last_error": self._last_error,
                "telemetry": tel,
                "overhead": overhead_status,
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

    def _publish_overhead_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._overhead_cond:
            self._overhead_jpeg = jpeg_bytes
            self._overhead_seq += 1
            self._overhead_cond.notify_all()

    def get_latest_overhead_jpeg(self) -> bytes:
        with self._overhead_cond:
            return self._overhead_jpeg

    def wait_for_next_overhead_jpeg(self, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes]:
        with self._overhead_cond:
            if self._overhead_seq == last_seq:
                self._overhead_cond.wait(timeout=timeout)
            return self._overhead_seq, self._overhead_jpeg

    # --- Overhead Webcam Lifecycle ---

    def scan_overhead_cameras(self) -> list[dict[str, Any]]:
        """Probe available local webcams without interrupting an already-open overhead camera."""
        active_info: WebcamDeviceInfo | None = None
        with self._lock:
            src = self._overhead_source
            idx = self._config.overhead_camera_index
            res = self._overhead_resolution
            fps = self._overhead_fps
        if src is not None:
            if isinstance(src, WebcamVideoSource):
                active_info = src.device_info()
            else:
                w, h = 0, 0
                if res and "x" in res:
                    try:
                        w_s, h_s = res.split("x", 1)
                        w, h = int(w_s), int(h_s)
                    except ValueError:
                        pass
                res_str = f" ({w}x{h})" if (w > 0 and h > 0) else ""
                active_info = WebcamDeviceInfo(index=idx, label=f"Camera {idx}{res_str}", width=w, height=h, fps=fps)

        devices = self._overhead_scanner(active_info)
        return [d.to_dict() for d in devices]

    def _get_current_overhead_frame(self) -> Frame | None:
        """Non-blocking fetch of the latest overhead webcam Frame for synchronized RaceRecorder."""
        with self._lock:
            if not self._config.overhead_enabled or self._overhead_mode != "webcam":
                return None
            src = self._overhead_source
            cached = self._overhead_latest_frame
        if src is not None and hasattr(src, "read_latest"):
            latest = src.read_latest()  # type: ignore[attr-defined]
            if latest is not None:
                return latest
        return cached

    def _overhead_preview_loop(self, source: VideoSource) -> None:
        last_seq = 0
        last_pub_t = 0.0
        ema_fps = source.fps if source.fps > 0 else 25.0
        last_frame_t: float | None = None

        while not self._overhead_stop_event.is_set():
            frame: Frame | None = None
            if hasattr(source, "wait_for_latest"):
                last_seq, frame = source.wait_for_latest(last_seq, timeout=0.25)  # type: ignore[attr-defined]
            else:
                frame = source.read()

            if self._overhead_stop_event.is_set():
                break

            if frame is None:
                if hasattr(source, "is_alive") and not source.is_alive:  # type: ignore[attr-defined]
                    err = getattr(source, "last_error", "") or "Overhead webcam disconnected."
                    with self._lock:
                        self._overhead_active = False
                        self._overhead_latest_frame = None
                        if not self._overhead_replay_active:
                            self._overhead_mode = "error"
                            self._overhead_error = err
                    self._publish_overhead_jpeg(_render_idle_frame("OVERHEAD DISCONNECTED", err[:70]))
                    break
                if not hasattr(source, "wait_for_latest"):
                    # Generic finite VideoSource ended
                    with self._lock:
                        self._overhead_active = False
                        if not self._overhead_replay_active:
                            self._overhead_mode = "error"
                            self._overhead_error = "Overhead webcam stream ended."
                    self._publish_overhead_jpeg(_render_idle_frame("OVERHEAD ENDED", "Camera stream stopped"))
                    break
                continue

            now = time.perf_counter()
            if last_frame_t is not None:
                dt = max(now - last_frame_t, 1e-6)
                inst_fps = min(120.0, 1.0 / dt)
                ema_fps = 0.85 * ema_fps + 0.15 * inst_fps
            last_frame_t = now
            measured_fps = getattr(source, "measured_fps", ema_fps)
            res_str = f"{frame.width}x{frame.height}"

            with self._lock:
                self._overhead_latest_frame = frame
                if not self._overhead_replay_active:
                    self._overhead_mode = "webcam"
                    self._overhead_active = True
                    self._overhead_error = None
                    self._overhead_resolution = res_str
                    self._overhead_fps = float(measured_fps)
                should_publish = not self._overhead_replay_active

            if should_publish and (now - last_pub_t) >= 0.035:
                last_pub_t = now
                disp = _resize_to_height(frame.image, self.overhead_display_height)
                self._publish_overhead_jpeg(_encode_jpeg(disp, quality=80))

    def _stop_overhead_webcam(self, *, clear_status: bool = True) -> None:
        with self._overhead_op_lock:
            self._overhead_stop_event.set()
            worker = self._overhead_worker
            src = self._overhead_source
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                worker.join(timeout=1.5)
            self._overhead_worker = None
            if src is not None:
                try:
                    src.close()
                except Exception:
                    pass
            with self._lock:
                self._overhead_source = None
                self._overhead_latest_frame = None
                if clear_status and not self._overhead_replay_active:
                    self._overhead_mode = "off"
                    self._overhead_active = False
                    self._overhead_error = None
                    self._overhead_resolution = None
                    self._overhead_fps = 0.0
            if clear_status:
                with self._lock:
                    in_replay = self._overhead_replay_active
                if not in_replay:
                    self._publish_overhead_jpeg(_render_idle_frame("OVERHEAD OFF", "Enable Overhead Webcam to preview"))

    def _start_overhead_webcam(self, index: int, width: int, height: int) -> None:
        self._stop_overhead_webcam(clear_status=False)
        with self._overhead_op_lock:
            try:
                source = self._overhead_source_factory(index, width, height)
                source.open()
            except Exception as exc:
                err_msg = str(exc)
                with self._lock:
                    self._overhead_source = None
                    self._overhead_latest_frame = None
                    if not self._overhead_replay_active:
                        self._overhead_mode = "error"
                        self._overhead_active = False
                        self._overhead_error = err_msg
                        self._overhead_resolution = None
                        self._overhead_fps = 0.0
                self._publish_overhead_jpeg(_render_idle_frame("OVERHEAD ERROR", err_msg[:70]))
                return

            first_frame: Frame | None = None
            if hasattr(source, "read_latest"):
                first_frame = source.read_latest()  # type: ignore[attr-defined]
            if first_frame is None:
                try:
                    first_frame = source.read()
                except Exception:
                    first_frame = None

            res_str = f"{first_frame.width}x{first_frame.height}" if first_frame is not None else f"{width}x{height}"
            self._overhead_stop_event.clear()
            with self._lock:
                self._overhead_source = source
                self._overhead_latest_frame = first_frame
                if not self._overhead_replay_active:
                    self._overhead_mode = "webcam"
                    self._overhead_active = True
                    self._overhead_error = None
                    self._overhead_resolution = res_str
                    self._overhead_fps = float(source.fps)

            if first_frame is not None:
                with self._lock:
                    in_replay = self._overhead_replay_active
                if not in_replay:
                    disp = _resize_to_height(first_frame.image, self.overhead_display_height)
                    self._publish_overhead_jpeg(_encode_jpeg(disp, quality=80))

            worker = threading.Thread(
                target=self._overhead_preview_loop,
                args=(source,),
                name="overhead-preview-worker",
                daemon=True,
            )
            self._overhead_worker = worker
            worker.start()

    def _sync_overhead_webcam(self) -> None:
        with self._lock:
            enabled = self._config.overhead_enabled
            idx = self._config.overhead_camera_index
            w = self._config.overhead_width
            h = self._config.overhead_height
        if enabled:
            self._start_overhead_webcam(idx, w, h)
        else:
            self._stop_overhead_webcam(clear_status=True)

    # --- Settings & Controls API ---

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply settings; hot-applies overlay, drive mode, track, theme, recording, and overhead webcam."""
        must_stop_running = False
        overhead_changed = False
        entered_real_mode = False
        switched_to_wifi_transport = False
        explicit_car_config = "car_config_path" in updates and updates["car_config_path"] is not None
        explicit_transport = "car_transport" in updates and updates["car_transport"] is not None
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            cfg = self._config

            if "arena_mode" in updates and updates["arena_mode"] is not None:
                amode = str(updates["arena_mode"])
                if amode not in VALID_ARENA_MODES:
                    raise ValueError(f"Unsupported arena_mode: {amode!r}. Expected one of {VALID_ARENA_MODES}")
                if amode != cfg.arena_mode:
                    cfg.arena_mode = amode  # type: ignore[assignment]
                    if running:
                        must_stop_running = True

            if "source_mode" in updates and updates["source_mode"] is not None:
                mode = str(updates["source_mode"])
                if mode not in VALID_SOURCE_MODES:
                    raise ValueError(f"Unsupported source_mode: {mode!r}")
                if mode != cfg.source_mode:
                    cfg.source_mode = mode  # type: ignore[assignment]
                    if mode == "real":
                        entered_real_mode = True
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

            if "gate_floor_theme" in updates and updates["gate_floor_theme"] is not None:
                gfloor = str(updates["gate_floor_theme"])
                if gfloor not in SUPPORTED_FLOOR_THEMES:
                    raise ValueError(f"Unsupported gate_floor_theme: {gfloor!r}")
                if gfloor != cfg.gate_floor_theme:
                    cfg.gate_floor_theme = gfloor  # type: ignore[assignment]
                    if running and cfg.source_mode == "sim" and cfg.arena_mode == "gates":
                        self._pending_gate_floor_change = True

            if "gate_difficulty" in updates and updates["gate_difficulty"] is not None:
                gdiff = str(updates["gate_difficulty"])
                if gdiff not in SUPPORTED_DIFFICULTIES:
                    raise ValueError(f"Unsupported gate_difficulty: {gdiff!r}")
                if gdiff != cfg.gate_difficulty:
                    cfg.gate_difficulty = gdiff  # type: ignore[assignment]
                    if running and cfg.source_mode == "sim" and cfg.arena_mode == "gates":
                        self._pending_gate_reload = True

            if "gate_realism_profile" in updates and updates["gate_realism_profile"] is not None:
                greal = str(updates["gate_realism_profile"])
                if greal not in SUPPORTED_REALISM_PROFILES:
                    raise ValueError(f"Unsupported gate_realism_profile: {greal!r}")
                if greal != cfg.gate_realism_profile:
                    cfg.gate_realism_profile = greal  # type: ignore[assignment]
                    if running and cfg.source_mode == "sim" and cfg.arena_mode == "gates":
                        self._pending_gate_realism_change = True

            if "gate_traffic_light_mode" in updates and updates["gate_traffic_light_mode"] is not None:
                glight = str(updates["gate_traffic_light_mode"])
                if glight not in SUPPORTED_TRAFFIC_LIGHT_MODES:
                    raise ValueError(f"Unsupported gate_traffic_light_mode: {glight!r}")
                if glight != cfg.gate_traffic_light_mode:
                    cfg.gate_traffic_light_mode = glight  # type: ignore[assignment]
                    if running and cfg.source_mode == "sim" and cfg.arena_mode == "gates":
                        self._pending_gate_light_change = True

            if "gate_seed" in updates and updates["gate_seed"] is not None:
                gseed = max(0, min(999999, int(updates["gate_seed"])))
                if gseed != cfg.gate_seed:
                    cfg.gate_seed = gseed
                    if running and cfg.source_mode == "sim" and cfg.arena_mode == "gates":
                        self._pending_gate_reload = True

            if "gate_race_mode" in updates and updates["gate_race_mode"] is not None:
                cfg.gate_race_mode = bool(updates["gate_race_mode"])

            if "gate_car_id" in updates and updates["gate_car_id"] is not None:
                cid = int(updates["gate_car_id"])
                if cid not in (1, 2):
                    raise ValueError(f"Unsupported gate_car_id: {cid!r} (expected 1 or 2)")
                cfg.gate_car_id = cid

            if "gate_wait_for_traffic_light" in updates and updates["gate_wait_for_traffic_light"] is not None:
                cfg.gate_wait_for_traffic_light = bool(updates["gate_wait_for_traffic_light"])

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

            if "car_transport" in updates and updates["car_transport"] is not None:
                new_transport = str(updates["car_transport"]).strip().lower()
                if new_transport not in VALID_CAR_TRANSPORTS:
                    raise ValueError(
                        f"Unsupported car_transport: {new_transport!r}. Expected one of {VALID_CAR_TRANSPORTS}"
                    )
                if new_transport != cfg.car_transport:
                    cfg.car_transport = new_transport  # type: ignore[assignment]
                    if new_transport == "usb_relay":
                        self._connected_wifi_ssid = None
                        self._car_auto_matched = False
                    else:
                        switched_to_wifi_transport = True
                    if running and cfg.source_mode == "real":
                        must_stop_running = True

            if "car_config_path" in updates and updates["car_config_path"] is not None:
                new_cal_path = str(updates["car_config_path"]).strip() or "configs/car_calibration.yaml"
                if new_cal_path != cfg.car_config_path:
                    cfg.car_config_path = new_cal_path
                    base_cal = self._load_calibration(new_cal_path)
                    if not explicit_transport and self._is_localhost_ip(base_cal.protocol.car_ip):
                        cfg.car_transport = "usb_relay"
                        self._connected_wifi_ssid = None
                        self._car_auto_matched = False
                    if running and cfg.source_mode == "real":
                        new_cal = self._apply_transport_to_calibration(base_cal, cfg.car_transport)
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

            if "overhead_enabled" in updates and updates["overhead_enabled"] is not None:
                new_oh_en = bool(updates["overhead_enabled"])
                if new_oh_en != cfg.overhead_enabled:
                    cfg.overhead_enabled = new_oh_en
                    overhead_changed = True

            if "overhead_camera_index" in updates and updates["overhead_camera_index"] is not None:
                new_idx = int(updates["overhead_camera_index"])
                if new_idx < 0 or new_idx > 15:
                    raise ValueError(f"overhead_camera_index must be between 0 and 15, got {new_idx}")
                if new_idx != cfg.overhead_camera_index:
                    cfg.overhead_camera_index = new_idx
                    if cfg.overhead_enabled:
                        overhead_changed = True

            if "overhead_width" in updates and updates["overhead_width"] is not None:
                new_w = max(160, min(3840, int(updates["overhead_width"])))
                if new_w != cfg.overhead_width:
                    cfg.overhead_width = new_w
                    if cfg.overhead_enabled:
                        overhead_changed = True

            if "overhead_height" in updates and updates["overhead_height"] is not None:
                new_h = max(120, min(2160, int(updates["overhead_height"])))
                if new_h != cfg.overhead_height:
                    cfg.overhead_height = new_h
                    if cfg.overhead_enabled:
                        overhead_changed = True

            if overhead_changed and cfg.overhead_enabled and not self._overhead_replay_active:
                self._overhead_mode = "connecting"
                self._overhead_active = False
                self._overhead_error = None

        if must_stop_running:
            self.stop()
        if explicit_car_config:
            with self._lock:
                self._manual_preset_locked = True
                is_usb_now = self._config.car_transport == "usb_relay"
            if is_usb_now:
                with self._lock:
                    self._connected_wifi_ssid = None
                    self._car_auto_matched = False
            else:
                ssid_now = self._wifi_ssid_provider()
                with self._lock:
                    self._connected_wifi_ssid = ssid_now
                    self._manual_preset_override_ssid = (ssid_now or "").strip()
        elif switched_to_wifi_transport:
            with self._lock:
                in_real = self._config.source_mode == "real"
                curr_p = self._config.car_config_path
                if self._is_localhost_ip(self._load_calibration(curr_p).protocol.car_ip):
                    self._manual_preset_locked = False
            if in_real:
                self._apply_wifi_auto_detect(force=not self._manual_preset_locked)
        elif entered_real_mode:
            with self._lock:
                can_auto = (self._config.car_transport == "wifi") and (not self._manual_preset_locked)
            if can_auto:
                self._apply_wifi_auto_detect(force=True)
        if overhead_changed:
            if self._config.overhead_enabled and not self._overhead_replay_active:
                self._publish_overhead_jpeg(
                    _render_idle_frame(
                        f"CONNECTING CAMERA {self._config.overhead_camera_index}...",
                        "Opening overhead webcam",
                    )
                )
            self._sync_overhead_webcam()
        return self.get_status()

    @staticmethod
    def _direct_real_manual_command(
        *,
        forward: bool,
        brake: bool,
        left: bool,
        right: bool,
        target_speed: float,
        reverse: bool = False,
    ) -> ControlCommand:
        """Immediate zero-ramp manual command for physical RC car control (eliminates virtual ramp lag)."""
        clamped_target = max(0.0, min(100.0, float(target_speed)))
        if brake or (forward == reverse):
            speed = 0.0
        elif forward:
            speed = clamped_target
        else:
            speed = -clamped_target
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
        reverse: bool = False,
        brake: bool = False,
        left: bool = False,
        right: bool = False,
    ) -> None:
        """Update keyboard/touch manual control state and immediately transmit UDP in real-car manual mode."""
        fwd, rev, brk, lft, rgt = bool(forward), bool(reverse), bool(brake), bool(left), bool(right)
        immediate_actuator: CarActuator | None = None
        immediate_cmd: ControlCommand | None = None

        with self._lock:
            self._manual = ManualInputState(
                forward=fwd,
                reverse=rev,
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
                    reverse=rev,
                    brake=brk,
                    left=lft,
                    right=rgt,
                    target_speed=self._config.manual_target_speed,
                )
                immediate_cmd = self._active_calibration.scale_command(raw_cmd, apply_turn_boost=False)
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
            self._pending_gate_reload = False
            self._pending_gate_floor_change = False
            self._pending_gate_realism_change = False
            self._pending_gate_light_change = False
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
        """Cleanly halt any running session and release overhead webcam on server shutdown."""
        self.stop(render_idle=False)
        self._stop_overhead_webcam(clear_status=True)

    # --- Internal Worker & Mode Loops ---

    def _read_manual_flags(self) -> tuple[bool, bool, bool, bool, bool]:
        now = time.monotonic()
        with self._lock:
            m = self._manual
            if (now - m.updated_at) > self.manual_timeout_s:
                return False, False, False, False, False
            return m.forward, m.reverse, m.brake, m.left, m.right

    def _make_recording_dir(self, source_mode: str, custom_name: str) -> Path:
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in custom_name).strip("_")
        base_dir = self.project_root / "recordings"
        if not safe:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            with self._lock:
                is_usb = self._config.car_transport == "usb_relay"
                cid = int(self._config.gate_car_id)
                is_race = bool(self._config.gate_race_mode)
            tag = ""
            if is_usb:
                tag = "_usb"
            elif is_race and source_mode == "real_gates":
                tag = f"_car{cid}"
            safe = f"gui_{source_mode}{tag}_{ts}"
            candidate = base_dir / safe
            idx = 2
            while candidate.exists():
                candidate = base_dir / f"{safe}_{idx}"
                idx += 1
            return candidate
        return base_dir / safe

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
        """Apply autonomous speed selector percentage (10..100%) while preserving full stops and direction."""
        if abs(cmd.speed) <= 1e-6:
            return cmd
        return ControlCommand(wheel=cmd.wheel, speed=cmd.speed * (auto_speed_pct / 100.0))

    def _run_worker(self) -> None:
        with self._lock:
            source_mode = self._config.source_mode
            arena_mode = self._config.arena_mode
        try:
            if source_mode == "sim":
                if arena_mode == "gates":
                    self._loop_gate_simulator()
                else:
                    self._loop_simulator()
            elif source_mode == "real":
                if arena_mode == "gates":
                    self._loop_gate_real_car()
                else:
                    self._loop_real_car()
            elif source_mode == "recording":
                if arena_mode == "gates":
                    self._loop_gate_recording()
                else:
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

    def _loop_gate_simulator(self) -> None:
        """Closed-loop Phase 2 2x2 m Gate-Arena simulator loop (Autonomous + Manual + Live 2D SLAM + Arcade HUD)."""
        def _delay_steps(delay_ms: int, fps: float) -> int:
            return max(1, int(round((float(delay_ms) / 1000.0) * float(fps))))

        with self._lock:
            fps = self._config.sim_fps
            delay_ms = self._config.sim_delay_ms
            floor_theme = self._config.gate_floor_theme
            difficulty = self._config.gate_difficulty
            realism = self._config.gate_realism_profile
            light_mode = self._config.gate_traffic_light_mode
            seed = self._config.gate_seed

        d_steps = _delay_steps(delay_ms, fps)
        phys_cfg = CarPhysicsConfig(command_latency_steps=d_steps)
        sim = GateArenaSimulator(
            fps=fps,
            seed=seed,
            difficulty=difficulty,
            floor_theme=floor_theme,
            realism_profile=realism,
            traffic_light_mode=light_mode,
            physics_config=phys_cfg,
        )
        sim.open()
        perception = GatePerception(sim.spec)
        mapper = GateArenaMapper(physics_config=sim.physics.config, delay_steps=d_steps)
        controller = GateNavigationController(
            GateControllerConfig(
                gate_count=sim.spec.gate_count,
                wait_for_traffic_light=True,
                delay_compensation_s=d_steps * sim.dt,
            ),
            physics_config=sim.physics.config,
        )
        overlay = GateOverlayRenderer(gate_count=sim.spec.gate_count)

        with self._lock:
            self._active_track_name = f"Gate Arena #{sim.seed} ({sim.difficulty})"

        manual_wheel = WHEEL_CENTER
        manual_speed = 0.0
        ema_fps = sim.fps
        recorder: RaceRecorder | None = None
        finished_wall_t: float | None = None
        auto_finished = False
        finish_elapsed_s = 0.0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()

                with self._lock:
                    drive_mode = self._config.drive_mode
                    overlay_on = self._config.overlay_enabled
                    want_record = self._config.record_enabled
                    rec_name = self._config.record_name
                    auto_speed_pct = self._config.auto_speed_pct
                    target_speed = self._config.manual_target_speed
                    do_reload = self._pending_gate_reload
                    do_floor = self._pending_gate_floor_change
                    do_realism = self._pending_gate_realism_change
                    do_light = self._pending_gate_light_change
                    do_reset = self._pending_reset
                    do_dmode = self._pending_drive_mode_change
                    do_delay = self._pending_delay_change
                    new_floor = self._config.gate_floor_theme
                    new_diff = self._config.gate_difficulty
                    new_realism = self._config.gate_realism_profile
                    new_light = self._config.gate_traffic_light_mode
                    new_seed = self._config.gate_seed
                    new_delay_ms = self._config.sim_delay_ms
                    self._pending_gate_reload = False
                    self._pending_gate_floor_change = False
                    self._pending_gate_realism_change = False
                    self._pending_gate_light_change = False
                    self._pending_reset = False
                    self._pending_drive_mode_change = False
                    self._pending_delay_change = False

                if do_floor:
                    sim.set_floor_theme(new_floor)
                if do_realism:
                    sim.set_realism_profile(new_realism)
                if do_light:
                    sim.set_traffic_light_mode(new_light)
                if do_delay:
                    ns = _delay_steps(new_delay_ms, sim.fps)
                    sim.physics.set_command_latency_steps(ns)
                    mapper.set_delay_steps(ns)
                    controller.set_delay_compensation_s(ns * sim.dt)
                if do_reload:
                    sim.regenerate_layout(seed=new_seed, difficulty=new_diff)
                    perception.reset()
                    mapper.reset()
                    controller.reset()
                    overlay.reset()
                    manual_wheel, manual_speed = WHEEL_CENTER, 0.0
                    with self._lock:
                        self._active_track_name = f"Gate Arena #{sim.seed} ({sim.difficulty})"
                elif do_reset:
                    sim.reset()
                    perception.reset()
                    mapper.reset()
                    controller.reset()
                    overlay.reset()
                    manual_wheel, manual_speed = WHEEL_CENTER, 0.0
                elif do_dmode:
                    manual_wheel, manual_speed = WHEEL_CENTER, 0.0

                recorder = self._sync_recorder(recorder, want_record, sim.fps, "gates", rec_name)
                if recorder is not None:
                    recorder.set_gates_mapper(mapper)

                frame = sim.read()
                assert frame is not None

                gt_pre = sim.get_ground_truth()
                active_target = controller._target_gate if drive_mode == "autonomous" else gt_pre.target_gate
                p_state = perception.process(frame, target_gate=active_target, detect_rival=False)
                map_snap = mapper.update(p_state)

                decision = None
                if drive_mode == "autonomous":
                    controller.set_effective_speed_scale(auto_speed_pct / 100.0)
                    decision = controller.compute(p_state, mapper, sim.dt)
                    cmd = self._scale_auto_command(decision.command, auto_speed_pct)
                    controller.notify_executed_command(cmd, sim.dt)
                    ctrl_mode_lbl = decision.mode
                else:
                    fwd, rev, brk, lft, rgt = self._read_manual_flags()
                    manual_wheel, manual_speed = update_manual_controls(
                        manual_wheel,
                        manual_speed,
                        forward=fwd,
                        reverse=rev,
                        brake=brk,
                        left=lft,
                        right=rgt,
                        dt=sim.dt,
                        target_speed=target_speed,
                    )
                    cmd = ControlCommand(wheel=manual_wheel, speed=manual_speed)
                    ctrl_mode_lbl = "MANUAL"

                mapper.predict_odometry(cmd, sim.dt)
                sim.send(cmd)
                gt = sim.get_ground_truth()
                if drive_mode == "manual" and gt.just_passed_gate is not None:
                    mapper.mark_gate_passed(gt.just_passed_gate, frame.timestamp)
                    map_snap = mapper.snapshot()

                proc_s = max(time.perf_counter() - t0, 1e-6)
                ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                ovl_img: np.ndarray | None = None
                if overlay_on or recorder is not None:
                    g_lbl = f"GATES:{'AUTO' if drive_mode == 'autonomous' else 'MANUAL'}"
                    ovl_img = overlay.render(
                        frame,
                        p_state,
                        cmd,
                        map_snapshot=map_snap,
                        decision=decision,
                        target_gate=gt.target_gate,
                        gates_passed=gt.gates_passed,
                        ctrl_mode=ctrl_mode_lbl,
                        traffic_light_color=gt.traffic_light_state,
                        measured_fps=ema_fps,
                        mode=g_lbl,
                        elapsed_time=gt.elapsed_time,
                        just_passed_gate=gt.just_passed_gate,
                        split_time_s=gt.split_times[-1] if gt.split_times else None,
                    )

                if recorder is not None and ovl_img is not None:
                    recorder.record(frame, ovl_img, cmd, overhead_frame=self._get_current_overhead_frame())

                disp_fpv = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                minimap = sim.render_top_down(size=self.sim_display_height)
                combined = _compose_sim_display(disp_fpv, minimap, height=self.sim_display_height)
                self._publish_jpeg(_encode_jpeg(combined, quality=82))

                with self._lock:
                    self._telemetry = TelemetrySnapshot(
                        fps=round(ema_fps, 1),
                        frame_id=frame.frame_id,
                        wheel=round(cmd.wheel, 1),
                        speed=round(cmd.speed, 1),
                        frame_valid=p_state.is_valid,
                        rejection_reason=p_state.rejection_reason,
                        confidence=round(p_state.target_observation.confidence, 2) if p_state.target_observation else 0.0,
                        lap=gt.gates_passed,
                        elapsed_time=round(gt.elapsed_time, 2),
                        lateral_offset=None,
                        speed_mps=round(gt.speed, 2),
                        is_off_track=gt.false_start or gt.wall_collision or gt.prop_collision,
                        target_gate=gt.target_gate,
                        gates_passed=gt.gates_passed,
                        gate_count=sim.spec.gate_count,
                        traffic_light_state=gt.traffic_light_state,
                        false_start=gt.false_start,
                        gate_collision=gt.gate_collision,
                        gate_collision_count=gt.gate_collision_count,
                        wall_collision=gt.wall_collision or gt.prop_collision,
                        race_finished=gt.race_finished,
                        ctrl_mode=ctrl_mode_lbl,
                        mapped_gates_count=len(map_snap.gates),
                    )

                if self.auto_stop_on_gate_finish and gt.race_finished:
                    if finished_wall_t is None:
                        finished_wall_t = time.perf_counter()
                        finish_elapsed_s = gt.split_times[-1] if gt.split_times else gt.elapsed_time
                    elif (time.perf_counter() - finished_wall_t) >= self.gate_finish_hold_s:
                        auto_finished = True
                        break
                else:
                    finished_wall_t = None

                sleep_s = sim.dt - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    self._stop_event.wait(timeout=sleep_s)
        finally:
            if recorder is not None:
                recorder.close()
                with self._lock:
                    self._active_recording_dir = None
            sim.close()
            if auto_finished:
                self._publish_jpeg(
                    _render_idle_frame("STOPPED", f"Finished 10/10 ({finish_elapsed_s:.1f}s) - Press Start")
                )
                if self._on_gate_race_finished is not None:
                    self._on_gate_race_finished()

    def _loop_gate_real_car(self) -> None:
        """Real physical WiFi RC car loop in Phase 2 Gate Arena mode (ArUco + SLAM + gates_map.csv)."""
        wifi_ssid, _matched, active_cal_path = self._apply_wifi_auto_detect(force=False)
        with self._lock:
            dry_run = self._config.car_dry_run
            transport = self._config.car_transport
            init_race_mode = self._config.gate_race_mode
            init_car_id = self._config.gate_car_id
            init_wait_tl = self._config.gate_wait_for_traffic_light
        cal = self._load_effective_calibration(active_cal_path, transport)
        is_usb_relay = self._is_localhost_ip(cal.protocol.car_ip)
        hud_link_tag = "USB" if is_usb_relay else extract_wifi_last4(wifi_ssid)
        car_label = car_preset_display_name(active_cal_path)
        with self._lock:
            self._active_track_name = f"Real Gates ({car_label}{' USB' if is_usb_relay else ''})"

        source = self._real_source_factory(cal)
        actuator = self._real_actuator_factory(cal, dry_run)
        perception = GatePerception()
        # Real physical RC car has mechanical steering deadband/play near wheel=50%: calibrate odometry yaw profile
        mapper = GateArenaMapper(
            delay_steps=6,
            odom_steer_deadband=0.05,
            odom_steer_expo=1.10,
            odom_yaw_scale=0.90,
        )
        controller = GateNavigationController(
            GateControllerConfig(
                gate_count=perception.spec.gate_count,
                wait_for_traffic_light=init_wait_tl,
                # When waiting for a physical traffic light is enabled, never auto-release on red after 2s!
                no_anchor_release_s=None if init_wait_tl else 2.0,
                race_mode=init_race_mode,
                car_id=init_car_id,
                race_cruise_speed_pct=75.0,
            )
        )
        overlay = GateOverlayRenderer(gate_count=perception.spec.gate_count)
        recorder: RaceRecorder | None = None

        with self._lock:
            self._active_actuator = actuator
            self._active_calibration = cal
            self._connected_wifi_ssid = wifi_ssid

        try:
            with source, actuator:
                ema_fps = source.fps if source.fps > 0 else 25.0
                last_t: float | None = None
                start_t: float | None = None
                finished_wall_t: float | None = None
                auto_finished = False
                finish_elapsed_s = 0.0
                while not self._stop_event.is_set():
                    t0 = time.perf_counter()
                    with self._lock:
                        drive_mode = self._config.drive_mode
                        overlay_on = self._config.overlay_enabled
                        want_record = self._config.record_enabled
                        rec_name = self._config.record_name
                        auto_speed_pct = self._config.auto_speed_pct
                        target_speed = self._config.manual_target_speed
                        gate_race_mode = self._config.gate_race_mode
                        gate_car_id = self._config.gate_car_id
                        gate_wait_tl = self._config.gate_wait_for_traffic_light
                        do_reset = self._pending_reset
                        do_dmode = self._pending_drive_mode_change
                        self._pending_reset = False
                        self._pending_drive_mode_change = False

                    if (
                        controller.config.race_mode != gate_race_mode
                        or controller.config.car_id != gate_car_id
                        or controller.config.wait_for_traffic_light != gate_wait_tl
                    ):
                        controller.config = replace(
                            controller.config,
                            race_mode=gate_race_mode,
                            car_id=gate_car_id,
                            wait_for_traffic_light=gate_wait_tl,
                            no_anchor_release_s=None if gate_wait_tl else 2.0,
                        )
                        if (not gate_wait_tl) and controller._mode == "WAIT_GREEN":
                            controller._mode = "APPROACH_GATE"

                    if do_reset:
                        perception.reset()
                        mapper.reset()
                        controller.reset()
                        overlay.reset()
                        start_t = None
                        finished_wall_t = None
                    if do_dmode:
                        actuator.stop()

                    frame = source.read()
                    if frame is None:
                        if not self._stop_event.is_set():
                            raise ConnectionError("Real car RTSP stream disconnected.")
                        break

                    now = time.perf_counter()
                    loop_dt = max(0.01, min(0.20, (now - last_t) if last_t is not None else (1.0 / max(source.fps, 1.0))))
                    last_t = now
                    if start_t is None:
                        start_t = frame.timestamp
                    elapsed = max(0.0, frame.timestamp - start_t)

                    recorder = self._sync_recorder(recorder, want_record, source.fps, "real_gates", rec_name)
                    if recorder is not None:
                        recorder.set_gates_mapper(mapper)

                    p_state = perception.process(
                        frame,
                        target_gate=controller._target_gate,
                        detect_rival=gate_race_mode,
                    )
                    map_snap = mapper.update(p_state)

                    with self._lock:
                        active_cal = self._active_calibration or cal

                    decision = None
                    if drive_mode == "autonomous":
                        eff_scale = (auto_speed_pct / 100.0) * active_cal.speed_scale
                        controller.set_effective_speed_scale(eff_scale)
                        decision = controller.compute(p_state, mapper, loop_dt)
                        raw_cmd = self._scale_auto_command(decision.command, auto_speed_pct)
                        ctrl_mode_lbl = decision.mode
                    else:
                        fwd, rev, brk, lft, rgt = self._read_manual_flags()
                        raw_cmd = self._direct_real_manual_command(
                            forward=fwd, reverse=rev, brake=brk, left=lft, right=rgt, target_speed=target_speed
                        )
                        ctrl_mode_lbl = "MANUAL"

                    unboosted_cmd = active_cal.scale_command(raw_cmd, apply_turn_boost=False)
                    cmd = active_cal.scale_command(raw_cmd, apply_turn_boost=(drive_mode == "autonomous"))
                    # Ensure full-lock SEARCH_REVERSE / STUCK_RECOVERY never stalls under low auto_speed_pct
                    if (
                        drive_mode == "autonomous"
                        and decision is not None
                        and decision.mode in ("SEARCH_REVERSE", "STUCK_RECOVERY")
                        and cmd.speed < 0.0
                        and abs(cmd.wheel - WHEEL_CENTER) >= 25.0
                    ):
                        min_rev = float(controller.config.min_reverse_turn_speed_pct)
                        if abs(cmd.speed) < min_rev:
                            cmd = ControlCommand(wheel=cmd.wheel, speed=-min_rev)
                    actuator.send(cmd)
                    controller.notify_executed_command(unboosted_cmd, loop_dt)
                    mapper.predict_odometry(unboosted_cmd, loop_dt)

                    proc_s = max(time.perf_counter() - t0, 1e-6)
                    ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                    ovl_img: np.ndarray | None = None
                    if overlay_on or recorder is not None:
                        ovl_img = overlay.render(
                            frame,
                            p_state,
                            cmd,
                            map_snapshot=map_snap,
                            decision=decision,
                            target_gate=controller._target_gate,
                            gates_passed=controller._gates_passed,
                            ctrl_mode=ctrl_mode_lbl,
                            measured_fps=ema_fps,
                            mode=(
                                f"CAR {gate_car_id} RACE:{drive_mode.upper()}"
                                if gate_race_mode
                                else f"REAL GATES:{drive_mode.upper()}"
                            ),
                            elapsed_time=elapsed,
                            car_name=car_label,
                            wifi_last4=hud_link_tag,
                        )
                    if recorder is not None and ovl_img is not None:
                        recorder.record(frame, ovl_img, cmd, overhead_frame=self._get_current_overhead_frame())

                    view_img = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                    self._publish_jpeg(_encode_jpeg(_resize_to_height(view_img, self.video_display_height)))

                    with self._lock:
                        self._telemetry = TelemetrySnapshot(
                            fps=round(ema_fps, 1),
                            frame_id=frame.frame_id,
                            wheel=round(cmd.wheel, 1),
                            speed=round(cmd.speed, 1),
                            frame_valid=p_state.is_valid,
                            rejection_reason=p_state.rejection_reason,
                            confidence=round(p_state.target_observation.confidence, 2) if p_state.target_observation else 0.0,
                            lap=controller._gates_passed,
                            elapsed_time=round(elapsed, 2),
                            target_gate=controller._target_gate,
                            gates_passed=controller._gates_passed,
                            gate_count=perception.spec.gate_count,
                            traffic_light_state=p_state.traffic_light.debounced_color,
                            race_finished=(controller._mode == "FINISH"),
                            ctrl_mode=ctrl_mode_lbl,
                            mapped_gates_count=len(map_snap.gates),
                        )

                    if self.auto_stop_on_gate_finish and drive_mode == "autonomous" and controller._mode == "FINISH":
                        if finished_wall_t is None:
                            finished_wall_t = time.perf_counter()
                            finish_elapsed_s = elapsed
                        elif (time.perf_counter() - finished_wall_t) >= self.gate_finish_hold_s:
                            actuator.stop()
                            auto_finished = True
                            break
                    else:
                        finished_wall_t = None
        finally:
            if recorder is not None:
                recorder.close()
                with self._lock:
                    self._active_recording_dir = None
            if auto_finished:
                self._publish_jpeg(
                    _render_idle_frame("STOPPED", f"Finished 10/10 ({finish_elapsed_s:.1f}s) - Press Start")
                )
                if self._on_gate_race_finished is not None:
                    self._on_gate_race_finished()

    def _loop_gate_recording(self) -> None:
        """Open-loop Gate Perception + 2D SLAM + Arcade Overlay playback over recorded gate videos."""
        with self._lock:
            vpath_str = self._config.video_path
        if not vpath_str:
            raise FileNotFoundError("No video file selected. Choose a recording before starting.")
        vpath = self._resolve_path(vpath_str)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")
        with self._lock:
            self._active_track_name = f"Gate Rec: {vpath.name}"

        perception = GatePerception()
        # Real physical RC car has mechanical steering deadband/play near wheel=50%: calibrate odometry yaw profile
        mapper = GateArenaMapper(
            delay_steps=6,
            odom_steer_deadband=0.05,
            odom_steer_expo=1.10,
            odom_yaw_scale=0.90,
        )
        controller = GateNavigationController(
            GateControllerConfig(gate_count=perception.spec.gate_count, wait_for_traffic_light=True)
        )
        overlay = GateOverlayRenderer(gate_count=perception.spec.gate_count)
        recorder: RaceRecorder | None = None

        try:
            while not self._stop_event.is_set():
                source = VideoFileSource(vpath)
                perception.reset()
                mapper.reset()
                controller.reset()
                overlay.reset()
                with source:
                    dt = 1.0 / max(source.fps, 1.0)
                    ema_fps = source.fps
                    while not self._stop_event.is_set():
                        t0 = time.perf_counter()
                        with self._lock:
                            overlay_on = self._config.overlay_enabled
                            want_record = self._config.record_enabled
                            rec_name = self._config.record_name
                            auto_speed_pct = self._config.auto_speed_pct
                            gate_race_mode = self._config.gate_race_mode
                            do_reset = self._pending_reset
                            self._pending_reset = False
                        if do_reset:
                            break
                        if controller.config.race_mode != gate_race_mode:
                            controller.config = replace(controller.config, race_mode=gate_race_mode)
                        recorder = self._sync_recorder(recorder, want_record, source.fps, "rec_gates", rec_name)
                        if recorder is not None:
                            recorder.set_gates_mapper(mapper)

                        frame = source.read()
                        if frame is None:
                            break
                        p_state = perception.process(
                            frame,
                            target_gate=controller._target_gate,
                            detect_rival=gate_race_mode,
                        )
                        map_snap = mapper.update(p_state)
                        controller.set_effective_speed_scale(auto_speed_pct / 100.0)
                        decision = controller.compute(p_state, mapper, dt)
                        cmd = self._scale_auto_command(decision.command, auto_speed_pct)
                        controller.notify_executed_command(cmd, dt)
                        mapper.predict_odometry(cmd, dt)

                        proc_s = max(time.perf_counter() - t0, 1e-6)
                        ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)
                        ovl_img: np.ndarray | None = None
                        if overlay_on or recorder is not None:
                            ovl_img = overlay.render(
                                frame,
                                p_state,
                                cmd,
                                map_snapshot=map_snap,
                                decision=decision,
                                measured_fps=ema_fps,
                                mode="GATES REC",
                                elapsed_time=frame.timestamp,
                            )
                        if recorder is not None and ovl_img is not None:
                            recorder.record(frame, ovl_img, cmd, overhead_frame=self._get_current_overhead_frame())

                        view_img = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                        self._publish_jpeg(_encode_jpeg(_resize_to_height(view_img, self.video_display_height)))
                        with self._lock:
                            self._telemetry = TelemetrySnapshot(
                                fps=round(ema_fps, 1),
                                frame_id=frame.frame_id,
                                wheel=round(cmd.wheel, 1),
                                speed=round(cmd.speed, 1),
                                frame_valid=p_state.is_valid,
                                lap=decision.gates_passed,
                                elapsed_time=round(frame.timestamp, 2),
                                target_gate=decision.target_gate,
                                gates_passed=decision.gates_passed,
                                gate_count=perception.spec.gate_count,
                                traffic_light_state=p_state.traffic_light.debounced_color,
                                ctrl_mode=decision.mode,
                                mapped_gates_count=len(map_snap.gates),
                            )
                        sleep_s = dt - (time.perf_counter() - t0)
                        if sleep_s > 0.001:
                            self._stop_event.wait(timeout=sleep_s)
                with self._lock:
                    should_loop = self._config.loop_video
                if not should_loop:
                    break
        finally:
            if recorder is not None:
                recorder.close()
                with self._lock:
                    self._active_recording_dir = None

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
        finished_wall_t: float | None = None
        auto_finished = False
        finish_elapsed_s = 0.0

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
                    sim.reset(randomize_scenery=True)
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
                    fwd, rev, brk, lft, rgt = self._read_manual_flags()
                    manual_wheel, manual_speed = update_manual_controls(
                        manual_wheel,
                        manual_speed,
                        forward=fwd,
                        reverse=rev,
                        brake=brk,
                        left=lft,
                        right=rgt,
                        dt=sim.dt,
                        target_speed=target_speed,
                    )
                    cmd = ControlCommand(wheel=manual_wheel, speed=manual_speed)

                sim.send(cmd)
                gt = sim.get_ground_truth()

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
                    recorder.record(frame, ovl_img, cmd, overhead_frame=self._get_current_overhead_frame())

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
        wifi_ssid, _, cal_path = self._apply_wifi_auto_detect(force=False)
        with self._lock:
            dry_run = self._config.car_dry_run
            transport = self._config.car_transport
            self._active_track_name = "Physical Track"

        cal = self._load_effective_calibration(cal_path, transport)
        is_usb_relay = self._is_localhost_ip(cal.protocol.car_ip)
        wifi_last4 = "USB" if is_usb_relay else extract_wifi_last4(wifi_ssid)
        source = self._real_source_factory(cal)
        actuator = self._real_actuator_factory(cal, dry_run)
        perception = self._perception_factory()
        controller = self._controller_factory()
        overlay = OverlayRenderer()

        controller.reset()
        manual_wheel = WHEEL_CENTER
        manual_speed = 0.0

        with self._lock:
            self._active_actuator = actuator
            self._active_calibration = cal
            self._connected_wifi_ssid = wifi_ssid
            init_drive_mode = self._config.drive_mode
            want_auto_delay = self._config.auto_delay_calibration

        # Dedicated background worker for Overlay + RaceRecorder + Web JPEG so disk/UI work
        # never delays perception -> controller -> UDP actuator dispatch on the control thread.
        post_queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue(maxsize=128)
        post_thread: threading.Thread | None = None
        post_started = False

        def _post_worker(fps_val: float) -> None:
            post_recorder: RaceRecorder | None = None
            last_jpg_t = 0.0
            try:
                while True:
                    item = post_queue.get()
                    if item is None:
                        break
                    (
                        p_frame,
                        p_state,
                        p_cmd,
                        p_overlay_on,
                        p_want_record,
                        p_rec_name,
                        p_mode_lbl,
                        p_ema_fps,
                        p_overhead_frame,
                        p_car_name,
                        p_wifi_last4,
                    ) = item
                    post_recorder = self._sync_recorder(post_recorder, p_want_record, fps_val, "real", p_rec_name)

                    ovl_img: np.ndarray | None = None
                    if p_overlay_on or post_recorder is not None:
                        ovl_img = overlay.render(
                            p_frame,
                            p_state,
                            p_cmd,
                            measured_fps=p_ema_fps,
                            mode=p_mode_lbl,
                            elapsed_time=p_frame.timestamp,
                            car_name=p_car_name,
                            wifi_last4=p_wifi_last4,
                        )

                    if post_recorder is not None and ovl_img is not None:
                        post_recorder.record(p_frame, ovl_img, p_cmd, overhead_frame=p_overhead_frame)

                    # Publish JPEG to Web UI; if backlog exists while recording, skip intermediate UI encodes
                    now_p = time.perf_counter()
                    if post_queue.qsize() <= 1 or (now_p - last_jpg_t) >= 0.04:
                        last_jpg_t = now_p
                        view_img = ovl_img if (p_overlay_on and ovl_img is not None) else p_frame.image
                        disp = _resize_to_height(view_img, self.video_display_height)
                        self._publish_jpeg(_encode_jpeg(disp))
            finally:
                if post_recorder is not None:
                    post_recorder.close()
                with self._lock:
                    self._active_recording_dir = None

        consecutive_timeouts = 0
        reconnect_attempts = 0
        try:
            with source, actuator:
                dt = 1.0 / max(source.fps, 1.0)
                ema_fps = source.fps
                default_pred_max_speed = float(getattr(getattr(controller, "config", None), "predicted_max_speed_mps", 0.65))

                # Optional single-pulse end-to-end delay calibration at start of real autonomous run
                if init_drive_mode == "autonomous" and not dry_run and want_auto_delay and not self._stop_event.is_set():
                    def _show_delay_cal_frame(cal_frame: Frame, banner: str) -> None:
                        with self._lock:
                            cal_car_name = car_preset_display_name(self._config.car_config_path)
                        ovl = overlay.render(
                            cal_frame,
                            LaneState(is_valid=True, confidence=1.0),
                            ControlCommand.stop(),
                            measured_fps=source.fps,
                            mode=banner,
                            elapsed_time=cal_frame.timestamp,
                            car_name=cal_car_name,
                            wifi_last4=wifi_last4,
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

                post_thread = threading.Thread(
                    target=_post_worker,
                    args=(source.fps,),
                    name="real-postproc-worker",
                    daemon=True,
                )
                post_thread.start()
                post_started = True

                last_frame_t: float | None = None
                prev_want_record = False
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

                    need_perception = (drive_mode == "autonomous") or overlay_on or want_record
                    state = perception.process(frame) if need_perception else LaneState(is_valid=True, confidence=1.0)

                    if drive_mode == "autonomous":
                        raw_cmd = self._scale_auto_command(controller.compute(state, loop_dt), auto_speed_pct)
                    else:
                        fwd, rev, brk, lft, rgt = self._read_manual_flags()
                        raw_cmd = self._direct_real_manual_command(
                            forward=fwd,
                            reverse=rev,
                            brake=brk,
                            left=lft,
                            right=rgt,
                            target_speed=target_speed,
                        )
                        manual_wheel, manual_speed = raw_cmd.wheel, raw_cmd.speed

                    with self._lock:
                        active_cal = self._active_calibration or cal
                        active_car_name = car_preset_display_name(self._config.car_config_path)
                    if drive_mode == "autonomous" and hasattr(controller, "set_predicted_max_speed"):
                        # Weak-in-turns cars move ~0.35-0.40 m/s even with corner drag boost;
                        # keep healthy fast cars at the controller's default predicted_max_speed_mps.
                        if active_cal.weak_in_turns:
                            controller.set_predicted_max_speed(0.38)
                        else:
                            controller.set_predicted_max_speed(default_pred_max_speed)
                    unboosted_cmd = active_cal.scale_command(raw_cmd, apply_turn_boost=False)
                    cmd = active_cal.scale_command(raw_cmd, apply_turn_boost=(drive_mode == "autonomous"))
                    if drive_mode == "autonomous" and hasattr(controller, "notify_executed_command"):
                        # Feed pre-boost speed to Smith Predictor: corner boost only overcomes wheel-scrub drag,
                        # it does not double actual ground speed.
                        controller.notify_executed_command(unboosted_cmd)
                    actuator.send(cmd)

                    proc_s = max(time.perf_counter() - t0, 1e-6)
                    ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)
                    self._update_telemetry(frame, state, cmd, ema_fps)

                    suffix = ":DRY" if dry_run else ""
                    mode_lbl = f"REAL:{drive_mode.upper()}{suffix}"
                    overhead_snap = self._get_current_overhead_frame() if want_record else None
                    post_item = (
                        frame,
                        state,
                        cmd,
                        overlay_on,
                        want_record,
                        rec_name,
                        mode_lbl,
                        ema_fps,
                        overhead_snap,
                        active_car_name,
                        wifi_last4,
                    )
                    # When not recording, drop stale preview-only frames so Web UI stays zero-backlog.
                    if not want_record and not prev_want_record:
                        while post_queue.qsize() >= 1:
                            try:
                                post_queue.get_nowait()
                            except queue.Empty:
                                break
                    try:
                        post_queue.put_nowait(post_item)
                    except queue.Full:
                        # Drop oldest item if disk I/O stalls for >5s so control loop never blocks
                        try:
                            post_queue.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            post_queue.put_nowait(post_item)
                        except queue.Full:
                            pass
                    prev_want_record = want_record
        finally:
            with self._lock:
                self._active_actuator = None
                self._active_calibration = None
            try:
                actuator.stop()
            except Exception:
                pass
            if post_started and post_thread is not None:
                # Guarantee sentinel delivery even if queue was full, then flush & close recorder cleanly
                while True:
                    try:
                        post_queue.put_nowait(None)
                        break
                    except queue.Full:
                        try:
                            post_queue.get_nowait()
                        except queue.Empty:
                            pass
                post_thread.join(timeout=10.0)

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

        sibling_overhead_path = vpath.parent / "overhead.mp4"
        has_sibling_overhead = sibling_overhead_path.exists() and vpath.name.lower() != "overhead.mp4"

        perception = self._perception_factory()
        controller = self._controller_factory()
        overlay = OverlayRenderer()
        recorder: RaceRecorder | None = None

        if has_sibling_overhead:
            with self._lock:
                self._overhead_replay_active = True
                self._overhead_mode = "replay"
                self._overhead_active = True
                self._overhead_error = None

        try:
            while not self._stop_event.is_set():
                source = VideoFileSource(vpath)
                overhead_replay: VideoFileSource | None = None
                if has_sibling_overhead:
                    try:
                        cand = VideoFileSource(sibling_overhead_path)
                        cand.open()
                        overhead_replay = cand
                    except Exception:
                        overhead_replay = None
                controller.reset()
                if hasattr(perception, "reset"):
                    perception.reset()

                try:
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

                            ov_replay_frame: Frame | None = None
                            if overhead_replay is not None:
                                ov_replay_frame = overhead_replay.read()
                                if ov_replay_frame is not None:
                                    with self._lock:
                                        self._overhead_mode = "replay"
                                        self._overhead_active = True
                                        self._overhead_error = None
                                        self._overhead_resolution = f"{ov_replay_frame.width}x{ov_replay_frame.height}"
                                        self._overhead_fps = float(overhead_replay.fps)
                                    ov_disp = _resize_to_height(ov_replay_frame.image, self.overhead_display_height)
                                    self._publish_overhead_jpeg(_encode_jpeg(ov_disp, quality=80))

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
                                rec_ov = ov_replay_frame if ov_replay_frame is not None else self._get_current_overhead_frame()
                                recorder.record(frame, ovl_img, cmd, overhead_frame=rec_ov)

                            view_img = ovl_img if (overlay_on and ovl_img is not None) else frame.image
                            disp = _resize_to_height(view_img, self.video_display_height)
                            self._publish_jpeg(_encode_jpeg(disp))

                            self._update_telemetry(frame, state, cmd, ema_fps)

                            elapsed = time.perf_counter() - t0
                            sleep_s = frame_period - elapsed
                            if sleep_s > 0.001:
                                self._stop_event.wait(timeout=sleep_s)
                finally:
                    if overhead_replay is not None:
                        overhead_replay.close()

                with self._lock:
                    should_loop = self._config.loop_video
                if not should_loop:
                    break
        finally:
            if has_sibling_overhead:
                restore_idle = False
                with self._lock:
                    self._overhead_replay_active = False
                    if self._config.overhead_enabled and self._overhead_source is not None:
                        self._overhead_mode = "webcam"
                        self._overhead_active = True
                    else:
                        self._overhead_mode = "off"
                        self._overhead_active = False
                        self._overhead_resolution = None
                        self._overhead_fps = 0.0
                        restore_idle = True
                if restore_idle:
                    self._publish_overhead_jpeg(_render_idle_frame("OVERHEAD OFF", "Enable Overhead Webcam to preview"))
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

