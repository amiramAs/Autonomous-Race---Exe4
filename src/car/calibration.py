"""YAML load/save helpers for Sim-to-Real physical RC car calibration (M4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.car.protocol import DEFAULT_BASE_PACKET_HEX, CarProtocolConfig
from src.core.models import WHEEL_CENTER, ControlCommand


@dataclass(frozen=True)
class CarCalibration:
    """Complete per-car hardware protocol + Sim-to-Real scaling calibration."""

    protocol: CarProtocolConfig
    speed_scale: float = 1.0
    weak_in_turns: bool = False
    wifi_ssid: str = ""

    def scale_command(self, command: ControlCommand, *, apply_turn_boost: bool = True) -> ControlCommand:
        """Apply per-car speed_scale and optional weak-in-turns drag boost for forward or reverse."""
        if abs(command.speed) <= 1e-6:
            return command
        sign = 1.0 if command.speed >= 0.0 else -1.0
        mag = abs(command.speed)
        if self.weak_in_turns and apply_turn_boost:
            # Compensate heavy front-wheel scrub friction / servo voltage sag on worn cars
            # so full-lock turns keep rolling (~55-60% instead of stalling at ~25%).
            steer_effort = min(1.0, abs(command.wheel - WHEEL_CENTER) / 50.0)
            mag = min(100.0, mag * (1.0 + 1.20 * steer_effort))
        scaled_mag = min(100.0, mag * self.speed_scale)
        return ControlCommand(wheel=command.wheel, speed=sign * scaled_mag)


def load_car_calibration(path: str | Path) -> CarCalibration:
    """Load CarCalibration from a YAML config file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    net = data.get("network", {})
    proto = data.get("protocol", {})
    steer = data.get("steering", {})
    throt = data.get("throttle", {})

    throttle_stop = int(throt.get("stop", 128))
    car_ip = str(net.get("car_ip", "172.16.11.1"))
    protocol = CarProtocolConfig(
        car_ip=car_ip,
        control_port=int(net.get("control_port", 23458)),
        rtsp_url=str(net.get("rtsp_url", f"rtsp://{car_ip}/live/ch00_1")),
        base_packet_hex=str(proto.get("base_packet_hex", DEFAULT_BASE_PACKET_HEX)),
        steering_offset=int(proto.get("steering_offset", 9)),
        throttle_offset=int(proto.get("throttle_offset", 10)),
        checksum_offset=int(proto.get("checksum_offset", 14)),
        checksum_input_offsets=tuple(int(x) for x in proto.get("checksum_input_offsets", [9, 10, 11])),
        steering_center=int(steer.get("center", 128)),
        steering_min=int(steer.get("min", 64)),
        steering_max=int(steer.get("max", 192)),
        invert_steering=bool(steer.get("invert", False)),
        throttle_stop=throttle_stop,
        throttle_min_forward=int(throt.get("min_forward", 134)),
        throttle_max_forward=int(throt.get("max_forward", 160)),
        throttle_min_reverse=int(throt.get("min_reverse", max(0, throttle_stop - 6))),
        throttle_max_reverse=int(throt.get("max_reverse", max(0, throttle_stop - 36))),
        invert_throttle=bool(throt.get("invert", False)),
        heartbeat_hz=float(proto.get("heartbeat_hz", 20.0)),
        stop_burst_count=int(proto.get("stop_burst_count", 3)),
    )
    speed_scale = max(0.1, min(1.5, float(throt.get("speed_scale", 1.0))))
    weak_in_turns = bool(throt.get("weak_in_turns", False))
    wifi_ssid = str(net.get("wifi_ssid") or "").strip()
    return CarCalibration(protocol=protocol, speed_scale=speed_scale, weak_in_turns=weak_in_turns, wifi_ssid=wifi_ssid)


def save_car_calibration(path: str | Path, calibration: CarCalibration) -> None:
    """Persist CarCalibration cleanly to a YAML file."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    p = calibration.protocol
    payload = {
        "network": {
            "car_ip": p.car_ip,
            "control_port": p.control_port,
            "rtsp_url": p.rtsp_url,
            "wifi_ssid": str(calibration.wifi_ssid or "").strip(),
        },
        "protocol": {
            "base_packet_hex": p.base_packet_hex,
            "steering_offset": p.steering_offset,
            "throttle_offset": p.throttle_offset,
            "checksum_offset": p.checksum_offset,
            "checksum_input_offsets": list(p.checksum_input_offsets),
            "heartbeat_hz": p.heartbeat_hz,
            "stop_burst_count": p.stop_burst_count,
        },
        "steering": {
            "center": p.steering_center,
            "min": p.steering_min,
            "max": p.steering_max,
            "invert": p.invert_steering,
        },
        "throttle": {
            "stop": p.throttle_stop,
            "min_forward": p.throttle_min_forward,
            "max_forward": p.throttle_max_forward,
            "min_reverse": p.throttle_min_reverse,
            "max_reverse": p.throttle_max_reverse,
            "invert": p.invert_throttle,
            "speed_scale": round(calibration.speed_scale, 3),
            "weak_in_turns": bool(calibration.weak_in_turns),
        },
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
