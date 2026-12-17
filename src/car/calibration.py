"""YAML load/save helpers for Sim-to-Real physical RC car calibration (M4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.car.protocol import DEFAULT_BASE_PACKET_HEX, CarProtocolConfig
from src.core.models import ControlCommand


@dataclass(frozen=True)
class CarCalibration:
    """Complete per-car hardware protocol + Sim-to-Real scaling calibration."""

    protocol: CarProtocolConfig
    speed_scale: float = 0.70

    def scale_command(self, command: ControlCommand) -> ControlCommand:
        """Apply global speed_scale to an autonomous ControlCommand without changing core autonomy."""
        if command.speed <= 0.0:
            return command
        return ControlCommand(wheel=command.wheel, speed=command.speed * self.speed_scale)


def load_car_calibration(path: str | Path) -> CarCalibration:
    """Load CarCalibration from a YAML config file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    net = data.get("network", {})
    proto = data.get("protocol", {})
    steer = data.get("steering", {})
    throt = data.get("throttle", {})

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
        throttle_stop=int(throt.get("stop", 128)),
        throttle_min_forward=int(throt.get("min_forward", 134)),
        throttle_max_forward=int(throt.get("max_forward", 160)),
        invert_throttle=bool(throt.get("invert", False)),
        heartbeat_hz=float(proto.get("heartbeat_hz", 20.0)),
        stop_burst_count=int(proto.get("stop_burst_count", 3)),
    )
    speed_scale = max(0.1, min(1.5, float(throt.get("speed_scale", 0.70))))
    return CarCalibration(protocol=protocol, speed_scale=speed_scale)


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
            "invert": p.invert_throttle,
            "speed_scale": round(calibration.speed_scale, 3),
        },
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
