"""16-byte UDP drive packet protocol compatible with naomital/my-car-control WiFi FPV RC cars."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.models import WHEEL_CENTER, ControlCommand

DEFAULT_BASE_PACKET_HEX = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"


@dataclass(frozen=True)
class CarProtocolConfig:
    """Network endpoints, packet layout, and byte limits for the physical WiFi RC car."""

    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"

    base_packet_hex: str = DEFAULT_BASE_PACKET_HEX
    steering_offset: int = 9
    throttle_offset: int = 10
    checksum_offset: int = 14
    checksum_input_offsets: tuple[int, ...] = (9, 10, 11)

    # Steering byte range (0x80 = straight center; <0x80 left, >0x80 right by default)
    steering_center: int = 0x80
    steering_min: int = 0x40
    steering_max: int = 0xC0
    invert_steering: bool = False

    # Throttle byte range (0x80 = motor off; >0x80 forward, <0x80 reverse by default)
    throttle_stop: int = 0x80
    throttle_min_forward: int = 0x86  # Lowest byte that overcomes static forward deadzone
    throttle_max_forward: int = 0xA4  # Safe upper forward speed cap (tunable in M4.2)
    throttle_min_reverse: int = 0x7A  # Highest byte (<0x80) that overcomes static reverse deadzone
    throttle_max_reverse: int = 0x5C  # Generic 100% reverse byte (<0x80, tunable per car in M6)
    invert_throttle: bool = False

    heartbeat_hz: float = 20.0
    stop_burst_count: int = 3


def _clamp_byte(value: int, low: int = 0, high: int = 255) -> int:
    return max(low, min(high, int(value)))


def command_to_bytes(command: ControlCommand, cfg: CarProtocolConfig | None = None) -> tuple[int, int]:
    """Convert normalized ControlCommand(wheel: 0..100, speed: -100..100) into (steering_byte, throttle_byte)."""
    c = cfg or CarProtocolConfig()

    # Map wheel in [0, 100] -> [-1.0, +1.0] around WHEEL_CENTER (50.0)
    steer_norm = (command.wheel - WHEEL_CENTER) / 50.0
    if c.invert_steering:
        steer_norm = -steer_norm

    if steer_norm >= 0.0:
        steer_byte = int(round(c.steering_center + steer_norm * (c.steering_max - c.steering_center)))
    else:
        steer_byte = int(round(c.steering_center + steer_norm * (c.steering_center - c.steering_min)))
    steer_byte = _clamp_byte(steer_byte, min(c.steering_min, c.steering_max), max(c.steering_min, c.steering_max))

    # Map speed in [-100, 100]: |speed| <= 0.5 -> exact stop; >0 forward; <0 reverse
    if abs(command.speed) <= 0.5:
        throttle_byte = c.throttle_stop
    elif command.speed > 0.0:
        frac = command.speed / 100.0
        if not c.invert_throttle:
            raw_t = c.throttle_min_forward + frac * (c.throttle_max_forward - c.throttle_min_forward)
            throttle_byte = _clamp_byte(int(round(raw_t)), 0, 255)
        else:
            # Inverted firmware where lower bytes drive forward
            delta_min = c.throttle_min_forward - c.throttle_stop
            delta_max = c.throttle_max_forward - c.throttle_stop
            raw_t = c.throttle_stop - (delta_min + frac * (delta_max - delta_min))
            throttle_byte = _clamp_byte(int(round(raw_t)), 0, 255)
    else:
        frac = abs(command.speed) / 100.0
        if not c.invert_throttle:
            raw_t = c.throttle_min_reverse + frac * (c.throttle_max_reverse - c.throttle_min_reverse)
            throttle_byte = _clamp_byte(int(round(raw_t)), 0, 255)
        else:
            # Inverted firmware where higher bytes drive reverse
            delta_min = c.throttle_stop - c.throttle_min_reverse
            delta_max = c.throttle_stop - c.throttle_max_reverse
            raw_t = c.throttle_stop + (delta_min + frac * (delta_max - delta_min))
            throttle_byte = _clamp_byte(int(round(raw_t)), 0, 255)

    return steer_byte, throttle_byte


def build_udp_packet(steering_byte: int, throttle_byte: int, cfg: CarProtocolConfig | None = None) -> bytes:
    """Build a fresh 16-byte UDP control packet with updated steering, throttle, and XOR checksum."""
    c = cfg or CarProtocolConfig()
    packet = bytearray.fromhex(c.base_packet_hex)
    packet[c.steering_offset] = _clamp_byte(steering_byte)
    packet[c.throttle_offset] = _clamp_byte(throttle_byte)

    checksum = 0
    for offset in c.checksum_input_offsets:
        checksum ^= packet[offset]
    packet[c.checksum_offset] = checksum & 0xFF
    return bytes(packet)


def build_stop_packet(cfg: CarProtocolConfig | None = None) -> bytes:
    """Return the neutral-steering full-stop UDP packet."""
    c = cfg or CarProtocolConfig()
    return build_udp_packet(c.steering_center, c.throttle_stop, c)
