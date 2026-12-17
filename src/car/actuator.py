"""UDP heartbeat CarActuator for the physical WiFi FPV RC car (FR-CAR-02, FR-CAR-03)."""

from __future__ import annotations

import socket
import threading
import time

from src.car.protocol import CarProtocolConfig, build_stop_packet, build_udp_packet, command_to_bytes
from src.core.interfaces import CarActuator
from src.core.models import ControlCommand


class WifiCarActuator(CarActuator):
    """Transmits normalized ControlCommands over UDP with a ~20Hz background heartbeat and fail-safe stop."""

    def __init__(self, config: CarProtocolConfig | None = None, dry_run: bool = False) -> None:
        self.config = config or CarProtocolConfig()
        self.dry_run = dry_run

        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._hb_thread: threading.Thread | None = None

        self._latest_command: ControlCommand = ControlCommand.stop()
        self._latest_packet: bytes = build_stop_packet(self.config)
        self.packets_sent: int = 0
        self._connected: bool = False

    @property
    def target_address(self) -> tuple[str, int]:
        return (self.config.car_ip, self.config.control_port)

    @property
    def latest_command(self) -> ControlCommand:
        with self._lock:
            return self._latest_command

    def _transmit(self, packet: bytes) -> None:
        if self.dry_run:
            self.packets_sent += 1
            return
        sock = self._sock
        if sock is None:
            return
        try:
            sock.sendto(packet, self.target_address)
            self.packets_sent += 1
        except OSError:
            # Transient UDP send errors must not crash the control loop
            pass

    def _heartbeat_loop(self) -> None:
        period = 1.0 / max(1.0, self.config.heartbeat_hz)
        while not self._stop_event.wait(period):
            with self._lock:
                pkt = self._latest_packet
            self._transmit(pkt)

    def connect(self) -> None:
        """Open UDP socket, send initial neutral stop packet, and start ~20Hz heartbeat thread."""
        if self._connected:
            return
        if not self.dry_run:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stop_event.clear()
        with self._lock:
            self._latest_command = ControlCommand.stop()
            self._latest_packet = build_stop_packet(self.config)
        self._transmit(self._latest_packet)
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="car-udp-heartbeat", daemon=True)
        self._hb_thread.start()
        self._connected = True

    def send(self, command: ControlCommand) -> None:
        """Update target command and immediately fire a UDP packet (heartbeat keeps refreshing it)."""
        if not self._connected:
            raise RuntimeError("WifiCarActuator must be connected before calling send().")
        steer_b, throttle_b = command_to_bytes(command, self.config)
        pkt = build_udp_packet(steer_b, throttle_b, self.config)
        with self._lock:
            self._latest_command = command
            self._latest_packet = pkt
        self._transmit(pkt)

    def stop(self) -> None:
        """Immediately center steering, cut throttle to 0%, and transmit a fail-safe stop burst."""
        stop_cmd = ControlCommand.stop()
        stop_pkt = build_stop_packet(self.config)
        with self._lock:
            self._latest_command = stop_cmd
            self._latest_packet = stop_pkt
        for i in range(max(1, self.config.stop_burst_count)):
            self._transmit(stop_pkt)
            if i + 1 < self.config.stop_burst_count:
                time.sleep(0.01)

    def close(self) -> None:
        """Stop heartbeat thread, send final fail-safe stop burst, and close UDP socket."""
        if not self._connected and self._sock is None:
            return
        self._stop_event.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=0.5)
        self._hb_thread = None

        # Always fire a final neutral stop burst before closing the socket
        self.stop()

        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
        self._connected = False
