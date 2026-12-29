#!/usr/bin/env python3
"""Zero-dependency Android Termux USB Pass-Through Relay for Physical Car #2 (M11.2).

Solves the identical-IP subnet conflict (both WiFi RC cars use 172.16.11.1) so ONE Windows PC
can control TWO physical RC cars simultaneously without routing hacks:
  - PC WiFi       -> Physical Car #1 (172.16.11.1)
  - Android WiFi  -> Physical Car #2 (172.16.11.1) + USB cable to PC (`adb forward`)

Two modes in one self-contained Python 3 stdlib script (runs on Android Termux & Windows PC):
  1. PHONE SIDE (Termux on Android connected to Car #2 WiFi):
       python android_car_relay.py phone --car-ip 172.16.11.1 --rtsp-listen 8554 --udp-bridge-listen 23460
  2. PC SIDE (after `adb forward tcp:8554 tcp:8554` & `adb forward tcp:23460 tcp:23460`):
       py tools/android_car_relay.py pc --udp-listen 23459 --tcp-bridge-port 23460
     Then launch Car #2 autonomous client against localhost:
       py -m src.race.car_client --car-id 2 --source real --car-ip 127.0.0.1 --rtsp-url rtsp://127.0.0.1:8554/live/ch00_1 --rtsp-transport tcp --udp-port 23459 --race-mode

Zero video decoding/re-encoding: raw byte pass-through adds only ~3-10 ms over USB!
"""

from __future__ import annotations

import argparse
import socket
import struct
import threading


def _pipe_tcp(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            chunk = src.recv(16384)
            if not chunk:
                break
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass


def run_tcp_forwarder(listen_host: str, listen_port: int, target_host: str, target_port: int, stop_event: threading.Event) -> None:
    """Raw low-latency TCP pass-through (used on phone to forward RTSP port 554 over adb forward)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((listen_host, listen_port))
    srv.listen(8)
    srv.settimeout(0.5)
    try:
        while not stop_event.is_set():
            try:
                client, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                upstream = socket.create_connection((target_host, target_port), timeout=4.0)
                upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                client.close()
                continue
            threading.Thread(target=_pipe_tcp, args=(client, upstream), daemon=True).start()
            threading.Thread(target=_pipe_tcp, args=(upstream, client), daemon=True).start()
    finally:
        srv.close()


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def run_phone_udp_bridge(listen_host: str, listen_port: int, car_ip: str, car_udp_port: int, stop_event: threading.Event) -> None:
    """Phone side: receives length-prefixed 16-byte drive packets over USB TCP and sends UDP to Car #2."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((listen_host, listen_port))
    srv.listen(4)
    srv.settimeout(0.5)
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def _handle(conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not stop_event.is_set():
                hdr = _recv_exact(conn, 2)
                if hdr is None:
                    break
                (length,) = struct.unpack("!H", hdr)
                if length == 0 or length > 2048:
                    break
                payload = _recv_exact(conn, length)
                if payload is None:
                    break
                udp_sock.sendto(payload, (car_ip, car_udp_port))
        except OSError:
            pass
        finally:
            conn.close()

    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=_handle, args=(conn,), daemon=True).start()
    finally:
        srv.close()
        udp_sock.close()


def run_pc_udp_to_tcp_bridge(udp_listen_port: int, tcp_host: str, tcp_port: int, stop_event: threading.Event) -> None:
    """PC side: listens for Car #2 UDP packets on localhost and forwards them over adb-forwarded TCP."""
    udp_srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_srv.bind(("127.0.0.1", udp_listen_port))
    udp_srv.settimeout(0.5)
    tcp_sock: socket.socket | None = None

    def _ensure_tcp() -> socket.socket | None:
        nonlocal tcp_sock
        if tcp_sock is not None:
            return tcp_sock
        try:
            s = socket.create_connection((tcp_host, tcp_port), timeout=1.5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            tcp_sock = s
            return tcp_sock
        except OSError:
            return None

    try:
        while not stop_event.is_set():
            try:
                data, _ = udp_srv.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            conn = _ensure_tcp()
            if conn is None:
                continue
            try:
                conn.sendall(struct.pack("!H", len(data)) + data)
            except OSError:
                try:
                    conn.close()
                except OSError:
                    pass
                tcp_sock = None
    finally:
        udp_srv.close()
        if tcp_sock is not None:
            tcp_sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Android USB pass-through relay for physical Car #2 (M11.2).")
    sub = parser.add_subparsers(dest="role", required=True)

    p_phone = sub.add_parser("phone", help="Run on Android Termux connected to Car #2 WiFi.")
    p_phone.add_argument("--car-ip", default="172.16.11.1")
    p_phone.add_argument("--car-rtsp-port", type=int, default=554)
    p_phone.add_argument("--car-udp-port", type=int, default=23458)
    p_phone.add_argument("--rtsp-listen", type=int, default=8554)
    p_phone.add_argument("--udp-bridge-listen", type=int, default=23460)

    p_pc = sub.add_parser("pc", help="Run on Windows PC after adb forward tcp:8554 & tcp:23460.")
    p_pc.add_argument("--udp-listen", type=int, default=23459)
    p_pc.add_argument("--tcp-bridge-host", default="127.0.0.1")
    p_pc.add_argument("--tcp-bridge-port", type=int, default=23460)

    args = parser.parse_args()
    stop = threading.Event()
    try:
        if args.role == "phone":
            print(f"[PhoneRelay] Forwarding RTSP :{args.rtsp_listen} -> {args.car_ip}:{args.car_rtsp_port}")
            print(f"[PhoneRelay] Forwarding UDP-over-TCP :{args.udp_bridge_listen} -> {args.car_ip}:{args.car_udp_port}")
            t1 = threading.Thread(
                target=run_tcp_forwarder,
                args=("127.0.0.1", args.rtsp_listen, args.car_ip, args.car_rtsp_port, stop),
                daemon=True,
            )
            t2 = threading.Thread(
                target=run_phone_udp_bridge,
                args=("127.0.0.1", args.udp_bridge_listen, args.car_ip, args.car_udp_port, stop),
                daemon=True,
            )
            t1.start()
            t2.start()
            while t1.is_alive() and t2.is_alive():
                t1.join(timeout=0.5)
        else:
            print(f"[PCRelay] Forwarding local UDP :{args.udp_listen} -> USB TCP {args.tcp_bridge_host}:{args.tcp_bridge_port}")
            run_pc_udp_to_tcp_bridge(args.udp_listen, args.tcp_bridge_host, args.tcp_bridge_port, stop)
    except KeyboardInterrupt:
        print("\n[Relay] Stopping...")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
