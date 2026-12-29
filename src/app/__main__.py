"""One-command launcher for the Unified Web Control Center GUI.

Usage:
    py -m src.app
    py -m src.app --port 8080 --no-browser
"""

from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser

import uvicorn

from src.app.engine import AppSessionManager
from src.app.server import create_app


def _detect_lan_ip() -> str | None:
    """Best-effort detection of the host's local WiFi/LAN IP for smartphone access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return str(sock.getsockname()[0])
    except OSError:
        return None
    finally:
        sock.close()


def _open_browser_delayed(url: str, delay_s: float = 0.8) -> None:
    time.sleep(delay_s)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Autonomous Race Unified Web Control Center.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (0.0.0.0 allows smartphone access over WiFi).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser window.")
    parser.add_argument("--keep-open", action="store_true", help="Keep server running after Gate 10 finishes.")
    args = parser.parse_args()

    local_url = f"http://127.0.0.1:{args.port}"
    lan_ip = _detect_lan_ip()

    print("=== Autonomous Race — Unified Web Control Center ===")
    print(f"  PC Browser : {local_url}")
    if lan_ip:
        print(f"  Smartphone : http://{lan_ip}:{args.port}")
    print("  Press Ctrl+C to stop safely.")

    if not args.no_browser:
        threading.Thread(target=_open_browser_delayed, args=(local_url,), daemon=True).start()

    server_holder: list[uvicorn.Server] = []

    def _on_gate_finish() -> None:
        if not args.keep_open and server_holder:
            print("[App] Gate 10 finished — shutting down server automatically.", flush=True)
            server_holder[0].should_exit = True

    manager = AppSessionManager(on_gate_race_finished=_on_gate_finish)
    app = create_app(manager)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    server = uvicorn.Server(config)
    server_holder.append(server)
    server.run()


if __name__ == "__main__":
    main()

