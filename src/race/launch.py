"""One-command launcher spawning all 3 independent OS processes for a 2-Car Gate Competition (M10).

Spawns:
  1. Process #1: `py -m src.race.sim_server`  (Shared 2-car world + /race spectator dashboard)
  2. Process #2: `py -m src.race.car_client --car-id 1 --race-mode`  (Independent Car 1 brain)
  3. Process #3: `py -m src.race.car_client --car-id 2 --race-mode`  (Independent Car 2 brain)

Usage:
    py -m src.race.launch
    py -m src.race.launch --seed 42 --difficulty hard --realism realistic --record
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
)


def _wait_for_server(url: str, timeout_s: float = 12.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.6) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch 3 independent OS processes for 2-Car Gate Competition.")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=SUPPORTED_DIFFICULTIES, default="standard")
    parser.add_argument("--floor", choices=SUPPORTED_FLOOR_THEMES, default="lab_tiles")
    parser.add_argument("--realism", choices=SUPPORTED_REALISM_PROFILES, default="realistic")
    parser.add_argument("--light", choices=SUPPORTED_TRAFFIC_LIGHT_MODES, default="auto")
    parser.add_argument("--car1-speed", type=float, default=52.0)
    parser.add_argument("--car2-speed", type=float, default=50.0)
    parser.add_argument("--no-rival-markers", action="store_true")
    parser.add_argument("--record", action="store_true", help="Save per-car recordings + race_summary.json.")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-auto-exit", action="store_true", help="Keep processes open after Gate 10 finish.")
    parser.add_argument("--finish-grace-s", type=float, default=15.0, help="Max seconds to wait for 2nd car after winner finishes.")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_url = f"http://127.0.0.1:{args.port}"
    summary_path = Path("recordings") / f"race_{ts}" / "race_summary.json"

    py_exe = sys.executable
    server_cmd = [
        py_exe, "-m", "src.race.sim_server",
        "--port", str(args.port),
        "--seed", str(args.seed),
        "--difficulty", args.difficulty,
        "--floor", args.floor,
        "--realism", args.realism,
        "--light", args.light,
        "--summary-out", str(summary_path),
    ]
    if args.no_rival_markers:
        server_cmd.append("--no-rival-markers")

    car_cmds = []
    for cid, spd in ((1, args.car1_speed), (2, args.car2_speed)):
        c = [
            py_exe, "-m", "src.race.car_client",
            "--car-id", str(cid),
            "--source", "sim",
            "--server", base_url,
            "--race-mode",
            "--speed-pct", str(spd),
        ]
        if args.record:
            c.extend(["--record-dir", str(Path("recordings") / f"race_{ts}" / f"car{cid}")])
        if args.no_auto_exit:
            c.append("--no-auto-exit")
        car_cmds.append(c)

    procs: list[subprocess.Popen] = []
    try:
        print(f"[Launcher] Starting Process #1 (Sim Server) on {base_url} ...", flush=True)
        procs.append(subprocess.Popen(server_cmd))
        if not _wait_for_server(f"{base_url}/api/race/status"):
            raise RuntimeError("Simulator server failed to become ready in time.")

        for idx, c_cmd in enumerate(car_cmds, start=2):
            print(f"[Launcher] Starting Process #{idx} (Car {idx - 1} Client) ...", flush=True)
            procs.append(subprocess.Popen(c_cmd))

        if not args.no_browser:
            webbrowser.open(f"{base_url}/race")

        print(f"[Launcher] All 3 processes running! Spectator view: {base_url}/race  (Press Ctrl+C to stop)", flush=True)
        srv_proc = procs[0]
        car_procs = procs[1:]
        first_finish_t: float | None = None

        while srv_proc.poll() is None:
            alive_cars = [p for p in car_procs if p.poll() is None]
            if not alive_cars:
                # Both cars crossed Gate 10 and exited cleanly!
                print("[Launcher] Both cars finished Gate 10 — flushing summary and closing automatically.", flush=True)
                time.sleep(1.2)
                break
            if len(alive_cars) < len(car_procs):
                if first_finish_t is None:
                    first_finish_t = time.perf_counter()
                elif (time.perf_counter() - first_finish_t) >= max(2.0, args.finish_grace_s):
                    print("[Launcher] Winner finished and grace window elapsed — closing automatically.", flush=True)
                    break
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[Launcher] Stopping all 3 processes...", flush=True)
    finally:
        # Ask sim_server to export final race_summary.json & shut down gracefully before terminating
        if procs and procs[0].poll() is None:
            try:
                req = urllib.request.Request(f"{base_url}/api/race/shutdown", method="POST", data=b"")
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except Exception:
                pass
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in reversed(procs):
            try:
                p.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
