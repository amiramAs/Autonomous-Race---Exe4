"""Independent Autonomous Car Client Process (Process #2 / #3) for 2-Car Competition (M10.2, M11.2).

Completely decoupled from any rival car process — receives ONLY its own camera frames and sends
ONLY its own drive commands:
  - `--source sim`  : connects to `sim_server.py` (`/api/car/{car_id}/*`)
  - `--source real` : connects directly to a physical WiFi RC car (or Android USB relay on 127.0.0.1!)

Usage (Simulator - 2 separate terminals):
    py -m src.race.car_client --car-id 1 --source sim --server http://127.0.0.1:8090 --race-mode
    py -m src.race.car_client --car-id 2 --source sim --server http://127.0.0.1:8090 --race-mode --speed-pct 50

Usage (Physical Car #1 on WiFi + Car #2 via Android USB Relay):
    py -m src.race.car_client --car-id 1 --source real --car-ip 172.16.11.1 --udp-port 23458 --race-mode
    py -m src.race.car_client --car-id 2 --source real --car-ip 127.0.0.1 --rtsp-url rtsp://127.0.0.1:8554/live/ch00_1 --udp-port 23459 --race-mode
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import http.client
import json
from pathlib import Path
import time
from urllib.parse import urlparse

import cv2
import numpy as np

from src.autonomy.gate_controller import GateControllerConfig, GateNavigationController
from src.autonomy.gate_mapper import GateArenaMapper
from src.autonomy.gate_perception import GatePerception
from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration
from src.car.protocol import CarProtocolConfig
from src.car.video_source import RtspVideoSource
from src.core.models import ControlCommand, Frame
from src.telemetry.gate_overlay import GateOverlayRenderer
from src.telemetry.recorder import RaceRecorder


class SimServerCarLink:
    """Persistent keep-alive HTTP link connecting one car process exclusively to its own car_id on sim_server."""

    def __init__(self, server_url: str, car_id: int, *, timeout_s: float = 1.5) -> None:
        parsed = urlparse(server_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.car_id = int(car_id)
        self.timeout_s = float(timeout_s)
        self._conn: http.client.HTTPConnection | None = None
        self._last_frame_id = -1

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def read_frame(self) -> Frame | None:
        path = f"/api/car/{self.car_id}/frame.jpg"
        try:
            conn = self._get_conn()
            conn.request("GET", path, headers={"Connection": "keep-alive"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status != 200 or not data:
                return None
            if resp.getheader("X-Race-Stopped", "0") == "1":
                return None
            fid = int(resp.getheader("X-Frame-Id", "0"))
            ts = float(resp.getheader("X-Timestamp", str(time.perf_counter())))
            fps = float(resp.getheader("X-Fps", "25.0"))
        except Exception:
            self._reset_conn()
            return None

        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        self._last_frame_id = fid
        return Frame(image=img, frame_id=fid, timestamp=ts, fps=fps)

    def send_command(self, cmd: ControlCommand) -> None:
        path = f"/api/car/{self.car_id}/cmd"
        body = json.dumps({"wheel": cmd.wheel, "speed": cmd.speed}).encode("utf-8")
        try:
            conn = self._get_conn()
            conn.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            resp.read()
        except Exception:
            self._reset_conn()

    def upload_overlay(self, img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if not ok:
            return
        path = f"/api/car/{self.car_id}/overlay"
        try:
            conn = self._get_conn()
            conn.request(
                "POST",
                path,
                body=buf.tobytes(),
                headers={"Content-Type": "image/jpeg", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            resp.read()
        except Exception:
            self._reset_conn()


def run_sim_car_client(
    *,
    car_id: int,
    server_url: str = "http://127.0.0.1:8090",
    race_mode: bool = True,
    cruise_speed_pct: float = 52.0,
    record_dir: str | Path | None = None,
    max_duration_s: float | None = None,
    show_window: bool = False,
    auto_exit_on_finish: bool = False,
    finish_hold_s: float = 1.2,
) -> None:
    """Run one completely independent autonomous car client against sim_server."""
    link = SimServerCarLink(server_url, car_id)
    perception = GatePerception()
    mapper = GateArenaMapper(delay_steps=6)
    ctrl_cfg = GateControllerConfig(
        gate_count=perception.spec.gate_count,
        wait_for_traffic_light=True,
        race_mode=race_mode,
        car_id=car_id,
        race_cruise_speed_pct=float(cruise_speed_pct),
    )
    controller = GateNavigationController(ctrl_cfg)
    overlay = GateOverlayRenderer(gate_count=perception.spec.gate_count)

    recorder: RaceRecorder | None = None
    if record_dir is not None:
        recorder = RaceRecorder(record_dir, fps=25.0)
        recorder.open()
        recorder.set_gates_mapper(mapper)

    print(f"[Car {car_id}] Connected to {server_url} (race_mode={race_mode}, speed={cruise_speed_pct:.0f}%)", flush=True)
    t_start = time.perf_counter()
    last_fid = -1
    last_ts: float | None = None
    ema_fps = 25.0
    finished_wall_t: float | None = None

    try:
        while True:
            if max_duration_s is not None and (time.perf_counter() - t_start) >= max_duration_s:
                break

            t0 = time.perf_counter()
            frame = link.read_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            # Detect simulator reset (frame_id jumped backward) and reset client autonomy cleanly!
            if last_fid >= 0 and frame.frame_id < last_fid:
                perception.reset()
                mapper.reset()
                controller.reset()
                overlay.reset()
                last_ts = None
                finished_wall_t = None
            if frame.frame_id == last_fid:
                time.sleep(0.008)
                continue
            last_fid = frame.frame_id

            dt = max(0.01, min(0.15, (frame.timestamp - last_ts) if last_ts is not None else (1.0 / max(frame.fps, 1.0))))
            last_ts = frame.timestamp

            p_state = perception.process(frame, target_gate=controller._target_gate, detect_rival=race_mode)
            map_snap = mapper.update(p_state)
            decision = controller.compute(p_state, mapper, dt)
            cmd = decision.command
            link.send_command(cmd)
            controller.notify_executed_command(cmd, dt)
            mapper.predict_odometry(cmd, dt)

            proc_s = max(time.perf_counter() - t0, 1e-6)
            ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

            ovl_img = overlay.render(
                frame,
                p_state,
                cmd,
                map_snapshot=map_snap,
                decision=decision,
                measured_fps=ema_fps,
                mode=f"CAR {car_id} RACE" if race_mode else f"CAR {car_id}",
                elapsed_time=frame.timestamp,
            )
            link.upload_overlay(ovl_img)

            if recorder is not None:
                recorder.record(frame, ovl_img, cmd)

            if show_window:
                cv2.imshow(f"Car {car_id} FPV", ovl_img)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            if auto_exit_on_finish and decision.mode == "FINISH":
                if finished_wall_t is None:
                    finished_wall_t = time.perf_counter()
                elif (time.perf_counter() - finished_wall_t) >= max(0.0, finish_hold_s):
                    print(
                        f"[Car {car_id}] Finished all {perception.spec.gate_count} gates (t={frame.timestamp:.2f}s) — exiting.",
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        pass
    finally:
        link.send_command(ControlCommand.stop())
        if recorder is not None:
            recorder.close()
        if show_window:
            cv2.destroyAllWindows()


def run_real_car_client(
    *,
    car_id: int,
    car_config_path: str | Path = "configs/car_calibration.yaml",
    car_ip: str | None = None,
    udp_port: int | None = None,
    rtsp_url: str | None = None,
    rtsp_transport: str = "udp",
    race_mode: bool = True,
    cruise_speed_pct: float = 48.0,
    dry_run: bool = False,
    record_dir: str | Path | None = None,
    show_window: bool = True,
    auto_exit_on_finish: bool = False,
    finish_hold_s: float = 1.2,
) -> None:
    """Run one independent autonomous car client against a physical WiFi RC car (or Android USB relay)."""
    cfg_path = Path(car_config_path)
    cal = load_car_calibration(cfg_path) if cfg_path.exists() else CarCalibration(protocol=CarProtocolConfig())
    proto = cal.protocol
    if car_ip:
        proto = replace(proto, car_ip=car_ip)
    if udp_port is not None:
        proto = replace(proto, control_port=int(udp_port))
    if rtsp_url:
        proto = replace(proto, rtsp_url=rtsp_url)
    elif car_ip:
        proto = replace(proto, rtsp_url=f"rtsp://{car_ip}/live/ch00_1")
    cal = replace(cal, protocol=proto)

    source = RtspVideoSource(rtsp_url=proto.rtsp_url, rtsp_transport=rtsp_transport)
    actuator = WifiCarActuator(proto, dry_run=dry_run)
    perception = GatePerception()
    mapper = GateArenaMapper(
        delay_steps=6,
        odom_steer_deadband=0.05,
        odom_steer_expo=1.10,
        odom_yaw_scale=0.90,
    )
    controller = GateNavigationController(
        GateControllerConfig(
            gate_count=perception.spec.gate_count,
            wait_for_traffic_light=True,
            no_anchor_release_s=None if race_mode else 2.0,
            race_mode=race_mode,
            car_id=car_id,
            race_cruise_speed_pct=float(cruise_speed_pct),
        )
    )
    overlay = GateOverlayRenderer(gate_count=perception.spec.gate_count)

    recorder: RaceRecorder | None = None
    if record_dir is not None:
        recorder = RaceRecorder(record_dir, fps=25.0)
        recorder.open()
        recorder.set_gates_mapper(mapper)

    print(
        f"[Real Car {car_id}] RTSP={proto.rtsp_url} | UDP={proto.car_ip}:{proto.control_port} "
        f"| race_mode={race_mode} | dry_run={dry_run}"
    )
    try:
        with source, actuator:
            ema_fps = source.fps if source.fps > 0 else 25.0
            last_t: float | None = None
            t0_run: float | None = None
            finished_wall_t: float | None = None
            while True:
                t0 = time.perf_counter()
                frame = source.read()
                if frame is None:
                    break
                now = time.perf_counter()
                dt = max(0.01, min(0.20, (now - last_t) if last_t is not None else (1.0 / max(source.fps, 1.0))))
                last_t = now
                if t0_run is None:
                    t0_run = frame.timestamp
                elapsed = max(0.0, frame.timestamp - t0_run)

                p_state = perception.process(frame, target_gate=controller._target_gate, detect_rival=race_mode)
                map_snap = mapper.update(p_state)
                controller.set_effective_speed_scale(cal.speed_scale)
                decision = controller.compute(p_state, mapper, dt)
                unboosted_cmd = cal.scale_command(decision.command, apply_turn_boost=False)
                scaled_cmd = cal.scale_command(decision.command, apply_turn_boost=True)
                if (
                    decision.mode in ("SEARCH_REVERSE", "STUCK_RECOVERY")
                    and scaled_cmd.speed < 0.0
                    and abs(scaled_cmd.wheel - WHEEL_CENTER) >= 25.0
                ):
                    min_rev = float(controller.config.min_reverse_turn_speed_pct)
                    if abs(scaled_cmd.speed) < min_rev:
                        scaled_cmd = ControlCommand(wheel=scaled_cmd.wheel, speed=-min_rev)
                actuator.send(scaled_cmd)
                controller.notify_executed_command(unboosted_cmd, dt)
                mapper.predict_odometry(unboosted_cmd, dt)

                proc_s = max(time.perf_counter() - t0, 1e-6)
                ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                ovl_img = overlay.render(
                    frame,
                    p_state,
                    scaled_cmd,
                    map_snapshot=map_snap,
                    decision=decision,
                    measured_fps=ema_fps,
                    mode=f"REAL CAR {car_id} RACE" if race_mode else f"REAL CAR {car_id}",
                    elapsed_time=elapsed,
                )
                if recorder is not None:
                    recorder.record(frame, ovl_img, scaled_cmd)
                if show_window:
                    cv2.imshow(f"Real Car {car_id} FPV", ovl_img)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

                if auto_exit_on_finish and decision.mode == "FINISH":
                    if finished_wall_t is None:
                        finished_wall_t = time.perf_counter()
                    elif (time.perf_counter() - finished_wall_t) >= max(0.0, finish_hold_s):
                        print(
                            f"[Real Car {car_id}] Finished all {perception.spec.gate_count} gates (t={elapsed:.2f}s) — exiting.",
                            flush=True,
                        )
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()
        if show_window:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Autonomous Car Client Process (M10.2 / M11.2).")
    parser.add_argument("--car-id", type=int, choices=[1, 2], default=1)
    parser.add_argument("--source", choices=["sim", "real"], default="sim")
    parser.add_argument("--server", default="http://127.0.0.1:8090", help="Sim Server URL when --source sim.")
    parser.add_argument("--car-config", default="configs/car_calibration.yaml", help="YAML preset when --source real.")
    parser.add_argument("--car-ip", default=None, help="Override UDP/RTSP car IP (e.g. 127.0.0.1 for Android USB relay).")
    parser.add_argument("--udp-port", type=int, default=None, help="Override UDP control port (e.g. 23459 for relay).")
    parser.add_argument("--rtsp-url", default=None, help="Override RTSP stream URL (e.g. rtsp://127.0.0.1:8554/live/ch00_1).")
    parser.add_argument("--rtsp-transport", choices=["udp", "tcp"], default="udp")
    parser.add_argument("--race-mode", action="store_true", help="Enable competitive overtaking & asymmetric stuck recovery.")
    parser.add_argument("--speed-pct", type=float, default=52.0, help="Target cruise speed % in race mode.")
    parser.add_argument("--dry-run", action="store_true", help="Real car dry-run (no UDP packets sent).")
    parser.add_argument("--record", action="store_true", help="Save original.mp4, overlay.mp4, commands.csv, gates_map.csv.")
    parser.add_argument("--record-dir", default=None, help="Custom recording output directory.")
    parser.add_argument("--show", action="store_true", help="Open local OpenCV preview window.")
    parser.add_argument("--exit-on-finish", action="store_true", help="Exit client process after finishing Gate 10.")
    args = parser.parse_args()

    rec_dir: Path | None = None
    if args.record or args.record_dir:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rec_dir = Path(args.record_dir) if args.record_dir else Path("recordings") / f"race_{ts}_car{args.car_id}"

    if args.source == "sim":
        run_sim_car_client(
            car_id=args.car_id,
            server_url=args.server,
            race_mode=args.race_mode,
            cruise_speed_pct=args.speed_pct,
            record_dir=rec_dir,
            show_window=args.show,
            auto_exit_on_finish=args.exit_on_finish,
        )
    else:
        run_real_car_client(
            car_id=args.car_id,
            car_config_path=args.car_config,
            car_ip=args.car_ip,
            udp_port=args.udp_port,
            rtsp_url=args.rtsp_url,
            rtsp_transport=args.rtsp_transport,
            race_mode=args.race_mode,
            cruise_speed_pct=args.speed_pct,
            dry_run=args.dry_run,
            record_dir=rec_dir,
            show_window=args.show,
            auto_exit_on_finish=args.exit_on_finish,
        )


if __name__ == "__main__":
    main()
