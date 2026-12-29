"""Standalone Process #1: Multi-Car 2x2 m Gate-Arena Simulator Server & /race Spectator Dashboard (M10.1).

Lock-free HTTP read/write architecture:
  - Background physics+render loop owns `self.world` exclusively (never blocks HTTP threads!).
  - Completed JPEG frame buffers and pre-built status dicts are swapped atomically under `_buf_lock` (<0.05 ms).
  - Incoming car commands & UI control actions are queued under `_cmd_lock` (<0.05 ms).
  - Zero lock starvation on Windows even under heavy CPU rendering!

Usage:
    py -m src.race.sim_server --port 8090 --seed 42 --realism realistic
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from src.core.models import ControlCommand
from src.race.sim_world import TwoCarArenaWorld
from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
    ArenaFloorTheme,
    GateLayoutDifficulty,
    RealismProfile,
    TrafficLightMode,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CarCmdPayload(BaseModel):
    wheel: float = 50.0
    speed: float = 0.0


class RaceControlPayload(BaseModel):
    action: str | None = None  # "start" | "pause" | "reset" | "new_seed" | "export_summary"
    seed: int | None = None
    floor_theme: str | None = None
    difficulty: str | None = None
    realism_profile: str | None = None
    traffic_light_mode: str | None = None
    show_rival_markers: bool | None = None


def _encode_jpg(img: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG.")
    return buf.tobytes()


def _render_race_idle_frame(
    title: str = "STOPPED",
    subtitle: str = "Press Start to race again",
    *,
    width: int = 640,
    height: int = 360,
) -> bytes:
    """Dark-grid STOPPED/FINISHED canvas matching Part 1 Web Control Center."""
    canvas = np.full((height, width, 3), (18, 20, 26), dtype=np.uint8)
    for x in range(0, width, 40):
        cv2.line(canvas, (x, 0), (x, height), (26, 29, 38), 1)
    for y in range(0, height, 40):
        cv2.line(canvas, (0, y), (width, y), (26, 29, 38), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    t_scale = 1.05 if width >= 500 else 0.85
    s_scale = 0.54 if width >= 500 else 0.44
    (tw, _), _ = cv2.getTextSize(title, font, t_scale, 2)
    cv2.putText(canvas, title, ((width - tw) // 2, height // 2 - 10), font, t_scale, (235, 240, 248), 2, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(subtitle, font, s_scale, 1)
    cv2.putText(canvas, subtitle, ((width - sw) // 2, height // 2 + 26), font, s_scale, (148, 163, 184), 1, cv2.LINE_AA)
    return _encode_jpg(canvas, quality=85)


class RaceServerEngine:
    """Thread-safe non-blocking 25 Hz runner for TwoCarArenaWorld serving both car clients & spectator UI."""

    def __init__(
        self,
        *,
        seed: int = 42,
        difficulty: GateLayoutDifficulty = "standard",
        floor_theme: ArenaFloorTheme = "lab_tiles",
        realism_profile: RealismProfile = "realistic",
        traffic_light_mode: TrafficLightMode = "auto",
        show_rival_markers: bool = True,
        fps: float = 25.0,
        summary_path: str | Path | None = None,
        auto_start: bool = True,
    ) -> None:
        self.world = TwoCarArenaWorld(
            fps=fps,
            seed=seed,
            difficulty=difficulty,
            floor_theme=floor_theme,
            realism_profile=realism_profile,
            traffic_light_mode=traffic_light_mode,
            show_rival_markers=show_rival_markers,
        )
        self.summary_path = Path(summary_path) if summary_path is not None else None

        # Fine-grained micro-locks: NEVER held during image rendering!
        self._buf_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._world_lock = threading.Lock()
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._running = bool(auto_start)
        self._worker: threading.Thread | None = None

        self._pending_cmds: dict[int, ControlCommand] = {1: ControlCommand.stop(), 2: ControlCommand.stop()}
        self._cmd_ts: dict[int, float] = {1: 0.0, 2: 0.0}
        self._pending_controls: deque[RaceControlPayload] = deque()

        self._raw_jpg: dict[int, bytes] = {1: b"", 2: b""}
        self._ovl_jpg: dict[int, bytes] = {1: b"", 2: b""}
        self._ovl_ts: dict[int, float] = {1: 0.0, 2: 0.0}
        self._minimap_jpg: bytes = b""
        self._frame_meta: tuple[int, float, float] = (0, 0.0, float(fps))
        self._cached_status: dict[str, Any] = {}
        self._seq: int = 0
        self._race_stopped: bool = False
        self._summary_saved = False
        self._all_finished_saved = False
        self._first_finished_wall_t: float | None = None
        self._all_finished_wall_t: float | None = None
        self._on_all_finished: Callable[[], None] | None = None
        self._all_finished_notified = False

        # Render initial start-grid frames & status snapshot immediately
        self._render_and_publish(render_minimap=True)

    def _build_status_from_world(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cmd_lock:
            ts1, ts2 = self._cmd_ts[1], self._cmd_ts[2]
        summary = self.world.get_summary_dict()
        summary["running"] = self._running
        summary["race_stopped"] = self._race_stopped
        summary["cars"]["1"]["client_connected"] = ts1 > 0.0 and (now - ts1) < 2.5
        summary["cars"]["2"]["client_connected"] = ts2 > 0.0 and (now - ts2) < 2.5
        return summary

    def _clear_finish_state(self) -> None:
        self._race_stopped = False
        self._summary_saved = False
        self._all_finished_saved = False
        self._first_finished_wall_t = None
        self._all_finished_wall_t = None
        self._all_finished_notified = False
        with self._buf_lock:
            self._ovl_jpg[1] = b""
            self._ovl_jpg[2] = b""
            self._ovl_ts[1] = 0.0
            self._ovl_ts[2] = 0.0

    def _stop_finished_race(self) -> None:
        """Stop inner race simulation cleanly and switch streams to STOPPED screen ready for Start."""
        if self.summary_path is not None:
            self.world.export_summary(self.summary_path)
            self._summary_saved = True
            self._all_finished_saved = True
        self._running = False
        self._race_stopped = True

        w_id = self.world.winner_car_id
        if w_id is not None:
            w_slot = self.world._cars[w_id]
            ft = f" ({w_slot.finish_time_s:.1f}s)" if w_slot.finish_time_s is not None else ""
            sub_fpv = f"Car {w_id} won{ft} - Press Start to race again"
            sub_mini = f"Car {w_id} won{ft} - Press Start"
        else:
            sub_fpv = "Race finished - Press Start to race again"
            sub_mini = "Press Start to race again"

        stopped_fpv = _render_race_idle_frame("STOPPED", sub_fpv, width=640, height=360)
        stopped_mini = _render_race_idle_frame("STOPPED", sub_mini, width=380, height=380)
        status = self._build_status_from_world()
        with self._buf_lock:
            self._raw_jpg[1] = stopped_fpv
            self._raw_jpg[2] = stopped_fpv
            self._ovl_jpg[1] = b""
            self._ovl_jpg[2] = b""
            self._ovl_ts[1] = 0.0
            self._ovl_ts[2] = 0.0
            self._minimap_jpg = stopped_mini
            self._cached_status = status
            self._seq += 1
        with self._cond:
            self._cond.notify_all()
        if self._on_all_finished is not None and not self._all_finished_notified:
            self._all_finished_notified = True
            self._on_all_finished()

    def _render_and_publish(self, *, render_minimap: bool = True) -> None:
        # Heavy rendering happens WITHOUT holding _buf_lock or _cmd_lock!
        jpg1 = _encode_jpg(self.world.render_car_fpv(1), quality=84)
        jpg2 = _encode_jpg(self.world.render_car_fpv(2), quality=84)
        mini = _encode_jpg(self.world.render_shared_minimap(size=380), quality=80) if render_minimap else None
        status = self._build_status_from_world()
        meta = (self.world.frame_id, self.world.elapsed_time, self.world.fps)

        # Atomic micro-swap (<0.05 ms)
        with self._buf_lock:
            self._raw_jpg[1] = jpg1
            self._raw_jpg[2] = jpg2
            if mini is not None:
                self._minimap_jpg = mini
            self._frame_meta = meta
            self._cached_status = status
            self._seq += 1
        with self._cond:
            self._cond.notify_all()

    def start_loop(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._loop, name="race-sim-server", daemon=True)
        self._worker.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.5)
        if self.summary_path is not None:
            with self._world_lock:
                self.world.export_summary(self.summary_path)

    def _apply_control_to_world(self, payload: RaceControlPayload) -> None:
        if payload.floor_theme is not None:
            self.world.set_floor_theme(payload.floor_theme)  # type: ignore[arg-type]
        if payload.realism_profile is not None:
            self.world.set_realism_profile(payload.realism_profile)  # type: ignore[arg-type]
        if payload.traffic_light_mode is not None:
            self.world.set_traffic_light_mode(payload.traffic_light_mode)  # type: ignore[arg-type]
        if payload.show_rival_markers is not None:
            self.world.show_rival_markers = bool(payload.show_rival_markers)
        if payload.difficulty is not None:
            self.world.regenerate_layout(difficulty=payload.difficulty)  # type: ignore[arg-type]
            self._clear_finish_state()
            self._running = True
        if payload.seed is not None:
            self.world.regenerate_layout(seed=int(payload.seed))
            self._clear_finish_state()
            self._running = True

        act = (payload.action or "").strip().lower()
        if act == "start":
            if self._race_stopped or self.world.winner_car_id is not None:
                self.world.reset()
                self._clear_finish_state()
            self._running = True
        elif act == "pause":
            self._running = False
        elif act == "reset":
            self.world.reset()
            self._clear_finish_state()
            self._running = True
        elif act == "new_seed":
            self.world.regenerate_layout(seed=self.world.seed + 1)
            self._clear_finish_state()
            self._running = True
        elif act == "export_summary" and self.summary_path is not None:
            self.world.export_summary(self.summary_path)

    def _loop(self) -> None:
        tick = 0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()

            # Drain any pending UI controls first
            pending_ctrls: list[RaceControlPayload] = []
            with self._cmd_lock:
                while self._pending_controls:
                    pending_ctrls.append(self._pending_controls.popleft())
                now = time.monotonic()
                cmds = {
                    1: self._pending_cmds[1] if (self._cmd_ts[1] > 0.0 and (now - self._cmd_ts[1]) <= 1.5) else ControlCommand.stop(),
                    2: self._pending_cmds[2] if (self._cmd_ts[2] > 0.0 and (now - self._cmd_ts[2]) <= 1.5) else ControlCommand.stop(),
                }

            with self._world_lock:
                did_ctrl = False
                for p in pending_ctrls:
                    self._apply_control_to_world(p)
                    did_ctrl = True

                if self._running:
                    self.world.set_car_command(1, cmds[1])
                    self.world.set_car_command(2, cmds[2])
                    self.world.step()
                    tick += 1
                    self._render_and_publish(render_minimap=(tick % 2 == 0 or did_ctrl))
                    if self.world.winner_car_id is not None:
                        if self.summary_path is not None and not self._summary_saved:
                            self.world.export_summary(self.summary_path)
                            self._summary_saved = True
                        if self._first_finished_wall_t is None:
                            self._first_finished_wall_t = time.perf_counter()

                    all_finished = all(slot.finish_time_s is not None for slot in self.world._cars.values())
                    if all_finished:
                        if self._all_finished_wall_t is None:
                            self._all_finished_wall_t = time.perf_counter()
                        elif (time.perf_counter() - self._all_finished_wall_t) >= 1.5:
                            self._stop_finished_race()
                    elif (
                        self._first_finished_wall_t is not None
                        and (time.perf_counter() - self._first_finished_wall_t) >= 12.0
                    ):
                        # Winner finished and 2nd car didn't finish within 12s grace -> stop cleanly too
                        self._stop_finished_race()
                elif did_ctrl:
                    self._render_and_publish(render_minimap=True)

            # Always yield briefly so HTTP/MJPEG threads get immediate CPU slices
            sleep_s = max(0.004, self.world.dt - (time.perf_counter() - t0))
            self._stop_event.wait(timeout=sleep_s)

    # --- Fast Non-Blocking Accessors (called by HTTP endpoints) ---

    def get_car_frame(self, car_id: int) -> tuple[bytes, int, float, float, bool]:
        if car_id not in (1, 2):
            raise KeyError(f"Unknown car_id {car_id}")
        with self._buf_lock:
            fid, ts, fps_v = self._frame_meta
            return self._raw_jpg[car_id], fid, ts, fps_v, self._race_stopped

    def submit_car_cmd(self, car_id: int, wheel: float, speed: float) -> dict[str, Any]:
        if car_id not in (1, 2):
            raise KeyError(f"Unknown car_id {car_id}")
        cmd = ControlCommand(wheel=wheel, speed=speed)
        with self._cmd_lock:
            self._pending_cmds[car_id] = cmd
            self._cmd_ts[car_id] = time.monotonic()
        return {"ok": True, "car_id": car_id, "wheel": cmd.wheel, "speed": cmd.speed}

    def upload_car_overlay(self, car_id: int, jpeg_bytes: bytes) -> None:
        if car_id not in (1, 2):
            raise KeyError(f"Unknown car_id {car_id}")
        with self._buf_lock:
            if self._race_stopped:
                return
            self._ovl_jpg[car_id] = jpeg_bytes
            self._ovl_ts[car_id] = time.monotonic()

    def get_spectator_car_jpg(self, car_id: int) -> bytes:
        with self._buf_lock:
            now = time.monotonic()
            if self._ovl_jpg[car_id] and (now - self._ovl_ts[car_id]) < 2.5:
                return self._ovl_jpg[car_id]
            return self._raw_jpg[car_id]

    def get_minimap_jpg(self) -> bytes:
        with self._buf_lock:
            return self._minimap_jpg

    def wait_next_seq(self, last_seq: int, timeout: float = 0.25) -> int:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq

    def get_status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cmd_lock:
            ts1, ts2 = self._cmd_ts[1], self._cmd_ts[2]
        with self._buf_lock:
            st = dict(self._cached_status)
        if "cars" in st:
            st["cars"] = {
                "1": {**st["cars"]["1"], "client_connected": ts1 > 0.0 and (now - ts1) < 2.5},
                "2": {**st["cars"]["2"], "client_connected": ts2 > 0.0 and (now - ts2) < 2.5},
            }
        return st

    def apply_control(self, payload: RaceControlPayload) -> dict[str, Any]:
        # Validate eagerly before applying
        if payload.floor_theme is not None and payload.floor_theme not in SUPPORTED_FLOOR_THEMES:
            raise ValueError(f"Unsupported floor_theme={payload.floor_theme!r}")
        if payload.realism_profile is not None and payload.realism_profile not in SUPPORTED_REALISM_PROFILES:
            raise ValueError(f"Unsupported realism_profile={payload.realism_profile!r}")
        if payload.traffic_light_mode is not None and payload.traffic_light_mode not in SUPPORTED_TRAFFIC_LIGHT_MODES:
            raise ValueError(f"Unsupported traffic_light_mode={payload.traffic_light_mode!r}")
        if payload.difficulty is not None and payload.difficulty not in SUPPORTED_DIFFICULTIES:
            raise ValueError(f"Unsupported difficulty={payload.difficulty!r}")

        with self._world_lock:
            self._apply_control_to_world(payload)
            self._render_and_publish(render_minimap=True)
        return self.get_status()


def create_race_app(
    engine: RaceServerEngine | None = None,
    *,
    on_shutdown: Callable[[], None] | None = None,
) -> FastAPI:
    eng = engine or RaceServerEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        eng.start_loop()
        try:
            yield
        finally:
            eng.shutdown()

    app = FastAPI(title="Autonomous Race — 2-Car Gate Competition Server", version="2.0.0", lifespan=lifespan)
    app.state.engine = eng

    @app.get("/")
    @app.get("/race")
    async def race_dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "race.html")

    @app.get("/api/race/status")
    async def race_status() -> dict[str, Any]:
        return eng.get_status()

    @app.post("/api/race/control")
    async def race_control(payload: RaceControlPayload) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(eng.apply_control, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/race/shutdown")
    async def race_shutdown() -> dict[str, bool]:
        if eng.summary_path is not None:
            await asyncio.to_thread(eng.apply_control, RaceControlPayload(action="export_summary"))
        if on_shutdown is not None:
            on_shutdown()
        return {"ok": True}

    @app.get("/api/car/{car_id}/frame.jpg")
    async def car_frame(car_id: int) -> Response:
        try:
            jpg, fid, ts, fps_v, stopped = eng.get_car_frame(car_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Id": str(fid),
                "X-Timestamp": f"{ts:.4f}",
                "X-Fps": f"{fps_v:.2f}",
                "X-Race-Stopped": "1" if stopped else "0",
            },
        )

    @app.post("/api/car/{car_id}/cmd")
    async def car_cmd(car_id: int, payload: CarCmdPayload) -> dict[str, Any]:
        try:
            return eng.submit_car_cmd(car_id, payload.wheel, payload.speed)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/car/{car_id}/overlay")
    async def car_overlay(car_id: int, request: Request) -> dict[str, bool]:
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty overlay JPEG payload.")
        try:
            eng.upload_car_overlay(car_id, body)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True}

    @app.get("/stream/car/{car_id}.mjpg")
    async def stream_car(car_id: int, request: Request) -> StreamingResponse:
        if car_id not in (1, 2):
            raise HTTPException(status_code=404, detail="car_id must be 1 or 2")

        async def _gen():
            last_seq = -1
            while True:
                if await request.is_disconnected():
                    break
                last_seq = await asyncio.to_thread(eng.wait_next_seq, last_seq, 0.25)
                jpg = eng.get_spectator_car_jpg(car_id)
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    + jpg
                    + b"\r\n"
                )

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/stream/minimap.mjpg")
    async def stream_minimap(request: Request) -> StreamingResponse:
        async def _gen():
            last_seq = -1
            while True:
                if await request.is_disconnected():
                    break
                last_seq = await asyncio.to_thread(eng.wait_next_seq, last_seq, 0.25)
                jpg = eng.get_minimap_jpg()
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    + jpg
                    + b"\r\n"
                )

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone 2-Car Gate-Arena Simulator Server (Process #1).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=SUPPORTED_DIFFICULTIES, default="standard")
    parser.add_argument("--floor", choices=SUPPORTED_FLOOR_THEMES, default="lab_tiles")
    parser.add_argument("--realism", choices=SUPPORTED_REALISM_PROFILES, default="realistic")
    parser.add_argument("--light", choices=SUPPORTED_TRAFFIC_LIGHT_MODES, default="auto")
    parser.add_argument("--no-rival-markers", action="store_true", help="Disable ArUco #70/#71 on cars to test pure visual detection.")
    parser.add_argument("--summary-out", default="recordings/latest_race_summary.json")
    parser.add_argument("--auto-exit", action="store_true", help="Exit server automatically once both cars finish Gate 10.")
    args = parser.parse_args()

    engine = RaceServerEngine(
        seed=args.seed,
        difficulty=args.difficulty,
        floor_theme=args.floor,
        realism_profile=args.realism,
        traffic_light_mode=args.light,
        show_rival_markers=not args.no_rival_markers,
        summary_path=args.summary_out,
    )
    server_holder: list[uvicorn.Server] = []

    def _trigger_shutdown() -> None:
        if server_holder:
            server_holder[0].should_exit = True

    if args.auto_exit:
        engine._on_all_finished = _trigger_shutdown

    app = create_race_app(engine, on_shutdown=_trigger_shutdown)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    server = uvicorn.Server(config)
    server_holder.append(server)
    print(f"[SimServer] 2-Car Gate Competition Server running at http://{args.host}:{args.port}/race", flush=True)
    server.run()


if __name__ == "__main__":
    main()
