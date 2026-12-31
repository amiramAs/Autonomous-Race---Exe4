"""FastAPI server exposing the Unified Web Control Center REST API and live MJPEG stream."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.app.engine import AppSessionManager
from src.gates.spec import DEFAULT_GATE_SPEC_PATH, load_gate_spec

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SettingsPayload(BaseModel):
    """Partial configuration update payload accepted by /api/settings and /api/start."""

    arena_mode: str | None = None
    source_mode: str | None = None
    drive_mode: str | None = None
    overlay_enabled: bool | None = None
    track_path: str | None = None
    theme: str | None = None
    gate_floor_theme: str | None = None
    gate_difficulty: str | None = None
    gate_realism_profile: str | None = None
    gate_traffic_light_mode: str | None = None
    gate_seed: int | None = None
    gate_race_mode: bool | None = None
    gate_car_id: int | None = None
    gate_wait_for_traffic_light: bool | None = None
    video_path: str | None = None
    loop_video: bool | None = None
    record_enabled: bool | None = None
    record_name: str | None = None
    auto_speed_pct: float | None = None
    manual_target_speed: float | None = None
    car_transport: str | None = None
    car_config_path: str | None = None
    car_dry_run: bool | None = None
    auto_delay_calibration: bool | None = None
    sim_fps: float | None = None
    sim_delay_ms: int | None = None
    overhead_enabled: bool | None = None
    overhead_camera_index: int | None = None
    overhead_width: int | None = None
    overhead_height: int | None = None


class SteerTestPayload(BaseModel):
    """Single safe steering-only (neutral throttle) byte test payload."""

    steer_byte: int


class ThrottleTestPayload(BaseModel):
    """Short safe throttle pulse test payload (always auto-stops)."""

    throttle_byte: int
    duration_s: float = 0.25


class CarCalibrationSavePayload(BaseModel):
    """Save steering & throttle calibration to the active config or a new named preset."""

    preset_name: str | None = None
    steering_center: int
    steering_min: int
    steering_max: int
    invert_steering: bool = False
    throttle_min_forward: int | None = None
    throttle_max_forward: int | None = None
    throttle_min_reverse: int | None = None
    throttle_max_reverse: int | None = None
    invert_throttle: bool | None = None
    speed_scale: float | None = None
    weak_in_turns: bool | None = None
    wifi_ssid: str | None = None


class ManualInputPayload(BaseModel):
    """Keyboard/touch manual driving control state."""

    forward: bool = False
    reverse: bool = False
    brake: bool = False
    left: bool = False
    right: bool = False


def create_app(manager: AppSessionManager | None = None) -> FastAPI:
    """Create and configure the FastAPI application bound to an AppSessionManager."""
    session_manager = manager or AppSessionManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            session_manager.shutdown()

    app = FastAPI(title="Autonomous Race — Unified Control Center", version="1.0.0", lifespan=lifespan)
    app.state.manager = session_manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/traffic-light")
    async def traffic_light_page() -> FileResponse:
        """Full-screen smartphone Gate 1 traffic light page with ArUco #60 anchor at top."""
        return FileResponse(STATIC_DIR / "traffic_light.html")

    @app.get("/api/traffic-light/anchor.png")
    async def traffic_light_anchor_png(white: int = 192) -> Response:
        """Generate crisp PNG of reserved ArUco #60 (DICT_4X4_100) with 1.2-bit quiet zone and anti-bloom white level."""
        spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
        aruco_dict = spec.aruco.get_dictionary()
        white_val = max(120, min(255, int(white)))
        marker_px = 240  # 6x6 bits -> 40 px/bit
        quiet = 48       # 1.2-bit quiet zone per side (total 336x336 -> 1/7 quiet, 5/7 inner marker)
        marker = cv2.aruco.generateImageMarker(
            aruco_dict,
            spec.aruco.traffic_light_anchor_id,
            marker_px,
            borderBits=spec.aruco.border_bits,
        )
        # Tone down white bits to anti-bloom light gray (default 192 = #c0c0c0) while keeping black bits pure 0
        marker_toned = np.where(marker > 127, white_val, 0).astype(np.uint8)
        canvas = np.full((marker_px + 2 * quiet, marker_px + 2 * quiet), white_val, dtype=np.uint8)
        canvas[quiet : quiet + marker_px, quiet : quiet + marker_px] = marker_toned
        ok, buf = cv2.imencode(".png", canvas)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode ArUco #60 PNG.")
        return Response(
            content=buf.tobytes(),
            media_type="image/png",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/options")
    async def get_options() -> dict[str, Any]:
        return session_manager.get_options()

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return session_manager.get_status()

    @app.post("/api/settings")
    async def update_settings(payload: SettingsPayload) -> dict[str, Any]:
        try:
            updates = payload.model_dump(exclude_none=True)
            return await asyncio.to_thread(session_manager.update_settings, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/start")
    async def start_session(payload: SettingsPayload | None = None) -> dict[str, Any]:
        try:
            updates = payload.model_dump(exclude_none=True) if payload is not None else None
            return await asyncio.to_thread(session_manager.start, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/stop")
    async def stop_session() -> dict[str, Any]:
        return session_manager.stop()

    @app.post("/api/estop")
    async def emergency_stop() -> dict[str, Any]:
        return session_manager.emergency_stop()

    @app.post("/api/reset")
    async def reset_session() -> dict[str, Any]:
        return session_manager.reset_session()

    @app.post("/api/manual")
    async def manual_control(payload: ManualInputPayload) -> dict[str, bool]:
        session_manager.set_manual_input(
            forward=payload.forward,
            reverse=payload.reverse,
            brake=payload.brake,
            left=payload.left,
            right=payload.right,
        )
        return {"ok": True}

    @app.get("/api/car/calibration")
    async def get_car_calibration() -> dict[str, Any]:
        return session_manager.get_car_calibration()

    @app.post("/api/car/detect-wifi")
    async def detect_car_by_wifi() -> dict[str, Any]:
        return await asyncio.to_thread(session_manager.detect_car_by_wifi)

    @app.post("/api/car/calibration/test")
    async def test_car_steering(payload: SteerTestPayload) -> dict[str, Any]:
        try:
            return session_manager.test_car_steering(payload.steer_byte)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/car/calibration/test-throttle")
    async def test_car_throttle(payload: ThrottleTestPayload) -> dict[str, Any]:
        try:
            return session_manager.test_car_throttle(payload.throttle_byte, duration_s=payload.duration_s)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/car/calibration/save")
    async def save_car_calibration(payload: CarCalibrationSavePayload) -> dict[str, Any]:
        try:
            return session_manager.save_car_calibration_preset(
                preset_name=payload.preset_name,
                steering_center=payload.steering_center,
                steering_min=payload.steering_min,
                steering_max=payload.steering_max,
                invert_steering=payload.invert_steering,
                throttle_min_forward=payload.throttle_min_forward,
                throttle_max_forward=payload.throttle_max_forward,
                throttle_min_reverse=payload.throttle_min_reverse,
                throttle_max_reverse=payload.throttle_max_reverse,
                invert_throttle=payload.invert_throttle,
                speed_scale=payload.speed_scale,
                weak_in_turns=payload.weak_in_turns,
                wifi_ssid=payload.wifi_ssid,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/overhead/cameras")
    async def list_overhead_cameras() -> dict[str, Any]:
        cameras = await asyncio.to_thread(session_manager.scan_overhead_cameras)
        return {"cameras": cameras}

    @app.get("/api/overhead/snapshot.jpg")
    async def overhead_snapshot() -> Response:
        jpeg = session_manager.get_latest_overhead_jpeg()
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/overhead.mjpg")
    async def overhead_mjpeg_stream(request: Request) -> StreamingResponse:
        async def frame_generator():
            last_seq = 0
            while True:
                if await request.is_disconnected():
                    break
                last_seq, jpeg = await asyncio.to_thread(session_manager.wait_for_next_overhead_jpeg, last_seq, 0.4)
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/snapshot.jpg")
    async def snapshot() -> Response:
        jpeg = session_manager.get_latest_jpeg()
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/stream.mjpg")
    async def mjpeg_stream(request: Request) -> StreamingResponse:
        async def frame_generator():
            last_seq = 0
            while True:
                if await request.is_disconnected():
                    break
                last_seq, jpeg = await asyncio.to_thread(session_manager.wait_for_next_jpeg, last_seq, 0.4)
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    return app

