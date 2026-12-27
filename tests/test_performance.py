"""Automated performance and latency budget tests (NFR-01, Task 5.1).

Verifies real-time CPU budgets for:
- Perception + Control (360p & 1080p)
- OverlayRenderer standalone overhead (360p & 1080p, including HUD & Unicode car/WiFi badge)
- End-to-end Perception + Control + Overlay pipeline (SRS NFR-01: >= 20 FPS, target >= 30 FPS)
- FpvSimulator full 3D-optics rendering + closed-loop throughput & headless speed
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.autonomy import ContrastLanePerception, PurePursuitController
from src.core.models import ControlCommand, Frame
from src.simulator import FpvSimulator
from src.telemetry import OverlayRenderer

TRACK_C = Path("configs/tracks/c_circuit.yaml")


@pytest.fixture(scope="module")
def sim_frames_360p() -> list[Frame]:
    """Generate realistic deterministic 360p FPV frames along c_circuit (dark_mat) once per module."""
    sim = FpvSimulator.from_track_file(TRACK_C, theme="dark_mat", fps=25.0, seed=42)
    perc = ContrastLanePerception()
    ctrl = PurePursuitController()
    frames: list[Frame] = []
    with sim:
        for i in range(30):
            frame = sim.read()
            assert frame is not None
            state = perc.process(frame)
            cmd = ctrl.compute(state, sim.dt)
            sim.send(cmd)
            if i >= 5:
                frames.append(frame)
    return frames


@pytest.mark.parametrize(
    ("resolution", "max_mean_ms", "max_p95_ms"),
    [
        ((640, 360), 18.0, 28.0),
        ((1920, 1080), 22.0, 32.0),
    ],
)
def test_perception_and_control_latency_budget(
    sim_frames_360p: list[Frame],
    resolution: tuple[int, int],
    max_mean_ms: float,
    max_p95_ms: float,
) -> None:
    """Perception + Pure Pursuit control stays well below real-time frame budget at 360p and 1080p."""
    w, h = resolution
    frames = [
        frame
        if (frame.width, frame.height) == (w, h)
        else Frame(
            image=cv2.resize(frame.image, (w, h), interpolation=cv2.INTER_LINEAR),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            fps=frame.fps,
        )
        for frame in sim_frames_360p
    ]

    perc = ContrastLanePerception()
    ctrl = PurePursuitController()
    dt = 1.0 / 25.0

    # Warmup
    for f in frames[:3]:
        st = perc.process(f)
        ctrl.compute(st, dt)

    times_ms: list[float] = []
    valid_count = 0
    for f in frames:
        t0 = time.perf_counter()
        st = perc.process(f)
        cmd = ctrl.compute(st, dt)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if st.is_valid:
            valid_count += 1
        assert 0.0 <= cmd.wheel <= 100.0
        assert 0.0 <= cmd.speed <= 100.0

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    assert valid_count >= len(frames) // 2
    assert mean_ms < max_mean_ms, f"{w}x{h} perc+ctrl mean {mean_ms:.2f} ms >= {max_mean_ms:.1f} ms"
    assert p95_ms < max_p95_ms, f"{w}x{h} perc+ctrl p95 {p95_ms:.2f} ms >= {max_p95_ms:.1f} ms"


@pytest.mark.parametrize(
    ("resolution", "max_mean_ms", "max_p95_ms"),
    [
        ((640, 360), 12.0, 18.0),
        ((1920, 1080), 25.0, 35.0),
    ],
)
def test_overlay_renderer_latency_budget(
    sim_frames_360p: list[Frame],
    resolution: tuple[int, int],
    max_mean_ms: float,
    max_p95_ms: float,
) -> None:
    """OverlayRenderer (including lane safety bands, reticle, and Unicode car/WiFi badge) stays fast."""
    base_frames = sim_frames_360p[:20]
    w, h = resolution
    perc = ContrastLanePerception()
    ctrl = PurePursuitController()
    ovl = OverlayRenderer()

    prepared: list[tuple[Frame, object, ControlCommand]] = []
    for frame in base_frames:
        f = (
            frame
            if (frame.width, frame.height) == (w, h)
            else Frame(
                image=cv2.resize(frame.image, (w, h), interpolation=cv2.INTER_LINEAR),
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                fps=frame.fps,
            )
        )
        st = perc.process(f)
        cmd = ctrl.compute(st, 1.0 / 25.0)
        prepared.append((f, st, cmd))

    # Warmup (populates Pillow Unicode font/bitmap cache)
    for f, st, cmd in prepared[:3]:
        ovl.render(f, st, cmd, measured_fps=25.0, mode="REAL:AUTO", car_name="אביה_ישן", wifi_last4="4821")

    times_ms: list[float] = []
    for f, st, cmd in prepared:
        t0 = time.perf_counter()
        out = ovl.render(
            f,
            st,
            cmd,
            measured_fps=25.0,
            mode="REAL:AUTO",
            lap=1,
            elapsed_time=f.timestamp,
            car_name="אביה_ישן",
            wifi_last4="4821",
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert out.shape == (h, w, 3)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    assert mean_ms < max_mean_ms, f"{w}x{h} overlay mean {mean_ms:.2f} ms >= {max_mean_ms:.1f} ms"
    assert p95_ms < max_p95_ms, f"{w}x{h} overlay p95 {p95_ms:.2f} ms >= {max_p95_ms:.1f} ms"


@pytest.mark.parametrize(
    ("resolution", "min_fps", "max_p95_ms"),
    [
        ((640, 360), 40.0, 35.0),
        ((1920, 1080), 30.0, 48.0),  # SRS NFR-01: >= 20 FPS (< 50 ms), target >= 30 FPS
    ],
)
def test_end_to_end_pipeline_meets_nfr01_fps_budget(
    sim_frames_360p: list[Frame],
    resolution: tuple[int, int],
    min_fps: float,
    max_p95_ms: float,
) -> None:
    """Full Perception + Control + Overlay pipeline meets SRS NFR-01 real-time FPS and latency targets."""
    base_frames = sim_frames_360p[:20]
    w, h = resolution
    frames = [
        frame
        if (frame.width, frame.height) == (w, h)
        else Frame(
            image=cv2.resize(frame.image, (w, h), interpolation=cv2.INTER_LINEAR),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            fps=frame.fps,
        )
        for frame in base_frames
    ]

    perc = ContrastLanePerception()
    ctrl = PurePursuitController()
    ovl = OverlayRenderer()
    dt = 1.0 / 25.0

    # Warmup
    for f in frames[:3]:
        st = perc.process(f)
        cmd = ctrl.compute(st, dt)
        ovl.render(f, st, cmd, measured_fps=25.0, mode="REAL:AUTO", car_name="בניה", wifi_last4="1234")

    times_ms: list[float] = []
    for f in frames:
        t0 = time.perf_counter()
        st = perc.process(f)
        cmd = ctrl.compute(st, dt)
        out = ovl.render(f, st, cmd, measured_fps=25.0, mode="REAL:AUTO", car_name="בניה", wifi_last4="1234")
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert out.shape == (h, w, 3)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    avg_fps = 1000.0 / max(mean_ms, 1e-6)
    assert avg_fps >= min_fps, f"{w}x{h} pipeline {avg_fps:.1f} FPS < {min_fps:.1f} FPS (mean {mean_ms:.2f} ms)"
    assert p95_ms < max_p95_ms, f"{w}x{h} pipeline p95 {p95_ms:.2f} ms >= {max_p95_ms:.1f} ms"


def test_simulator_full_render_and_closed_loop_fps_budget() -> None:
    """FpvSimulator full 3D-props/optics rendering and closed-loop cycle stay well above real-time 25 FPS."""
    sim = FpvSimulator.from_track_file(TRACK_C, theme="dark_mat", fps=25.0, seed=42)
    perc = ContrastLanePerception()
    ctrl = PurePursuitController()
    ovl = OverlayRenderer()

    render_ms: list[float] = []
    loop_ms: list[float] = []

    with sim:
        # Warmup (builds mat texture, 3D scenery, and LUTs)
        for _ in range(5):
            f = sim.read()
            assert f is not None
            st = perc.process(f)
            cmd = ctrl.compute(st, sim.dt)
            ovl.render(f, st, cmd, measured_fps=25.0, mode="SIM:dark_mat")
            sim.send(cmd)

        for _ in range(30):
            t0 = time.perf_counter()
            f = sim.read()
            t1 = time.perf_counter()
            assert f is not None
            st = perc.process(f)
            cmd = ctrl.compute(st, sim.dt)
            ovl.render(f, st, cmd, measured_fps=25.0, mode="SIM:dark_mat")
            sim.send(cmd)
            t2 = time.perf_counter()
            render_ms.append((t1 - t0) * 1000.0)
            loop_ms.append((t2 - t0) * 1000.0)

    r_arr = np.asarray(render_ms, dtype=np.float64)
    l_arr = np.asarray(loop_ms, dtype=np.float64)
    render_fps = 1000.0 / max(float(r_arr.mean()), 1e-6)
    loop_fps = 1000.0 / max(float(l_arr.mean()), 1e-6)

    assert render_fps >= 40.0, f"Sim render {render_fps:.1f} FPS < 40.0 FPS (mean {r_arr.mean():.2f} ms)"
    assert float(np.percentile(r_arr, 95)) < 35.0, f"Sim render p95 {np.percentile(r_arr, 95):.2f} ms >= 35.0 ms"
    assert loop_fps >= 30.0, f"Full sim loop {loop_fps:.1f} FPS < 30.0 FPS (mean {l_arr.mean():.2f} ms)"


def test_simulator_headless_throughput_budget() -> None:
    """Headless simulator steps rapidly (>= 1,000 steps/s) for optimization and regression sweeps."""
    sim = FpvSimulator.from_track_file(TRACK_C, theme="dark_mat", fps=25.0, headless=True, seed=42)
    cmd = ControlCommand(wheel=54.0, speed=40.0)
    steps = 500
    with sim:
        t0 = time.perf_counter()
        for _ in range(steps):
            frame, gt = sim.step(cmd)
            assert frame is None
        elapsed = max(time.perf_counter() - t0, 1e-6)
        assert gt.elapsed_time == pytest.approx(steps * sim.dt, abs=1e-6)

    steps_per_s = steps / elapsed
    assert steps_per_s >= 1000.0, f"Headless simulator {steps_per_s:.0f} steps/s < 1000 steps/s"
