"""Phase 2B tests for M10 & M11: 2-Car World, Collisions, Hybrid Rival Detection, Stuck Recovery, Sim Server & USB Relay."""

from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.autonomy.gate_controller import GateControllerConfig, GateNavigationController
from src.autonomy.gate_mapper import GateArenaMapper
from src.autonomy.gate_perception import GatePerception
from src.core.models import ControlCommand, Frame
from src.race.sim_server import RaceServerEngine, create_race_app
from src.race.sim_world import TwoCarArenaWorld
from src.simulator.physics import CarPhysicsConfig
from src.simulator.track import wrap_angle
from tools.android_car_relay import run_pc_udp_to_tcp_bridge, run_phone_udp_bridge, run_tcp_forwarder


def test_car_to_car_rigid_collision_pushes_apart_and_stalls() -> None:
    world = TwoCarArenaWorld(
        seed=42,
        realism_profile="clean",
        traffic_light_mode="green",
        physics_config=CarPhysicsConfig(command_latency_steps=0),
    )
    # Place Car 1 and Car 2 facing each other 14 cm apart
    world.set_car_pose(1, -0.07, 0.0, 0.0)
    world.set_car_pose(2, +0.07, 0.0, math.pi)
    world.set_car_command(1, ControlCommand(wheel=50.0, speed=70.0))
    world.set_car_command(2, ControlCommand(wheel=50.0, speed=70.0))

    for _ in range(25):
        world.step()

    gt1 = world.get_car_ground_truth(1)
    gt2 = world.get_car_ground_truth(2)
    sep = math.hypot(gt2.x - gt1.x, gt2.y - gt1.y)
    assert world.total_car_collisions >= 1
    assert sep >= 0.048  # Cars must never overlap through each other!
    assert abs(gt1.speed) < 0.25 and abs(gt2.speed) < 0.25  # Head-on collision stalls both cars


@pytest.mark.parametrize("show_markers", [True, False])
def test_hybrid_rival_detection_with_and_without_aruco_stickers(show_markers: bool) -> None:
    """Verify GatePerception detects the rival car BOTH with #70/#71 stickers and purely visually without stickers."""
    world = TwoCarArenaWorld(
        seed=42,
        realism_profile="realistic",
        traffic_light_mode="green",
        show_rival_markers=show_markers,
    )
    g1 = world.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    # Car 1 sits 42 cm before Gate 1; Car 2 sits 20 cm ahead of Car 1 blocking the approach to Gate 1
    world.set_car_pose(1, g1.x - 0.42 * fx, g1.y - 0.42 * fy, g1.heading)
    world.set_car_pose(2, g1.x - 0.20 * fx, g1.y - 0.20 * fy, g1.heading)

    img = world.render_car_fpv(1)
    perc = GatePerception(world.spec, visual_rival_confirm_frames=3)
    mapper = GateArenaMapper(physics_config=world._base_phys_cfg, delay_steps=0)
    # ArUco #70/#71 confirms immediately on frame 1; markerless visual rival requires 3 consecutive frames
    n_frames = 1 if show_markers else 3
    state = None
    snap = None
    for idx in range(1, n_frames + 1):
        frame = Frame(image=img, frame_id=idx, timestamp=0.04 * idx)
        state = perc.process(frame, target_gate=1, detect_rival=True)
        snap = mapper.update(state)
        if not show_markers and idx < n_frames:
            assert state.rival.detected is False
    assert state is not None and snap is not None

    assert state.is_valid is True
    assert state.rival.detected is True, f"Rival not detected when show_markers={show_markers}"
    assert 0.08 <= state.rival.distance_m <= 0.55
    assert state.rival.bbox_px is not None
    # Verify rival estimated 2D position is projected onto the SLAM minimap (~0.22 m ahead of Car 1!)
    assert snap.rival is not None
    assert snap.rival.live is True
    assert 0.08 <= snap.rival.x_m <= 0.45
    assert abs(snap.rival.y_m) <= 0.12

    # Solo mode (detect_rival=False) must completely disable rival detection even with rival right ahead!
    solo_state = perc.process(Frame(image=img, frame_id=99, timestamp=4.0), target_gate=1, detect_rival=False)
    assert solo_state.rival.detected is False

    # Verify GateOverlayRenderer renders the rival marker cleanly on the bottom-right minimap
    from src.telemetry.gate_overlay import GateOverlayRenderer
    ovl = GateOverlayRenderer(gate_count=10).render(
        frame, state, ControlCommand.stop(), map_snapshot=snap, target_gate=1, gates_passed=0
    )
    assert ovl.shape == img.shape


def test_asymmetric_stuck_recovery_breaks_head_on_gate_jam() -> None:
    """When two cars jam nose-to-nose, STUCK_RECOVERY triggers with asymmetric reverse backoff and frees them."""
    world = TwoCarArenaWorld(
        seed=42,
        realism_profile="clean",
        traffic_light_mode="green",
        physics_config=CarPhysicsConfig(command_latency_steps=0),
    )
    g1 = world.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    # Car 1 approaching Gate 1; Car 2 parked directly in front of Car 1 blocking it!
    world.set_car_pose(1, g1.x - 0.28 * fx, g1.y - 0.28 * fy, g1.heading)
    world.set_car_pose(2, g1.x - 0.20 * fx, g1.y - 0.20 * fy, wrap_angle(g1.heading + math.pi))

    perc1 = GatePerception(world.spec)
    map1 = GateArenaMapper(physics_config=world._base_phys_cfg, delay_steps=0)
    ctrl1 = GateNavigationController(
        GateControllerConfig(
            gate_count=10,
            wait_for_traffic_light=False,
            race_mode=True,
            car_id=1,
            delay_compensation_s=0.0,
            stuck_detect_s=0.45,
        ),
        physics_config=world._base_phys_cfg,
    )

    entered_recovery = False
    for _ in range(90):  # 3.6 s
        img1 = world.render_car_fpv(1)
        f1 = Frame(image=img1, frame_id=world.frame_id, timestamp=world.elapsed_time, fps=world.fps)
        ps1 = perc1.process(f1, target_gate=ctrl1._target_gate)
        map1.update(ps1)
        dec1 = ctrl1.compute(ps1, map1, world.dt)
        if dec1.mode == "STUCK_RECOVERY" and dec1.command.speed < -10.0:
            entered_recovery = True
            break
        world.set_car_command(1, dec1.command)
        world.set_car_command(2, ControlCommand.stop())  # Car 2 sits stubbornly blocking!
        ctrl1.notify_executed_command(dec1.command, world.dt)
        map1.predict_odometry(dec1.command, world.dt)
        world.step()

    assert entered_recovery is True


def test_full_two_car_head_to_head_race_completes_and_exports_summary(tmp_path: Path) -> None:
    """Two completely independent autonomous brains race from side-by-side grid until a winner finishes 10/10."""
    world = TwoCarArenaWorld(
        seed=42,
        difficulty="standard",
        realism_profile="realistic",
        traffic_light_mode="auto",
        show_rival_markers=True,
    )
    percs = {1: GatePerception(world.spec), 2: GatePerception(world.spec)}
    mappers = {
        1: GateArenaMapper(physics_config=world._base_phys_cfg, delay_steps=world._base_phys_cfg.command_latency_steps),
        2: GateArenaMapper(physics_config=world._base_phys_cfg, delay_steps=world._base_phys_cfg.command_latency_steps),
    }
    ctrls = {
        1: GateNavigationController(
            GateControllerConfig(gate_count=10, wait_for_traffic_light=True, race_mode=True, car_id=1, race_cruise_speed_pct=52.0),
            physics_config=world._base_phys_cfg,
        ),
        2: GateNavigationController(
            GateControllerConfig(gate_count=10, wait_for_traffic_light=True, race_mode=True, car_id=2, race_cruise_speed_pct=48.0),
            physics_config=world._base_phys_cfg,
        ),
    }

    rev_frames = {1: 0, 2: 0}
    fwd_frames = {1: 0, 2: 0}
    for _ in range(1100):  # Up to 44 seconds
        for cid in (1, 2):
            img = world.render_car_fpv(cid)
            frame = Frame(image=img, frame_id=world.frame_id, timestamp=world.elapsed_time, fps=world.fps)
            ps = percs[cid].process(frame, target_gate=ctrls[cid]._target_gate)
            mappers[cid].update(ps)
            dec = ctrls[cid].compute(ps, mappers[cid], world.dt)
            if dec.command.speed < -1.0:
                rev_frames[cid] += 1
            elif dec.command.speed > 1.0:
                fwd_frames[cid] += 1
            world.set_car_command(cid, dec.command)
            ctrls[cid].notify_executed_command(dec.command, world.dt)
            mappers[cid].predict_odometry(dec.command, world.dt)
        world.step()
        if world.winner_car_id is not None and (
            world.get_car_ground_truth(1).gates_passed >= 8 and world.get_car_ground_truth(2).gates_passed >= 8
        ):
            break

    assert world.winner_car_id in (1, 2)
    gt1 = world.get_car_ground_truth(1)
    gt2 = world.get_car_ground_truth(2)
    assert gt1.false_start is False and gt2.false_start is False
    assert max(gt1.gates_passed, gt2.gates_passed) == 10
    assert min(gt1.gates_passed, gt2.gates_passed) >= 8
    # Continuous forward driving rule: reverse must stay rare (<5% of driving frames) in normal 2-car races
    for cid in (1, 2):
        rev_ratio = rev_frames[cid] / max(1, fwd_frames[cid] + rev_frames[cid])
        assert rev_ratio < 0.05, f"Car {cid} reversed too much: {rev_ratio:.1%}"

    summary_file = world.export_summary(tmp_path / "race_summary.json")
    assert summary_file.exists()
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    assert data["winner_car_id"] == world.winner_car_id
    assert data["cars"]["1"]["car_id"] == 1
    assert data["cars"]["2"]["car_id"] == 2


def test_sim_server_fastapi_decoupled_endpoints_and_race_dashboard(tmp_path: Path) -> None:
    shutdown_called = False

    def _on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    summary_file = tmp_path / "race_summary.json"
    engine = RaceServerEngine(
        seed=42,
        realism_profile="clean",
        traffic_light_mode="green",
        summary_path=summary_file,
        auto_start=True,
    )
    app = create_race_app(engine, on_shutdown=_on_shutdown)
    with TestClient(app) as client:
        # Spectator /race HTML page
        r_html = client.get("/race")
        assert r_html.status_code == 200
        assert "2-Car Head-to-Head" in r_html.text

        # Independent Car 1 & Car 2 FPV JPEG endpoints with metadata headers
        for cid in (1, 2):
            f_res = client.get(f"/api/car/{cid}/frame.jpg")
            assert f_res.status_code == 200
            assert "X-Frame-Id" in f_res.headers
            arr = np.frombuffer(f_res.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            assert img is not None and img.shape == (360, 640, 3)

            c_res = client.post(f"/api/car/{cid}/cmd", json={"wheel": 52.0, "speed": 45.0})
            assert c_res.status_code == 200
            assert c_res.json()["car_id"] == cid

            ov_res = client.post(f"/api/car/{cid}/overlay", content=f_res.content, headers={"Content-Type": "image/jpeg"})
            assert ov_res.status_code == 200

        st = client.get("/api/race/status").json()
        assert st["cars"]["1"]["client_connected"] is True
        assert st["cars"]["2"]["client_connected"] is True

        # Control actions (pause, reset, floor change)
        ctrl_res = client.post("/api/race/control", json={"action": "reset", "floor_theme": "dark_parquet", "traffic_light_mode": "red"})
        assert ctrl_res.status_code == 200
        assert ctrl_res.json()["floor_theme"] == "dark_parquet"
        assert ctrl_res.json()["traffic_light_state"] == "red"

        # Simulate end-of-race stop -> STOPPED screen + X-Race-Stopped=1 -> Start restarts cleanly!
        engine.world._cars[1].finish_time_s = 21.5
        engine.world._cars[2].finish_time_s = 22.1
        engine.world.winner_car_id = 1
        engine._stop_finished_race()
        st_stopped = client.get("/api/race/status").json()
        assert st_stopped["running"] is False
        assert st_stopped["race_stopped"] is True
        f_stopped = client.get("/api/car/1/frame.jpg")
        assert f_stopped.headers.get("X-Race-Stopped") == "1"

        restart_res = client.post("/api/race/control", json={"action": "start"}).json()
        assert restart_res["running"] is True
        assert restart_res["race_stopped"] is False
        assert restart_res["winner_car_id"] is None
        f_restarted = client.get("/api/car/1/frame.jpg")
        assert f_restarted.headers.get("X-Race-Stopped") == "0"

        # Graceful shutdown endpoint flushes summary and invokes callback
        sd_res = client.post("/api/race/shutdown")
        assert sd_res.status_code == 200
        assert shutdown_called is True
        assert summary_file.exists()


def test_android_usb_relay_udp_and_tcp_pass_through_on_localhost() -> None:
    """Verify tools/android_car_relay.py forwards 16-byte UDP drive packets & TCP stream losslessly."""
    stop = threading.Event()

    # 1. Mock Car #2 UDP receiver on ephemeral port
    car_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car_udp.bind(("127.0.0.1", 0))
    car_udp.settimeout(1.0)
    car_udp_port = car_udp.getsockname()[1]

    # Pick ephemeral free ports for phone TCP bridge and PC UDP listen
    def _free_port(sock_type: int) -> int:
        s = socket.socket(socket.AF_INET, sock_type)
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p

    tcp_bridge_port = _free_port(socket.SOCK_STREAM)
    pc_udp_port = _free_port(socket.SOCK_DGRAM)

    t_phone = threading.Thread(
        target=run_phone_udp_bridge,
        args=("127.0.0.1", tcp_bridge_port, "127.0.0.1", car_udp_port, stop),
        daemon=True,
    )
    t_pc = threading.Thread(
        target=run_pc_udp_to_tcp_bridge,
        args=(pc_udp_port, "127.0.0.1", tcp_bridge_port, stop),
        daemon=True,
    )
    t_phone.start()
    t_pc.start()
    time.sleep(0.15)

    try:
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        pkt = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 90 8a 80 00 00 9a 99")
        tx.sendto(pkt, ("127.0.0.1", pc_udp_port))
        tx.close()

        received, _ = car_udp.recvfrom(64)
        assert received == pkt
    finally:
        stop.set()
        car_udp.close()
        t_phone.join(timeout=1.5)
        t_pc.join(timeout=1.5)


def test_overtake_commit_hold_and_speed_boost_sustains_passing_lane() -> None:
    """When a rival blocks approach in race_mode, controller boosts speed & holds passing lane across brief FOV drops."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState, RivalObservation

    mapper = GateArenaMapper(delay_steps=0)
    ctrl = GateNavigationController(
        GateControllerConfig(
            gate_count=10,
            wait_for_traffic_light=False,
            race_mode=True,
            car_id=2,
            race_cruise_speed_pct=60.0,
            delay_compensation_s=0.0,
        )
    )

    gate_obs = GateObservation(
        gate_number=2,
        side="front",
        marker_ids=(4, 5),
        forward_m=0.55,
        right_m=0.0,
        distance_m=0.55,
        bearing_rad=0.0,
        rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0),
        bbox_px=(240, 120, 400, 240),
        marker_corners_px=(),
        confidence=0.9,
    )
    rival_obs = RivalObservation(
        detected=True,
        source="visual",
        distance_m=0.22,
        bearing_rad=0.08,
        right_m=0.018,
        bbox_px=(300, 190, 370, 280),
        confidence=0.75,
    )

    # Frame 1: Rival detected slightly right of gate center -> should swing LEFT (< 45%) and boost speed (> 60%)!
    p1 = GatePerceptionState(
        is_valid=True,
        frame_id=1,
        timestamp=0.04,
        observations=(gate_obs,),
        target_observation=gate_obs,
        rival=rival_obs,
        motion_score=10.0,
    )
    ctrl._target_gate = 2
    ctrl._gates_passed = 1
    d1 = ctrl.compute(p1, mapper, 0.04)
    assert d1.rival_alert is True
    assert d1.command.wheel < 44.0
    assert d1.command.speed > 60.0

    # Frame 2: Rival temporarily drops out of FOV -> overtake hold MUST keep left passing lane & boosted speed!
    p2 = GatePerceptionState(
        is_valid=True,
        frame_id=2,
        timestamp=0.08,
        observations=(gate_obs,),
        target_observation=gate_obs,
        rival=RivalObservation(),
        motion_score=10.0,
    )
    d2 = ctrl.compute(p2, mapper, 0.04)
    assert d2.rival_alert is True
    assert d2.command.wheel < 45.0
    assert d2.command.speed >= 57.5

