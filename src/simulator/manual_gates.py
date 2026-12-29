"""Interactive manual keyboard driving CLI for the Phase 2 2x2 m Gate-Arena FPV Simulator (M8).

Usage:
    py -m src.simulator.manual_gates
    py -m src.simulator.manual_gates --floor dark_parquet --difficulty hard --realism realistic --seed 7
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from src.core.display import enable_high_dpi
from src.core.models import WHEEL_CENTER, ControlCommand
from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
    ArenaFloorTheme,
    GateGroundTruth,
    GateLayoutDifficulty,
    RealismProfile,
    TrafficLightMode,
)
from src.simulator.gate_env import GateArenaSimulator
from src.simulator.manual import (
    _VK_A,
    _VK_D,
    _VK_DOWN,
    _VK_LEFT,
    _VK_RIGHT,
    _VK_S,
    _VK_SPACE,
    _VK_UP,
    _VK_W,
    _is_window_focused,
    _win_key_down,
    update_manual_controls,
)
from src.simulator.physics import CarPhysicsConfig

WINDOW_NAME = "Autonomous Race Gate Arena (Phase 2) - Manual Drive"


def _compose_gate_hud(
    fpv: np.ndarray,
    top_down: np.ndarray,
    cmd: ControlCommand,
    target_speed: float,
    gt: GateGroundTruth,
    sim: GateArenaSimulator,
    display_height: int = 450,
) -> np.ndarray:
    scale = display_height / fpv.shape[0]
    fpv_w = int(round(fpv.shape[1] * scale))
    fpv_disp = cv2.resize(fpv, (fpv_w, display_height), interpolation=cv2.INTER_LINEAR)
    mini_disp = cv2.resize(top_down, (display_height, display_height), interpolation=cv2.INTER_AREA)

    top_bar_h = 38
    bot_bar_h = 34
    total_w = fpv_w + display_height
    total_h = top_bar_h + display_height + bot_bar_h

    canvas = np.full((total_h, total_w, 3), (22, 22, 26), dtype=np.uint8)
    canvas[top_bar_h : top_bar_h + display_height, :fpv_w] = fpv_disp
    canvas[top_bar_h : top_bar_h + display_height, fpv_w:] = mini_disp
    cv2.line(canvas, (fpv_w, top_bar_h), (fpv_w, top_bar_h + display_height), (55, 55, 62), 2)

    tg_txt = f"Gate {gt.target_gate}/{sim.spec.gate_count}" if gt.target_gate is not None else "FINISHED!"
    status = (
        f"{tg_txt}  |  Light: {gt.traffic_light_state.upper()} ({sim.traffic_light_mode})  |  "
        f"Floor: {sim.floor_theme}  |  Realism: {sim.realism_profile}  |  "
        f"Seed: {sim.seed} ({sim.difficulty})  |  Speed: {cmd.speed:+5.1f}%"
    )
    cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

    # Top-left status badges inside FPV
    badge_y = top_bar_h + 12
    if gt.race_finished:
        cv2.rectangle(canvas, (12, badge_y), (225, badge_y + 34), (30, 140, 50), -1)
        cv2.putText(canvas, f"FINISH! {gt.elapsed_time:.1f}s", (22, badge_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        badge_y += 40
    if gt.false_start:
        cv2.rectangle(canvas, (12, badge_y), (185, badge_y + 30), (30, 30, 185), -1)
        cv2.putText(canvas, "FALSE START!", (20, badge_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        badge_y += 36
    if gt.gate_collision:
        cv2.rectangle(canvas, (12, badge_y), (225, badge_y + 28), (25, 110, 210), -1)
        cv2.putText(canvas, f"PILLAR HIT ({gt.gate_collision_count})", (20, badge_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
        badge_y += 34
    if gt.wall_collision or gt.prop_collision:
        lbl = "WALL HIT" if gt.wall_collision else "PROP HIT"
        cv2.rectangle(canvas, (12, badge_y), (150, badge_y + 28), (35, 35, 175), -1)
        cv2.putText(canvas, lbl, (20, badge_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)

    help_txt = (
        "W/S: Gas/Rev | A/D: Steer | Space: Brake | T: Floor | P: Realism | "
        "G: Light | H: Diff | N: New Seed | R: Reset | Q/Esc: Quit"
    )
    cv2.putText(canvas, help_txt, (12, total_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 205, 210), 1, cv2.LINE_AA)
    return canvas


def run_manual_gate_simulator(
    *,
    floor_theme: ArenaFloorTheme = "lab_tiles",
    difficulty: GateLayoutDifficulty = "standard",
    realism_profile: RealismProfile = "realistic",
    traffic_light_mode: TrafficLightMode = "auto",
    seed: int = 42,
    fps: float = 25.0,
    target_speed: float = 60.0,
    display_height: int = 450,
    auto_exit_on_finish: bool = False,
    finish_hold_s: float = 1.5,
) -> None:
    enable_high_dpi()
    sim = GateArenaSimulator(
        fps=fps,
        seed=seed,
        difficulty=difficulty,
        floor_theme=floor_theme,
        realism_profile=realism_profile,
        traffic_light_mode=traffic_light_mode,
        physics_config=CarPhysicsConfig(),
    )

    wheel = WHEEL_CENTER
    speed = 0.0
    target_speed = max(10.0, min(100.0, float(target_speed)))
    frame_period = 1.0 / sim.fps
    finished_wall_t: float | None = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    with sim:
        while True:
            t0 = time.perf_counter()
            focused = _is_window_focused(WINDOW_NAME)
            forward = focused and (_win_key_down(_VK_W) or _win_key_down(_VK_UP))
            reverse = focused and (_win_key_down(_VK_S) or _win_key_down(_VK_DOWN))
            brake = focused and _win_key_down(_VK_SPACE)
            left = focused and (_win_key_down(_VK_A) or _win_key_down(_VK_LEFT))
            right = focused and (_win_key_down(_VK_D) or _win_key_down(_VK_RIGHT))

            wheel, speed = update_manual_controls(
                wheel,
                speed,
                forward=forward,
                reverse=reverse,
                brake=brake,
                left=left,
                right=right,
                dt=sim.dt,
                target_speed=target_speed,
            )

            cmd = ControlCommand(wheel=wheel, speed=speed)
            frame, gt = sim.step(cmd)
            assert frame is not None
            minimap = sim.render_top_down(size=display_height)
            combined = _compose_gate_hud(frame.image, minimap, cmd, target_speed, gt, sim, display_height=display_height)
            cv2.imshow(WINDOW_NAME, combined)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            wait_ms = max(1, int(round(frame_period * 1000.0 - elapsed_ms)))
            key = cv2.waitKeyEx(wait_ms) & 0xFF

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), ord("Q"), 27):
                break
            if auto_exit_on_finish and gt.race_finished:
                if finished_wall_t is None:
                    finished_wall_t = time.perf_counter()
                elif (time.perf_counter() - finished_wall_t) >= max(0.0, finish_hold_s):
                    print(f"[ManualGates] Finished all {sim.spec.gate_count} gates in {gt.elapsed_time:.2f}s — exiting.", flush=True)
                    break
            else:
                finished_wall_t = None
            elif key in (ord("r"), ord("R")):
                sim.reset()
                wheel, speed = WHEEL_CENTER, 0.0
            elif key in (ord("t"), ord("T")):
                sim.cycle_floor_theme()
            elif key in (ord("p"), ord("P")):
                sim.cycle_realism_profile()
            elif key in (ord("g"), ord("G")):
                sim.cycle_traffic_light_mode()
            elif key in (ord("h"), ord("H")):
                nxt_diff: GateLayoutDifficulty = "hard" if sim.difficulty == "standard" else "standard"
                sim.regenerate_layout(difficulty=nxt_diff)
                wheel, speed = WHEEL_CENTER, 0.0
            elif key in (ord("n"), ord("N")):
                sim.regenerate_layout(seed=sim.seed + 1)
                wheel, speed = WHEEL_CENTER, 0.0
            elif key in (ord("+"), ord("=")):
                target_speed = min(100.0, target_speed + 10.0)
            elif key in (ord("-"), ord("_")):
                target_speed = max(10.0, target_speed - 10.0)

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive manual driving in the Phase 2 Gate-Arena FPV Simulator.")
    parser.add_argument("--floor", choices=SUPPORTED_FLOOR_THEMES, default="lab_tiles", help="Indoor floor surface theme.")
    parser.add_argument("--difficulty", choices=SUPPORTED_DIFFICULTIES, default="standard", help="Gate layout difficulty.")
    parser.add_argument("--realism", choices=SUPPORTED_REALISM_PROFILES, default="realistic", help="Optics & physics realism profile.")
    parser.add_argument("--light", choices=SUPPORTED_TRAFFIC_LIGHT_MODES, default="auto", help="Start gate traffic light mode.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic arena layout seed.")
    parser.add_argument("--fps", type=float, default=25.0, help="Simulation frame rate.")
    parser.add_argument("--speed", type=float, default=60.0, help="Target manual drive speed %% (10..100).")
    parser.add_argument("--height", type=int, default=450, help="Native viewport height in pixels.")
    parser.add_argument("--auto-exit", action="store_true", help="Automatically close window after finishing Gate 10.")
    args = parser.parse_args()
    run_manual_gate_simulator(
        floor_theme=args.floor,
        difficulty=args.difficulty,
        realism_profile=args.realism,
        traffic_light_mode=args.light,
        seed=args.seed,
        fps=args.fps,
        target_speed=args.speed,
        display_height=args.height,
        auto_exit_on_finish=args.auto_exit,
    )


if __name__ == "__main__":
    main()
