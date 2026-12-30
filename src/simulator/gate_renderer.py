"""High-realism 3D FPV & top-down renderer for the 2x2 m ArUco gate arena inside a 4x4 m room (M8.2).

Upgrades over Phase 1 FpvRenderer:
  - True 3D perspective gate arches with 3 mm cardboard thickness, interlocking base feet,
    randomized per-gate colors, printed gate numbers, checkered finish flags on Gate 10,
    directional face shading, and cast floor shadows.
  - Exact 3D homography rendering of double-sided DICT_4X4_100 ArUco markers with strict
    backface culling (zero front/back bleed-through) and optional glossy glare highlights.
  - Realistic smartphone traffic light beside Gate 1 with glowing Red/Yellow/Green lenses
    and ArUco #60 anchor mounted at the top of the phone.
  - True 3D depth-aware blur (sharp nearby lintels, softly defocused distant gates/markers)
    instead of row-based Y blur.
  - Full radial lens distortion (k1, k2), 3-axis camera vibration jitter (roll/pitch/height),
    RTSP/H.264 chroma + DCT compression artifacts, and 3 indoor floor themes (lab_tiles,
    dark_parquet, white_surface) with 4x4 m perimeter room walls.
  - Forward-compatible `other_cars` parameter for M10 2-car head-to-head FPV rendering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.gates.spec import GateArenaSpec
from src.simulator.gate_arena import (
    ROOM_HALF_SIZE_M,
    ArenaFloorTheme,
    ArenaProp,
    GateArenaLayout,
    GatePose,
    RealismProfile,
    TrafficLightPose,
    TrafficLightState,
)
from src.simulator.renderer import CameraConfig
from src.simulator.track import draw_car_top_sprite


@dataclass(frozen=True)
class GateRealismConfig:
    """Optics, lighting, sensor noise, and RTSP compression realism controls."""

    # Lens & 3D depth optics
    barrel_k1: float = -0.10
    barrel_k2: float = 0.02
    lens_blur_sigma: float = 0.35
    depth_blur_start_m: float = 0.55     # Objects closer than this stay razor-sharp
    depth_blur_max_sigma: float = 1.25   # Progressive extra blur for far gates (~2.0 m)
    motion_blur_scale: float = 1.35

    # 3-axis chassis vibration jitter (applied ONLY while moving, scaled by |speed|)
    roll_jitter_deg: float = 0.08
    pitch_jitter_deg: float = 0.06
    height_jitter_m: float = 0.0004

    # Lighting, cast shadows, and sticker glare
    cast_shadow_alpha: float = 0.28
    sticker_glare_strength: float = 0.16
    floor_glare_strength: float = 0.18
    vignette_strength: float = 0.18
    brightness_jitter: float = 0.025

    # RTSP / H.264 sensor & codec artifacts
    chroma_420: bool = True
    jpeg_artifact_quality: int = 76      # 0 disables DCT compression artifacts; 60-80 mimics H.264/RTSP
    gaussian_noise_std: float = 2.0
    black_frame_prob: float = 0.0

    # Gate construction jitter (+/- deg)
    gate_tilt_deg: float = 1.8

    @classmethod
    def from_profile(cls, profile: RealismProfile) -> GateRealismConfig:
        if profile == "clean":
            return cls(
                barrel_k1=0.0,
                barrel_k2=0.0,
                lens_blur_sigma=0.0,
                depth_blur_start_m=10.0,
                depth_blur_max_sigma=0.0,
                motion_blur_scale=0.0,
                roll_jitter_deg=0.0,
                pitch_jitter_deg=0.0,
                height_jitter_m=0.0,
                cast_shadow_alpha=0.18,
                sticker_glare_strength=0.0,
                floor_glare_strength=0.0,
                vignette_strength=0.0,
                brightness_jitter=0.0,
                chroma_420=False,
                jpeg_artifact_quality=0,
                gaussian_noise_std=0.0,
                black_frame_prob=0.0,
                gate_tilt_deg=0.0,
            )
        if profile == "stress":
            return cls(
                barrel_k1=-0.14,
                barrel_k2=0.035,
                lens_blur_sigma=0.55,
                depth_blur_start_m=0.40,
                depth_blur_max_sigma=1.85,
                motion_blur_scale=2.0,
                roll_jitter_deg=0.18,
                pitch_jitter_deg=0.14,
                height_jitter_m=0.0009,
                cast_shadow_alpha=0.35,
                sticker_glare_strength=0.30,
                floor_glare_strength=0.28,
                vignette_strength=0.26,
                brightness_jitter=0.05,
                chroma_420=True,
                jpeg_artifact_quality=58,
                gaussian_noise_std=3.8,
                black_frame_prob=0.005,
                gate_tilt_deg=2.6,
            )
        # Default "realistic" profile calibrated to mini WiFi FPV RC camera
        return cls()


@dataclass(frozen=True)
class RivalCarVisual:
    """Realistic 3D mini-SUV FPV RC car pose for M10 multi-car rendering (modeled from real car photos)."""

    x: float
    y: float
    heading: float
    marker_id: int = 70
    color_bgr: tuple[int, int, int] = (45, 192, 242)  # Yellow Porsche-style mini SUV default
    show_marker: bool = True                         # Optional ArUco #70/#71 on camera pod rear/sides
    label: str = "CAR"


# --- Cached floor, ceiling, room-wall & marker texture builders ---

_FLOOR_CACHE: dict[tuple[ArenaFloorTheme, int, bool], np.ndarray] = {}
_CEILING_CACHE: dict[int, np.ndarray] = {}
_WALL_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _apply_room_edge_ao(img: np.ndarray, border_frac: float = 0.085, strength: float = 0.22) -> np.ndarray:
    """Apply soft ambient occlusion darkening around the 4x4 m room perimeter where floor meets walls."""
    h, w = img.shape[:2]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    dy = np.minimum(ys, 1.0 - ys) / max(1e-4, border_frac)
    dx = np.minimum(xs, 1.0 - xs) / max(1e-4, border_frac)
    edge = np.minimum(np.clip(dy, 0.0, 1.0)[:, None], np.clip(dx, 0.0, 1.0)[None, :])
    ao = 1.0 - strength * ((1.0 - edge) ** 2)
    return np.clip(img.astype(np.float32) * ao[:, :, None], 0.0, 255.0).astype(np.uint8)


def _add_overhead_floor_sheen(img: np.ndarray, boost: float = 16.0) -> np.ndarray:
    """Bake soft overhead fluorescent light reflection pools matching the 4 ceiling LED fixtures."""
    h, w = img.shape[:2]
    ys = np.linspace(-2.0, 2.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-2.0, 2.0, w, dtype=np.float32)[None, :]
    sheen = np.zeros((h, w), dtype=np.float32)
    for lx in (-0.95, 0.95):
        for ly in (-0.95, 0.95):
            r2 = ((xs - lx) ** 2 + (ys - ly) ** 2) / 0.55
            sheen += np.exp(-r2)
    out = img.astype(np.float32) + (sheen[:, :, None] * float(boost))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _build_floor_texture(theme: ArenaFloorTheme, size_px: int = 1200, *, for_fpv: bool = False) -> np.ndarray:
    """Build and cache a futuristic 4.0 x 4.0 m neon racing arena floor texture."""
    key = (theme, size_px, for_fpv)
    cached = _FLOOR_CACHE.get(key)
    if cached is not None:
        return cached

    rng = np.random.default_rng(1001 if theme == "lab_tiles" else 2002 if theme == "dark_parquet" else 3003)

    if theme == "lab_tiles":
        # Midnight wet cyber-asphalt racing deck with subtle glowing cyan circuit lines & wet reflections
        img = np.full((size_px, size_px, 3), (30, 24, 20), dtype=np.uint8)
        n_tiles = 12
        tile_px = size_px / float(n_tiles)
        for ty in range(n_tiles):
            for tx in range(n_tiles):
                x1, y1 = int(round(tx * tile_px)), int(round(ty * tile_px))
                x2, y2 = int(round((tx + 1) * tile_px)), int(round((ty + 1) * tile_px))
                delta = int(rng.integers(-4, 5))
                col = (max(14, 30 + delta), max(12, 24 + delta), max(10, 20 + delta))
                cv2.rectangle(img, (x1, y1), (x2, y2), col, thickness=-1)
        # Subtle asphalt wet micro-grain
        speckle = rng.normal(0.0, 2.4, size=(size_px, size_px, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + speckle, 0, 255).astype(np.uint8)

        # Subtle glowing neon-blue cyber grid seams across the dark wet racing floor
        grid_col = (74, 52, 22) if for_fpv else (68, 48, 22)
        grid_t = 2 if for_fpv else 1
        for i in range(1, n_tiles):
            p = int(round(i * tile_px))
            cv2.line(img, (p, 0), (p, size_px), grid_col, grid_t)
            cv2.line(img, (0, p), (size_px, p), grid_col, grid_t)

        # Glowing cyan/blue LED perimeter curb strips near the 4x4 m stadium walls
        pad = int(round(size_px * 0.032))
        glow_edge = np.zeros_like(img, dtype=np.uint8)
        cv2.rectangle(glow_edge, (pad, pad), (size_px - pad, size_px - pad), (255, 195, 35), max(4, size_px // 180))
        glow_blur = cv2.GaussianBlur(glow_edge, (21, 21), 6.0)
        img = cv2.addWeighted(img, 1.0, glow_blur, 0.55, 0.0)
        cv2.rectangle(img, (pad, pad), (size_px - pad, size_px - pad), (255, 232, 130), max(2, size_px // 420))

        # Cool cyan overhead stadium light sheen pools on the wet asphalt
        ys = np.linspace(-2.0, 2.0, size_px, dtype=np.float32)[:, None]
        xs = np.linspace(-2.0, 2.0, size_px, dtype=np.float32)[None, :]
        sheen = np.zeros((size_px, size_px), dtype=np.float32)
        for lx in (-0.95, 0.95):
            for ly in (-0.95, 0.95):
                sheen += np.exp(-(((xs - lx) ** 2 + (ys - ly) ** 2) / 0.58))
        boost = np.array([28.0, 18.0, 8.0], dtype=np.float32) * (1.0 if for_fpv else 0.55)
        img = np.clip(img.astype(np.float32) + sheen[:, :, None] * boost[None, None, :], 0, 255).astype(np.uint8)
        img = _apply_room_edge_ao(img, border_frac=0.07, strength=0.22 if for_fpv else 0.12)
        if for_fpv:
            img = cv2.GaussianBlur(img, (3, 3), 0.65)

    elif theme == "dark_parquet":
        # Synthwave / Outrun deep midnight-indigo grid deck with dual cyan & magenta racing strips
        img = np.full((size_px, size_px, 3), (32, 16, 26), dtype=np.uint8)
        noise = rng.normal(0.0, 1.8, size=(size_px, size_px, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        n_grid = 16
        step = size_px / float(n_grid)
        for i in range(1, n_grid):
            p = int(round(i * step))
            col_v = (92, 46, 62) if (i % 2 == 0) else (62, 34, 44)
            col_h = (88, 62, 26) if (i % 2 == 0) else (54, 40, 22)
            cv2.line(img, (p, 0), (p, size_px), col_v, 2 if for_fpv else 1)
            cv2.line(img, (0, p), (size_px, p), col_h, 2 if for_fpv else 1)
        pad = int(round(size_px * 0.032))
        glow_edge = np.zeros_like(img, dtype=np.uint8)
        cv2.rectangle(glow_edge, (pad, pad), (size_px - pad, size_px - pad), (215, 75, 245), max(4, size_px // 180))
        glow_blur = cv2.GaussianBlur(glow_edge, (21, 21), 6.0)
        img = cv2.addWeighted(img, 1.0, glow_blur, 0.55, 0.0)
        cv2.rectangle(img, (pad, pad), (size_px - pad, size_px - pad), (245, 165, 255), max(2, size_px // 420))
        img = _add_overhead_floor_sheen(img, boost=9.0 if for_fpv else 4.0)
        img = _apply_room_edge_ao(img, border_frac=0.08, strength=0.22 if for_fpv else 0.12)
        if for_fpv:
            img = cv2.GaussianBlur(img, (3, 3), 0.70)

    else:  # white_surface
        # Sleek Tron ice-white luminous circuit deck with electric-cyan grid seams & border LEDs
        img = np.full((size_px, size_px, 3), (236, 228, 218), dtype=np.uint8)
        noise = rng.normal(0.0, 1.5, size=(size_px, size_px, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        step = size_px // 8
        for i in range(1, 8):
            p = i * step
            cv2.line(img, (p, 0), (p, size_px), (225, 198, 156), 2)
            cv2.line(img, (0, p), (size_px, p), (225, 198, 156), 2)
        pad = int(round(size_px * 0.032))
        cv2.rectangle(img, (pad, pad), (size_px - pad, size_px - pad), (248, 185, 45), max(3, size_px // 260))
        img = _add_overhead_floor_sheen(img, boost=10.0 if for_fpv else 4.0)
        img = _apply_room_edge_ao(img, border_frac=0.09, strength=0.16 if for_fpv else 0.10)
        img = cv2.GaussianBlur(img, (3, 3), 0.7)

    _FLOOR_CACHE[key] = img
    return img


def _build_ceiling_texture(size_px: int = 512) -> np.ndarray:
    """Build and cache a dark cyberpunk night-sky racing arena dome with glowing neon stadium light bars."""
    cached = _CEILING_CACHE.get(size_px)
    if cached is not None:
        return cached

    rng = np.random.default_rng(7711)
    img = np.full((size_px, size_px, 3), (24, 16, 12), dtype=np.uint8)

    # Subtle dark stadium truss / overhead cyber-grid rafters
    n_grid = 8
    step = size_px / float(n_grid)
    for i in range(1, n_grid):
        p = int(round(i * step))
        cv2.line(img, (p, 0), (p, size_px), (42, 28, 20), 2)
        cv2.line(img, (0, p), (size_px, p), (42, 28, 20), 2)

    # Faint distant stars / atmospheric night-arena dust specks
    for _ in range(90):
        sx = int(rng.integers(8, size_px - 8))
        sy = int(rng.integers(8, size_px - 8))
        b = int(rng.integers(90, 175))
        cv2.circle(img, (sx, sy), 1, (b, int(b * 0.9), int(b * 0.78)), -1)

    # 4 sleek glowing electric-cyan & violet stadium LED light bars with soft atmospheric bloom
    halo = np.zeros_like(img, dtype=np.float32)
    pw = int(round(size_px * 0.24))
    ph = int(round(size_px * 0.032))
    bars = (
        (0.26, 0.26, (255, 200, 40)),
        (0.74, 0.26, (255, 200, 40)),
        (0.26, 0.74, (235, 110, 245)),
        (0.74, 0.74, (255, 200, 40)),
    )
    for cx_f, cy_f, col in bars:
        cx_p, cy_p = int(round(cx_f * size_px)), int(round(cy_f * size_px))
        cv2.rectangle(halo, (cx_p - pw, cy_p - ph * 2), (cx_p + pw, cy_p + ph * 2), tuple(float(c) for c in col), -1)
    halo = cv2.GaussianBlur(halo, (61, 61), 18.0)
    img = np.clip(img.astype(np.float32) + halo * 0.45, 0, 255).astype(np.uint8)

    for cx_f, cy_f, col in bars:
        cx_p, cy_p = int(round(cx_f * size_px)), int(round(cy_f * size_px))
        cv2.rectangle(img, (cx_p - pw // 2, cy_p - ph // 2), (cx_p + pw // 2, cy_p + ph // 2), col, -1)
        cv2.rectangle(
            img,
            (cx_p - pw // 2 + 3, cy_p - max(1, ph // 4)),
            (cx_p + pw // 2 - 3, cy_p + max(1, ph // 4)),
            (255, 250, 235),
            -1,
        )

    img = _apply_room_edge_ao(img, border_frac=0.14, strength=0.30)
    _CEILING_CACHE[size_px] = img
    return img


def _build_wall_textures(tex_w: int = 960, tex_h: int = 280) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build and cache 4 cyberpunk neon-city racing stadium perimeter walls (N, E, S, W) with side lights."""
    cached = _WALL_CACHE.get(tex_w)
    if cached is not None:
        return cached

    rng = np.random.default_rng(4042)
    walls: list[np.ndarray] = []
    barrier_h = int(round(tex_h * 0.24))
    y_barrier = tex_h - barrier_h

    wall_configs = (
        ("NEON GRAND PRIX", "SECTOR 01 // HYPER", (255, 205, 45), (215, 75, 245)),
        ("APEX SPEEDWAY", "SECTOR 02 // NITRO", (255, 195, 35), (60, 210, 255)),
        ("CYBER CIRCUIT", "SECTOR 03 // BOOST", (235, 95, 245), (255, 205, 45)),
        ("OVERDRIVE ARENA", "SECTOR 04 // FINAL", (255, 215, 55), (235, 95, 245)),
    )

    for idx, (title_txt, sub_txt, pri_neon, sec_neon) in enumerate(wall_configs):
        # 1. Night-city atmospheric gradient sky (deep midnight blue-black at top -> glowing cyan mist near horizon)
        w_img = np.zeros((tex_h, tex_w, 3), dtype=np.uint8)
        ys = np.linspace(0.0, 1.0, tex_h, dtype=np.float32)[:, None]
        sky_b = np.clip(22.0 + 38.0 * (ys ** 1.4), 0, 255)
        sky_g = np.clip(14.0 + 26.0 * (ys ** 1.5), 0, 255)
        sky_r = np.clip(12.0 + 18.0 * (ys ** 1.6), 0, 255)
        w_img[:, :, 0] = sky_b.astype(np.uint8)
        w_img[:, :, 1] = sky_g.astype(np.uint8)
        w_img[:, :, 2] = sky_r.astype(np.uint8)

        # 2. Distant futuristic skyscraper skyline silhouettes with glowing neon windows
        bx = 0
        while bx < tex_w:
            bw = int(rng.integers(max(18, tex_w // 28), max(38, tex_w // 12)))
            bh = int(rng.integers(int(tex_h * 0.25), int(tex_h * 0.72)))
            by_top = max(8, y_barrier - bh)
            b_col = (
                int(rng.integers(24, 38)),
                int(rng.integers(18, 28)),
                int(rng.integers(16, 26)),
            )
            cv2.rectangle(w_img, (bx, by_top), (min(tex_w, bx + bw - 3), y_barrier), b_col, -1)
            # Subtle rooftop neon edge light on taller towers
            if bh > int(tex_h * 0.45):
                roof_c = pri_neon if (bx % 2 == 0) else sec_neon
                cv2.line(w_img, (bx + 2, by_top), (min(tex_w - 1, bx + bw - 5), by_top), _shade_color(roof_c, 0.75), 2)
            # Lit skyscraper window rows
            for wy in range(by_top + 8, y_barrier - 8, 9):
                for wx in range(bx + 5, min(tex_w - 4, bx + bw - 7), 8):
                    if float(rng.random()) < 0.34:
                        win_c = (245, 225, 130) if float(rng.random()) < 0.72 else (140, 195, 255)
                        cv2.rectangle(w_img, (wx, wy), (wx + 3, wy + 4), win_c, -1)
            bx += bw

        # 3. Elevated cyber-highway overpass silhouette spanning across background (matching reference images!)
        ov_y = int(tex_h * (0.52 + 0.04 * (idx % 2)))
        cv2.rectangle(w_img, (0, ov_y), (tex_w, ov_y + 9), (26, 22, 20), -1)
        cv2.line(w_img, (0, ov_y + 1), (tex_w, ov_y + 1), _shade_color(pri_neon, 0.55), 1)
        for px_col in range(tex_w // 10, tex_w, tex_w // 5):
            cv2.rectangle(w_img, (px_col - 5, ov_y + 9), (px_col + 5, y_barrier), (20, 18, 18), -1)

        # 4. Glowing holographic stadium billboard in center of each wall
        glow_layer = np.zeros_like(w_img, dtype=np.uint8)
        bb_x1, bb_y1 = int(tex_w * 0.27), int(tex_h * 0.14)
        bb_x2, bb_y2 = int(tex_w * 0.73), int(tex_h * 0.48)
        cv2.rectangle(w_img, (bb_x1, bb_y1), (bb_x2, bb_y2), (16, 14, 22), -1)
        cv2.rectangle(glow_layer, (bb_x1, bb_y1), (bb_x2, bb_y2), pri_neon, 4)
        cv2.rectangle(w_img, (bb_x1, bb_y1), (bb_x2, bb_y2), pri_neon, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        s_t = (tex_w / 640.0) * 0.62
        s_s = (tex_w / 640.0) * 0.40
        (tw1, th1), _ = cv2.getTextSize(title_txt, font, s_t, 2)
        (tw2, _), _ = cv2.getTextSize(sub_txt, font, s_s, 1)
        tx1 = (bb_x1 + bb_x2 - tw1) // 2
        ty1 = bb_y1 + int((bb_y2 - bb_y1) * 0.52)
        tx2 = (bb_x1 + bb_x2 - tw2) // 2
        ty2 = bb_y1 + int((bb_y2 - bb_y1) * 0.84)
        cv2.putText(glow_layer, title_txt, (tx1, ty1), font, s_t, pri_neon, 3, cv2.LINE_AA)
        cv2.putText(w_img, title_txt, (tx1, ty1), font, s_t, (255, 250, 232), 2, cv2.LINE_AA)
        cv2.putText(w_img, sub_txt, (tx2, ty2), font, s_s, sec_neon, 1, cv2.LINE_AA)

        # 5. Spaced glowing roadside neon streetlamps / stadium floodlight poles along the wall
        n_lamps = 6
        for li in range(n_lamps):
            lx = int(round((li + 0.5) * tex_w / float(n_lamps)))
            lamp_top = int(tex_h * 0.10)
            cv2.line(w_img, (lx, lamp_top), (lx, y_barrier), (48, 52, 62), 3)
            # Glowing horizontal LED light head at top of pole
            cv2.rectangle(glow_layer, (lx - 14, lamp_top - 4), (lx + 14, lamp_top + 6), pri_neon, -1)
            cv2.rectangle(w_img, (lx - 10, lamp_top - 2), (lx + 10, lamp_top + 3), (255, 252, 240), -1)
            # Vertical glowing side-marker LED accent bar along each pole
            cv2.line(glow_layer, (lx, y_barrier - 34), (lx, y_barrier - 6), sec_neon, 4)
            cv2.line(w_img, (lx, y_barrier - 34), (lx, y_barrier - 6), (255, 240, 250), 1)

        # 6. Brushed dark steel-blue trackside racing barrier wall + dual glowing neon side light strips + chevrons
        cv2.rectangle(w_img, (0, y_barrier), (tex_w, tex_h), (108, 92, 76), -1)
        # Upper barrier glowing neon strip
        cv2.line(glow_layer, (0, y_barrier + 3), (tex_w, y_barrier + 3), pri_neon, 6)
        cv2.line(w_img, (0, y_barrier + 3), (tex_w, y_barrier + 3), (255, 248, 225), 2)
        # Lower floor-level neon curb strip
        cv2.line(glow_layer, (0, tex_h - 6), (tex_w, tex_h - 6), sec_neon, 5)
        cv2.line(w_img, (0, tex_h - 6), (tex_w, tex_h - 6), (255, 230, 245), 2)

        # Glowing racing chevron arrows along the lower barrier
        cy_bar = (y_barrier + tex_h) // 2
        chev_h = max(6, barrier_h // 4)
        for cx_c in range(24, tex_w - 24, 48):
            pts_c = np.array(
                [[cx_c - 7, cy_bar - chev_h], [cx_c + 5, cy_bar], [cx_c - 7, cy_bar + chev_h]],
                dtype=np.int32,
            )
            cv2.polylines(glow_layer, [pts_c], False, pri_neon, 3, cv2.LINE_AA)
            cv2.polylines(w_img, [pts_c], False, (255, 242, 200), 1, cv2.LINE_AA)

        # Composite crisp neon bloom into wall texture once + apply subtle atmospheric night mist so foreground gates pop!
        glow_blur = cv2.GaussianBlur(glow_layer, (19, 19), 5.5)
        w_img = cv2.addWeighted(w_img, 0.72, glow_blur, 0.52, 0.0)
        # Soft dark-blue atmospheric depth haze keeps distant walls moody & cinematic
        mist = np.full_like(w_img, (26, 20, 14), dtype=np.uint8)
        w_img = cv2.addWeighted(w_img, 0.84, mist, 0.16, 0.0)
        walls.append(w_img)

    out = (walls[0], walls[1], walls[2], walls[3])
    _WALL_CACHE[tex_w] = out
    return out


def _render_aruco_sticker_bgr(
    aruco_dict: cv2.aruco.Dictionary,
    marker_id: int,
    marker_px: int = 96,
    quiet_px: int = 16,
    border_bits: int = 1,
) -> np.ndarray:
    """Render a crisp BGR ArUco marker surrounded by a pure-white quiet zone."""
    gray = cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), int(marker_px), borderBits=int(border_bits))
    full = np.full((marker_px + 2 * quiet_px, marker_px + 2 * quiet_px), 255, dtype=np.uint8)
    full[quiet_px : quiet_px + marker_px, quiet_px : quiet_px + marker_px] = gray
    return cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)


def _render_checkered_flag_bgr(cols: int = 6, rows: int = 4, cell_px: int = 14) -> np.ndarray:
    """Render a crisp black-and-white checkered racing finish flag texture."""
    h, w = rows * cell_px, cols * cell_px
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[r * cell_px : (r + 1) * cell_px, c * cell_px : (c + 1) * cell_px] = (20, 22, 26)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (40, 42, 46), 2)
    return img


def _render_number_badge_bgr(gate_number: int) -> np.ndarray:
    """Render a crisp high-contrast gate number plate ('1'..'10') for warping onto the gate lintel."""
    w, h = 96, 64
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.rectangle(img, (1, 1), (w - 2, h - 2), (24, 28, 34), 3)
    txt = str(gate_number)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.65 if len(txt) == 1 else 1.35
    (tw, th), _ = cv2.getTextSize(txt, font, scale, 4)
    cv2.putText(img, txt, ((w - tw) // 2, (h + th) // 2 - 2), font, scale, (18, 22, 28), 4, cv2.LINE_AA)
    return img


def _render_hologram_banner_bgr(
    gate_number: int,
    *,
    is_finish: bool = False,
    color_bgr: tuple[int, int, int] = (255, 228, 70),
) -> np.ndarray:
    """Pre-render a crisp transparent-black holographic header ('CHECKPOINT // GATE 0X') for circular portals."""
    w, h = 320, 96
    img = np.zeros((h, w, 3), dtype=np.uint8)
    line1 = "FINISH LINE" if is_finish else "CHECKPOINT"
    line2 = f"// GATE {gate_number:02d}"
    accent = (min(255, color_bgr[0] // 2 + 40), min(255, color_bgr[1] // 2 + 40), min(255, color_bgr[2] // 2 + 40))
    cv2.line(img, (18, 12), (w - 18, 12), accent, 1, cv2.LINE_AA)
    cv2.line(img, (18, h - 10), (w - 18, h - 10), accent, 1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w1, _), _ = cv2.getTextSize(line1, font, 0.70, 2)
    (w2, _), _ = cv2.getTextSize(line2, font, 0.94, 2)
    cv2.putText(img, line1, ((w - w1) // 2, 38), font, 0.70, color_bgr, 2, cv2.LINE_AA)
    cv2.putText(img, line2, ((w - w2) // 2, 76), font, 0.94, (255, 250, 225), 2, cv2.LINE_AA)
    if is_finish:
        sq = 8
        for side_x in (14, w - 38):
            for r in range(6):
                for c in range(3):
                    col = (245, 248, 255) if (r + c) % 2 == 0 else (30, 32, 38)
                    cv2.rectangle(img, (side_x + c * sq, 22 + r * sq), (side_x + (c + 1) * sq, 22 + (r + 1) * sq), col, -1)
    return img


def _render_traffic_light_face_bgr(
    state: TrafficLightState,
    anchor_sticker: np.ndarray,
) -> np.ndarray:
    """Render futuristic neon racing start gantry screen (glowing cyan rim + top ArUco #60 + 3 glowing lenses)."""
    w, h = 160, 320
    img = np.full((h, w, 3), (14, 16, 22), dtype=np.uint8)
    # Glowing cyan cyber-carbon frame
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (255, 200, 40), 3)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (140, 95, 25), 1)

    # Top anti-bloom ArUco #60 card (120x120 at (20, 8), 75% width, matching /traffic-light HTML exactly)
    sticker_sz = 120
    sx1 = (w - sticker_sz) // 2
    sy1 = 8
    resized_anchor = cv2.resize(anchor_sticker, (sticker_sz, sticker_sz), interpolation=cv2.INTER_AREA)
    img[sy1 : sy1 + sticker_sz, sx1 : sx1 + sticker_sz] = resized_anchor

    # Traffic light display housing below the ArUco card (y=136..310, matching /traffic-light HTML)
    tl_top = 136
    tl_bot = 310
    cv2.rectangle(img, (20, tl_top), (w - 20, tl_bot), (10, 12, 18), thickness=-1)
    cv2.rectangle(img, (20, tl_top), (w - 20, tl_bot), (220, 160, 35), thickness=2)

    # Subtle diagonal glass reflection sheen across the OLED display background
    sheen_poly = np.array([[22, tl_top + 2], [92, tl_top + 2], [44, tl_bot - 2], [22, tl_bot - 2]], dtype=np.int32)
    sheen_layer = img.copy()
    cv2.fillConvexPoly(sheen_layer, sheen_poly, (36, 44, 58))
    cv2.addWeighted(sheen_layer, 0.28, img, 0.72, 0.0, dst=img)

    cx = w // 2
    ys = (170, 223, 276)
    radius = 23

    lamps = (
        ("red", ys[0], (30, 32, 255), (20, 22, 60)),
        ("yellow", ys[1], (25, 225, 255), (16, 48, 60)),
        ("green", ys[2], (45, 245, 55), (18, 54, 22)),
    )
    for name, cy_l, lit_col, dim_col in lamps:
        # Subtle recessed lens bezel ring
        cv2.circle(img, (cx, cy_l), radius + 3, (32, 36, 44), thickness=2, lineType=cv2.LINE_AA)
        if state == name:
            # Soft glowing halo around active traffic light lens
            halo = np.zeros_like(img)
            cv2.circle(halo, (cx, cy_l), int(radius * 1.75), lit_col, thickness=-1)
            halo = cv2.GaussianBlur(halo, (35, 35), 10.0)
            img = cv2.addWeighted(img, 1.0, halo, 0.68, 0.0)
            cv2.circle(img, (cx, cy_l), radius, lit_col, thickness=-1, lineType=cv2.LINE_AA)
            # Bright specular LED core + tiny glass glint
            cv2.circle(img, (cx, cy_l), int(radius * 0.52), (228, 252, 255) if name != "red" else (186, 200, 255), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(img, (cx - radius // 3, cy_l - radius // 3), max(2, radius // 5), (248, 252, 255), thickness=-1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(img, (cx, cy_l), radius, dim_col, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(img, (cx, cy_l), radius, (44, 48, 56), thickness=1, lineType=cv2.LINE_AA)

    return img


def _shade_color(bgr: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(255, round(bgr[0] * factor)))),
        int(max(0, min(255, round(bgr[1] * factor)))),
        int(max(0, min(255, round(bgr[2] * factor)))),
    )


class GateArenaRenderer:
    """High-realism 3D FPV & top-down renderer for Phase 2 ArUco gate racing."""

    def __init__(
        self,
        spec: GateArenaSpec,
        *,
        camera: CameraConfig | None = None,
        realism: GateRealismConfig | None = None,
        floor_theme: ArenaFloorTheme = "lab_tiles",
        seed: int | None = None,
    ) -> None:
        self.spec = spec
        self.camera = camera or CameraConfig()
        self.realism = realism or GateRealismConfig()
        self.floor_theme: ArenaFloorTheme = floor_theme
        self._rng = np.random.default_rng(seed)

        w, h = self.camera.width, self.camera.height
        self.fx = (w * 0.5) / math.tan(math.radians(self.camera.fov_h_deg) * 0.5)
        self.fy = self.fx
        self.cx = w * 0.5
        self.cy = h * 0.5
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        # Light direction (overhead slightly angled for natural cardboard shading & cast shadows)
        ld = np.array([0.32, -0.24, 0.92], dtype=np.float64)
        self._light_dir = ld / float(np.linalg.norm(ld))

        # Pre-generate crisp ArUco textures for all gate markers + reserved utility markers
        aruco_dict = spec.aruco.get_dictionary()
        self._marker_textures: dict[int, np.ndarray] = {}
        for g in spec.build_gates():
            for m in g.markers:
                q_px = max(6, int(round(96.0 * (m.quiet_zone_mm / max(1.0, m.size_mm)))))
                self._marker_textures[m.marker_id] = _render_aruco_sticker_bgr(
                    aruco_dict, m.marker_id, marker_px=96, quiet_px=q_px, border_bits=spec.aruco.border_bits
                )
        for rid in spec.reserved_ids().values():
            if rid == spec.aruco.traffic_light_anchor_id:
                # 1.2-bit quiet zone (24px around 120px 6x6 marker -> 1/7 quiet, 5/7 inner marker, matching /traffic-light)
                self._marker_textures[rid] = _render_aruco_sticker_bgr(
                    aruco_dict, rid, marker_px=120, quiet_px=24, border_bits=spec.aruco.border_bits
                )
            else:
                self._marker_textures[rid] = _render_aruco_sticker_bgr(
                    aruco_dict, rid, marker_px=96, quiet_px=12, border_bits=spec.aruco.border_bits
                )

        self._number_textures: dict[int, np.ndarray] = {
            g.gate_number: _render_number_badge_bgr(g.gate_number) for g in spec.build_gates()
        }
        self._hologram_banners: dict[int, np.ndarray] = {
            g.gate_number: _render_hologram_banner_bgr(
                g.gate_number,
                is_finish=(g.role == "finish"),
                color_bgr=(90, 232, 255) if g.role == "finish" else (255, 228, 70),
            )
            for g in spec.build_gates()
        }
        self._arch_outer_l, self._arch_inner_l, self._ring1_l, self._ring2_l = self._build_circular_arch_curves(n_arc=20)
        self._pad_left_l = self._build_floor_pad_ring(cx=-spec.geometry.pillar_center_x_mm / 1000.0)
        self._pad_right_l = self._build_floor_pad_ring(cx=+spec.geometry.pillar_center_x_mm / 1000.0)
        self._flag_texture = _render_checkered_flag_bgr(spec.finish_flag_cols, spec.finish_flag_rows)
        self._traffic_light_textures: dict[TrafficLightState, np.ndarray] = {
            st: _render_traffic_light_face_bgr(st, self._marker_textures[spec.aruco.traffic_light_anchor_id])
            for st in ("red", "yellow", "green")
        }

        self._build_optics_luts()
        # Precompute reusable float32 pixel grids & floor glare LUT for fast SIMD rendering
        self._us_f32 = np.arange(w, dtype=np.float32)[None, :]
        self._vs_f32 = np.arange(h, dtype=np.float32)[:, None]
        self._k_inv = np.linalg.inv(self.K)
        gy = np.abs(np.arange(h, dtype=np.float32) - (h * 0.64)) / (h * 0.16)
        gx = np.abs(np.arange(w, dtype=np.float32) - (w * 0.52)) / (w * 0.34)
        self._floor_glare_blob = np.exp(-(gy[:, None] ** 2 + gx[None, :] ** 2)).astype(np.float32)

    def set_realism(self, realism: GateRealismConfig) -> None:
        self.realism = realism
        self._build_optics_luts()

    def set_floor_theme(self, theme: ArenaFloorTheme) -> None:
        self.floor_theme = theme

    def _build_optics_luts(self) -> None:
        w, h = self.camera.width, self.camera.height
        # Precompute (k1, k2) radial lens distortion remap LUT
        k1 = float(self.realism.barrel_k1)
        k2 = float(self.realism.barrel_k2)
        self._dist_map1: np.ndarray | None = None
        self._dist_map2: np.ndarray | None = None
        if abs(k1) > 1e-5 or abs(k2) > 1e-5:
            xs = (np.arange(w, dtype=np.float32) - self.cx) / max(1.0, self.cx)
            ys = (np.arange(h, dtype=np.float32) - self.cy) / max(1.0, self.cy)
            gx, gy = np.meshgrid(xs, ys)
            r2 = gx * gx + gy * gy
            # Keep corners inside valid frame without black border artifacts
            edge_r2 = 1.15
            edge_factor = 1.0 + k1 * edge_r2 + k2 * (edge_r2 ** 2)
            edge_scale = (1.0 / edge_factor) if edge_factor < 1.0 else 1.0
            factor = (1.0 + k1 * r2 + k2 * (r2 * r2)) * edge_scale
            map_x = (gx * factor * self.cx + self.cx).astype(np.float32)
            map_y = (gy * factor * self.cy + self.cy).astype(np.float32)
            self._dist_map1, self._dist_map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

        # Vignette LUT
        self._vignette_u8: np.ndarray | None = None
        if self.realism.vignette_strength > 1e-4:
            nx = (np.arange(w, dtype=np.float32) - self.cx) / max(1.0, self.cx)
            ny = (np.arange(h, dtype=np.float32) - self.cy) / max(1.0, self.cy)
            r2 = (nx[None, :] ** 2) + (ny[:, None] ** 2)
            vig = np.clip(1.0 - float(self.realism.vignette_strength) * 0.5 * r2, 0.55, 1.0)
            self._vignette_u8 = cv2.cvtColor(np.round(vig * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # Pre-baked CMOS grain pool
        self._noise_pool: list[np.ndarray] = []
        if self.realism.gaussian_noise_std > 0.0:
            for _ in range(8):
                n = np.round(self._rng.normal(0.0, self.realism.gaussian_noise_std, size=(h, w, 3))).astype(np.int16)
                self._noise_pool.append(n)

    def _camera_matrices(
        self,
        car_x: float,
        car_y: float,
        heading: float,
        pitch_deg: float,
        roll_rad: float,
        cam_height_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (R_world_to_cam 3x3, cam_origin_world 3,) for exact 3D projection."""
        c, s = math.cos(heading), math.sin(heading)
        # Unpitched camera basis in world coords:
        #   xc = right = (-s, c, 0)
        #   yc = down  = (0, 0, -1)
        #   zc = fwd   = (c, s, 0)
        r_base = np.array(
            [
                [-s, c, 0.0],
                [0.0, 0.0, -1.0],
                [c, s, 0.0],
            ],
            dtype=np.float64,
        )
        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        r_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_wc = r_roll @ r_pitch @ r_base
        cam_pos = np.array([car_x, car_y, cam_height_m], dtype=np.float64)
        return r_wc, cam_pos

    def _project_points(
        self,
        pts_world: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) world points -> (uv (N, 2), zc (N,))."""
        cam_pts = (pts_world - cam_pos[None, :]) @ r_wc.T
        zc = cam_pts[:, 2]
        safe_z = np.where(zc > 0.015, zc, 0.015)
        u = self.fx * (cam_pts[:, 0] / safe_z) + self.cx
        v = self.fy * (cam_pts[:, 1] / safe_z) + self.cy
        return np.stack([u, v], axis=-1), zc

    @staticmethod
    def _clip_polygon_near_plane(cam_pts: np.ndarray, z_near: float = 0.025) -> np.ndarray | None:
        """Sutherland-Hodgman clip of a 3D camera-space polygon against zc >= z_near."""
        n = len(cam_pts)
        if n < 3:
            return None
        if np.all(cam_pts[:, 2] >= z_near):
            return cam_pts
        if np.all(cam_pts[:, 2] < z_near):
            return None

        out: list[np.ndarray] = []
        for i in range(n):
            p1 = cam_pts[i]
            p2 = cam_pts[(i + 1) % n]
            in1 = p1[2] >= z_near
            in2 = p2[2] >= z_near
            if in1:
                out.append(p1)
            if in1 != in2:
                denom = float(p2[2] - p1[2])
                t = (z_near - float(p1[2])) / denom if abs(denom) > 1e-9 else 0.0
                out.append(p1 + t * (p2 - p1))
        if len(out) < 3:
            return None
        return np.asarray(out, dtype=np.float64)

    def _draw_3d_polygon(
        self,
        canvas: np.ndarray,
        pts_world: np.ndarray,
        color_bgr: tuple[int, int, int],
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        outline_bgr: tuple[int, int, int] | None = None,
        alpha: float = 1.0,
    ) -> None:
        cam_pts = (pts_world - cam_pos[None, :]) @ r_wc.T
        clipped = self._clip_polygon_near_plane(cam_pts)
        if clipped is None:
            return
        u = self.fx * (clipped[:, 0] / clipped[:, 2]) + self.cx
        v = self.fy * (clipped[:, 1] / clipped[:, 2]) + self.cy
        w, h = canvas.shape[1], canvas.shape[0]
        if float(np.max(u)) < 0 or float(np.min(u)) >= w or float(np.max(v)) < 0 or float(np.min(v)) >= h:
            return
        poly = np.round(np.stack([u, v], axis=-1)).astype(np.int32)
        if alpha >= 0.999:
            cv2.fillPoly(canvas, [poly], color_bgr, lineType=cv2.LINE_AA)
            if outline_bgr is not None:
                cv2.polylines(canvas, [poly], True, outline_bgr, 1, lineType=cv2.LINE_AA)
        else:
            x1 = max(0, int(np.min(poly[:, 0])))
            y1 = max(0, int(np.min(poly[:, 1])))
            x2 = min(w, int(np.max(poly[:, 0])) + 1)
            y2 = min(h, int(np.max(poly[:, 1])) + 1)
            if x2 <= x1 or y2 <= y1:
                return
            roi = canvas[y1:y2, x1:x2]
            overlay = roi.copy()
            shifted = poly - np.array([[x1, y1]], dtype=np.int32)
            cv2.fillPoly(overlay, [shifted], color_bgr, lineType=cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _warp_3d_quad(
        self,
        canvas: np.ndarray,
        texture: np.ndarray,
        quad_world: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        shade: float = 1.0,
        glare_amount: float = 0.0,
        depth_blur_sigma: float = 0.0,
    ) -> None:
        """Perspective-warp a rectangular texture onto a 4-corner (TL, TR, BR, BL) world quad."""
        uv, zc = self._project_points(quad_world, r_wc, cam_pos)
        if float(np.min(zc)) <= 0.03:
            return
        h, w = canvas.shape[:2]
        x1 = max(0, int(math.floor(float(np.min(uv[:, 0])))) - 1)
        y1 = max(0, int(math.floor(float(np.min(uv[:, 1])))) - 1)
        x2 = min(w, int(math.ceil(float(np.max(uv[:, 0])))) + 2)
        y2 = min(h, int(math.ceil(float(np.max(uv[:, 1])))) + 2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 3:
            return

        # Pre-apply realistic shading & glossy glare in fast C++ SIMD
        tex = texture
        if abs(shade - 1.0) > 0.015 or glare_amount > 0.01:
            # Linear brightness/contrast lift mimics directional light + specular sheen in 1 C++ SIMD call
            alpha_s = float(shade) * (1.0 - 0.65 * float(glare_amount))
            beta_s = 255.0 * 0.65 * float(glare_amount)
            tex = cv2.convertScaleAbs(tex, alpha=alpha_s, beta=beta_s)

        th_t, tw_t = tex.shape[:2]
        src = np.array([[0, 0], [tw_t - 1, 0], [tw_t - 1, th_t - 1], [0, th_t - 1]], dtype=np.float32)
        dst = (uv - np.array([[x1, y1]], dtype=np.float64)).astype(np.float32)

        h_mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            tex,
            h_mat,
            (bw, bh),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_REPLICATE,
        )

        if depth_blur_sigma > 0.20 and bw >= 5 and bh >= 5:
            k_scr = max(3, int(round(depth_blur_sigma * 2.5)) | 1)
            warped = cv2.GaussianBlur(warped, (k_scr, k_scr), sigmaX=depth_blur_sigma * 0.70)

        mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 255)
        roi = canvas[y1:y2, x1:x2]
        cv2.copyTo(warped, mask, roi)

    def _depth_blur_for_distance(self, dist_m: float) -> float:
        if self.realism.depth_blur_max_sigma <= 0.05:
            return 0.0
        if dist_m <= self.realism.depth_blur_start_m:
            return 0.0
        frac = min(1.0, (dist_m - self.realism.depth_blur_start_m) / 1.45)
        return float(self.realism.depth_blur_max_sigma * (frac ** 1.25))

    def _render_floor_and_room_walls(
        self,
        canvas: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        room_half: float,
    ) -> None:
        """Render the 4x4 m anti-aliased floor, 3D acoustic ceiling with LED lights, and textured 4x4 m lab walls."""
        w, h = canvas.shape[1], canvas.shape[0]
        wall_h = 1.15
        world_span = 2.0 * room_half

        # Compute per-pixel vertical ray direction to split below-horizon (floor) and above-horizon (ceiling)
        world_z_coeffs = (r_wc[:, 2] @ self._k_inv).astype(np.float32)
        ray_z = world_z_coeffs[0] * self._us_f32 + world_z_coeffs[1] * self._vs_f32 + world_z_coeffs[2]
        floor_mask = ray_z < -1e-4

        # Fast horizon row bounds so ceiling only warps top band and floor only warps bottom band!
        floor_rows = np.any(floor_mask, axis=1)
        ceil_rows = np.any(~floor_mask, axis=1)
        y_floor_min = int(np.argmax(floor_rows)) if np.any(floor_rows) else h
        y_ceil_max = int(h - np.argmax(ceil_rows[::-1])) if np.any(ceil_rows) else 0

        # 1. Textured 3D acoustic ceiling at z = wall_h with glowing LED panels (warped only into upper band)
        if y_ceil_max > 0:
            ceil_tex = _build_ceiling_texture(size_px=384)
            inv_ppm_c = world_span / float(ceil_tex.shape[0])
            t_c_to_world = np.array(
                [[inv_ppm_c, 0.0, -room_half], [0.0, inv_ppm_c, -room_half], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            ceil_origin_cam = r_wc @ (np.array([0.0, 0.0, wall_h], dtype=np.float64) - cam_pos)
            m_ceil_to_cam = np.column_stack([r_wc[:, 0], r_wc[:, 1], ceil_origin_cam])
            h_ceil = self.K @ m_ceil_to_cam @ t_c_to_world
            warped_ceil = cv2.warpPerspective(
                ceil_tex,
                h_ceil,
                (w, y_ceil_max),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(24, 16, 12),
            )
            canvas[:y_ceil_max] = warped_ceil
        if y_ceil_max < h:
            canvas[y_ceil_max:] = (24, 16, 12)

        # 2. Anti-aliased 4x4 m indoor floor at z = 0 (warped only into lower band)
        if y_floor_min < h:
            floor_h = h - y_floor_min
            floor_tex = _build_floor_texture(self.floor_theme, size_px=800, for_fpv=True)
            inv_ppm = world_span / float(floor_tex.shape[0])
            t_tex_to_world = np.array(
                [[inv_ppm, 0.0, -room_half], [0.0, inv_ppm, -room_half], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            m_world_to_cam = np.column_stack([r_wc[:, 0], r_wc[:, 1], -(r_wc @ cam_pos)])
            t_shift_f = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -float(y_floor_min)], [0.0, 0.0, 1.0]], dtype=np.float64)
            homography = t_shift_f @ self.K @ m_world_to_cam @ t_tex_to_world

            border_col = (
                (26, 22, 18) if self.floor_theme == "lab_tiles"
                else (28, 14, 24) if self.floor_theme == "dark_parquet"
                else (225, 222, 214)
            )
            warped_floor = cv2.warpPerspective(
                floor_tex,
                homography,
                (w, floor_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_col,
            )
            fm_sub = floor_mask[y_floor_min:]
            c_sub = canvas[y_floor_min:]
            c_sub[fm_sub] = warped_floor[fm_sub]

            # Overhead floor glare reflection band (fast uint8 additive specular sheen on floor only)
            if self.realism.floor_glare_strength > 0.01:
                gloss = 1.0 if self.floor_theme == "lab_tiles" else 0.7 if self.floor_theme == "dark_parquet" else 0.85
                add_u8 = np.clip(self._floor_glare_blob[y_floor_min:] * (255.0 * self.realism.floor_glare_strength * gloss * 0.38), 0, 75).astype(np.uint8)
                add_u8[~fm_sub] = 0
                cv2.add(c_sub, cv2.cvtColor(add_u8, cv2.COLOR_GRAY2BGR), dst=c_sub)

        # 3. 4 texture-mapped 3D indoor robotics-lab perimeter walls with exact near-plane clipping
        wall_textures = _build_wall_textures(tex_w=640, tex_h=200)
        walls = (
            ((-room_half, -room_half), (room_half, -room_half), (0.0, 1.0, 0.0), wall_textures[0]),
            ((room_half, -room_half), (room_half, room_half), (-1.0, 0.0, 0.0), wall_textures[1]),
            ((room_half, room_half), (-room_half, room_half), (0.0, -1.0, 0.0), wall_textures[2]),
            ((-room_half, room_half), (-room_half, -room_half), (1.0, 0.0, 0.0), wall_textures[3]),
        )
        for (x1, y1), (x2, y2), normal, wall_tex in walls:
            mid = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, 0.25], dtype=np.float64)
            if float(np.dot(normal, cam_pos - mid)) <= 0.0:
                continue
            quad = np.array(
                [[x1, y1, 0.0], [x2, y2, 0.0], [x2, y2, wall_h], [x1, y1, wall_h]],
                dtype=np.float64,
            )
            cam_pts = (quad - cam_pos[None, :]) @ r_wc.T
            clipped = self._clip_polygon_near_plane(cam_pts, z_near=0.025)
            if clipped is None:
                continue
            u = self.fx * (clipped[:, 0] / clipped[:, 2]) + self.cx
            v = self.fy * (clipped[:, 1] / clipped[:, 2]) + self.cy
            bx1 = max(0, int(math.floor(float(np.min(u)))))
            by1 = max(0, int(math.floor(float(np.min(v)))))
            bx2 = min(w, int(math.ceil(float(np.max(u)))) + 1)
            by2 = min(h, int(math.ceil(float(np.max(v)))) + 1)
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 2 or bh < 2:
                continue

            th_w, tw_w = wall_tex.shape[:2]
            u_vec = np.array([x2 - x1, y2 - y1, 0.0], dtype=np.float64) / float(max(1, tw_w - 1))
            v_vec = np.array([0.0, 0.0, -wall_h], dtype=np.float64) / float(max(1, th_w - 1))
            top_left_w = np.array([x1, y1, wall_h], dtype=np.float64)
            m_wall = np.column_stack([r_wc @ u_vec, r_wc @ v_vec, r_wc @ (top_left_w - cam_pos)])
            t_shift = np.array([[1.0, 0.0, -bx1], [0.0, 1.0, -by1], [0.0, 0.0, 1.0]], dtype=np.float64)
            h_wall = t_shift @ self.K @ m_wall
            warped_wall = cv2.warpPerspective(
                wall_tex,
                h_wall,
                (bw, bh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            poly_local = np.round(np.stack([u - bx1, v - by1], axis=-1)).astype(np.int32)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(mask, [poly_local], 255)
            roi = canvas[by1:by2, bx1:bx2]
            cv2.copyTo(warped_wall, mask, roi)

    def _render_cast_shadows(
        self,
        canvas: np.ndarray,
        layout: GateArenaLayout,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
    ) -> None:
        """Render soft directional shadows cast by gates, traffic light, and room props onto z=0."""
        alpha = float(self.realism.cast_shadow_alpha)
        if alpha <= 0.01:
            return
        # Shadow projection vector on floor per meter of height
        sx = -self._light_dir[0] / max(0.35, self._light_dir[2]) * 0.55
        sy = -self._light_dir[1] / max(0.35, self._light_dir[2]) * 0.55

        g_geom = layout.spec.geometry
        half_in = 0.5 * g_geom.inner_width_m
        half_out = 0.5 * g_geom.outer_width_m
        h_out = g_geom.outer_height_m

        for gate in layout.gates:
            # Two pillar shadows + faint lintel shadow on floor
            for x_a, x_b in ((-half_out, -half_in), (half_in, half_out)):
                base_pts = gate.local_points_to_world(
                    np.array([[x_a, 0.0, 0.0], [x_b, 0.0, 0.0]], dtype=np.float64)
                )
                tip_pts = base_pts.copy()
                tip_pts[:, 0] += sx * h_out
                tip_pts[:, 1] += sy * h_out
                shadow_quad = np.array([base_pts[0], base_pts[1], tip_pts[1], tip_pts[0]], dtype=np.float64)
                self._draw_3d_polygon(canvas, shadow_quad, (18, 22, 26), r_wc, cam_pos, alpha=alpha)

        # Traffic light shadow
        tl = layout.traffic_light
        hw = 0.5 * tl.body_width_m
        base_tl = tl.local_points_to_world(np.array([[-hw, 0.0, 0.0], [hw, 0.0, 0.0]], dtype=np.float64))
        tip_tl = base_tl.copy()
        tip_tl[:, 0] += sx * tl.body_height_m
        tip_tl[:, 1] += sy * tl.body_height_m
        self._draw_3d_polygon(
            canvas,
            np.array([base_tl[0], base_tl[1], tip_tl[1], tip_tl[0]], dtype=np.float64),
            (18, 22, 26),
            r_wc,
            cam_pos,
            alpha=alpha,
        )

        # Prop shadows
        for prop in layout.props:
            rad = 0.45 * prop.width_m
            pts = np.array(
                [
                    [prop.x - rad, prop.y - rad, 0.0],
                    [prop.x + rad, prop.y - rad, 0.0],
                    [prop.x + rad + sx * prop.height_m, prop.y + rad + sy * prop.height_m, 0.0],
                    [prop.x - rad + sx * prop.height_m, prop.y + rad + sy * prop.height_m, 0.0],
                ],
                dtype=np.float64,
            )
            self._draw_3d_polygon(canvas, pts, (18, 22, 26), r_wc, cam_pos, alpha=alpha * 0.9)

    @staticmethod
    def _build_circular_arch_curves(n_arc: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Precompute 3D circular/semicircular futuristic neon portal curves matching gate_spec dimensions."""
        zc = 0.032
        thetas = np.linspace(math.pi, 0.0, n_arc)

        def _curve(rx: float, rz: float) -> np.ndarray:
            pts = np.zeros((n_arc + 2, 3), dtype=np.float64)
            pts[0] = [-rx * 0.96, 0.0, 0.0]
            pts[1:-1, 0] = rx * np.cos(thetas)
            pts[1:-1, 2] = zc + rz * np.sin(thetas)
            pts[-1] = [+rx * 0.96, 0.0, 0.0]
            return pts

        return _curve(0.122, 0.108), _curve(0.085, 0.072), _curve(0.090, 0.077), _curve(0.116, 0.102)

    @staticmethod
    def _build_floor_pad_ring(cx: float, rx: float = 0.042, ry: float = 0.034, n: int = 16) -> np.ndarray:
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        pts = np.zeros((n, 3), dtype=np.float64)
        pts[:, 0] = cx + rx * np.cos(ang)
        pts[:, 1] = ry * np.sin(ang)
        pts[:, 2] = 0.0012
        return pts

    def _draw_3d_polyline(
        self,
        img: np.ndarray,
        pts_world: np.ndarray,
        color_bgr: tuple[int, int, int],
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        thickness: int = 2,
        closed: bool = False,
        scale_xy: float = 1.0,
    ) -> None:
        cam_pts = (pts_world - cam_pos[None, :]) @ r_wc.T
        if np.all(cam_pts[:, 2] >= 0.03):
            u = (self.fx * (cam_pts[:, 0] / cam_pts[:, 2]) + self.cx) * scale_xy
            v = (self.fy * (cam_pts[:, 1] / cam_pts[:, 2]) + self.cy) * scale_xy
            uv = np.stack([u, v], axis=-1)
            if float(np.max(np.abs(uv))) <= 4000.0:
                cv2.polylines(
                    img,
                    [np.round(uv).astype(np.int32).reshape(-1, 1, 2)],
                    bool(closed),
                    color_bgr,
                    max(1, int(thickness)),
                    cv2.LINE_AA,
                )
            return
        if np.all(cam_pts[:, 2] < 0.03):
            return
        n = len(cam_pts)
        count = n if closed else (n - 1)
        for i in range(count):
            p1, p2 = cam_pts[i], cam_pts[(i + 1) % n]
            in1, in2 = p1[2] >= 0.03, p2[2] >= 0.03
            if not in1 and not in2:
                continue
            if in1 != in2:
                denom = float(p2[2] - p1[2])
                t = (0.03 - float(p1[2])) / denom if abs(denom) > 1e-9 else 0.0
                pm = p1 + t * (p2 - p1)
                p1, p2 = (p1, pm) if in1 else (pm, p2)
            u1 = (self.fx * (p1[0] / p1[2]) + self.cx) * scale_xy
            v1 = (self.fy * (p1[1] / p1[2]) + self.cy) * scale_xy
            u2 = (self.fx * (p2[0] / p2[2]) + self.cx) * scale_xy
            v2 = (self.fy * (p2[1] / p2[2]) + self.cy) * scale_xy
            if max(abs(u1), abs(v1), abs(u2), abs(v2)) <= 4000.0:
                cv2.line(
                    img,
                    (int(round(u1)), int(round(v1))),
                    (int(round(u2)), int(round(v2))),
                    color_bgr,
                    max(1, int(thickness)),
                    cv2.LINE_AA,
                )

    def _draw_3d_polygon_scaled(
        self,
        img: np.ndarray,
        pts_world: np.ndarray,
        color_bgr: tuple[int, int, int],
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        alpha: float = 1.0,
        scale_xy: float = 1.0,
    ) -> None:
        cam_pts = (pts_world - cam_pos[None, :]) @ r_wc.T
        clipped = self._clip_polygon_near_plane(cam_pts, z_near=0.03)
        if clipped is None:
            return
        u = (self.fx * (clipped[:, 0] / clipped[:, 2]) + self.cx) * scale_xy
        v = (self.fy * (clipped[:, 1] / clipped[:, 2]) + self.cy) * scale_xy
        h_i, w_i = img.shape[:2]
        if float(np.max(u)) < 0 or float(np.min(u)) >= w_i or float(np.max(v)) < 0 or float(np.min(v)) >= h_i:
            return
        poly = np.round(np.stack([u, v], axis=-1)).astype(np.int32)
        if alpha >= 0.999:
            cv2.fillPoly(img, [poly], color_bgr, lineType=cv2.LINE_AA)
        else:
            x1 = max(0, int(np.min(poly[:, 0])))
            y1 = max(0, int(np.min(poly[:, 1])))
            x2 = min(w_i, int(np.max(poly[:, 0])) + 1)
            y2 = min(h_i, int(np.max(poly[:, 1])) + 1)
            if x2 <= x1 or y2 <= y1:
                return
            roi = img[y1:y2, x1:x2]
            ov = roi.copy()
            cv2.fillPoly(ov, [poly - np.array([[x1, y1]], dtype=np.int32)], color_bgr, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _warp_3d_quad_additive(
        self,
        canvas: np.ndarray,
        texture: np.ndarray,
        quad_world: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        gain: float = 0.88,
    ) -> None:
        uv, zc = self._project_points(quad_world, r_wc, cam_pos)
        if float(np.min(zc)) <= 0.04:
            return
        h, w = canvas.shape[:2]
        x1 = max(0, int(math.floor(float(np.min(uv[:, 0])))) - 1)
        y1 = max(0, int(math.floor(float(np.min(uv[:, 1])))) - 1)
        x2 = min(w, int(math.ceil(float(np.max(uv[:, 0])))) + 2)
        y2 = min(h, int(math.ceil(float(np.max(uv[:, 1])))) + 2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            return
        th_t, tw_t = texture.shape[:2]
        src = np.array([[0, 0], [tw_t - 1, 0], [tw_t - 1, th_t - 1], [0, th_t - 1]], dtype=np.float32)
        dst = (uv - np.array([[x1, y1]], dtype=np.float64)).astype(np.float32)
        h_mat = cv2.getPerspectiveTransform(src, dst)
        if not np.all(np.isfinite(h_mat)):
            return
        warped = cv2.warpPerspective(texture, h_mat, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        roi = canvas[y1:y2, x1:x2]
        cv2.addWeighted(roi, 1.0, warped, float(gain), 0.0, dst=roi)

    def _render_perimeter_side_lights(
        self,
        canvas: np.ndarray,
        glow_half: np.ndarray,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        room_half: float,
    ) -> None:
        """Render glowing 3D neon roadside light strips and LED curb markers around the racing arena."""
        edge = room_half - 0.06
        # Continuous glowing cyan & magenta curb LED rails along the 4 perimeter barriers (z = 0.015 & 0.27 m)
        corners = (
            (-edge, -edge),
            (edge, -edge),
            (edge, edge),
            (-edge, edge),
        )
        for i in range(4):
            p1, p2 = corners[i], corners[(i + 1) % 4]
            col_lo = (255, 195, 35) if (i % 2 == 0) else (225, 85, 245)
            col_hi = (255, 225, 95) if (i % 2 == 0) else (245, 150, 255)
            rail_lo = np.array([[p1[0], p1[1], 0.012], [p2[0], p2[1], 0.012]], dtype=np.float64)
            rail_hi = np.array([[p1[0], p1[1], 0.275], [p2[0], p2[1], 0.275]], dtype=np.float64)
            self._draw_3d_polyline(glow_half, rail_lo, col_lo, r_wc, cam_pos, thickness=2, scale_xy=0.5)
            self._draw_3d_polyline(canvas, rail_lo, col_hi, r_wc, cam_pos, thickness=1)
            self._draw_3d_polyline(glow_half, rail_hi, col_lo, r_wc, cam_pos, thickness=2, scale_xy=0.5)

        # Glowing neon ground lane-marker dashes framing the inner 2.2 x 2.2 m racing zone
        z_edge = 1.12
        for side_s in (-1.0, 1.0):
            for seg in (-0.85, -0.35, 0.15, 0.65):
                seg_x = np.array([[seg, side_s * z_edge, 0.002], [seg + 0.24, side_s * z_edge, 0.002]], dtype=np.float64)
                seg_y = np.array([[side_s * z_edge, seg, 0.002], [side_s * z_edge, seg + 0.24, 0.002]], dtype=np.float64)
                self._draw_3d_polyline(glow_half, seg_x, (255, 185, 30), r_wc, cam_pos, thickness=2, scale_xy=0.5)
                self._draw_3d_polyline(canvas, seg_x, (255, 232, 130), r_wc, cam_pos, thickness=1)
                self._draw_3d_polyline(glow_half, seg_y, (255, 185, 30), r_wc, cam_pos, thickness=2, scale_xy=0.5)
                self._draw_3d_polyline(canvas, seg_y, (255, 232, 130), r_wc, cam_pos, thickness=1)

    def _render_prop(
        self,
        canvas: np.ndarray,
        prop: ArenaProp,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        glow_half: np.ndarray | None = None,
    ) -> None:
        """Render futuristic neon racing trackside props (cyber bollards, light towers, neon tech barriers)."""
        hw, hd, hh = 0.5 * prop.width_m, 0.5 * prop.depth_m, prop.height_m
        c, s = math.cos(prop.yaw), math.sin(prop.yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        origin = np.array([prop.x, prop.y, 0.0], dtype=np.float64)
        dark_carbon = (30, 34, 42)
        neon_cyan = (255, 210, 45)
        neon_accent = (45, 165, 255) if prop.kind == "cone" else (225, 85, 245)

        if prop.kind == "cone":
            # Glowing neon cyber racing bollard (weighted dark base + sleek carbon body + bright LED rings)
            base_h = max(0.014, hh * 0.08)
            self._draw_local_box(
                canvas, rot, origin,
                (-hw * 1.05, hw * 1.05), (-hd * 1.05, hd * 1.05), (0.0, base_h),
                dark_carbon, r_wc, cam_pos, outline_scale=0.60,
            )
            n_seg = 8
            r_bot = 0.72 * min(hw, hd)
            r_top = 0.28 * r_bot
            z_levels = (
                (base_h, base_h + (hh - base_h) * 0.36, (36, 40, 50)),
                (base_h + (hh - base_h) * 0.36, base_h + (hh - base_h) * 0.60, neon_accent),
                (base_h + (hh - base_h) * 0.60, hh * 0.88, (36, 40, 50)),
                (hh * 0.88, hh, neon_cyan),
            )
            angles = [2.0 * math.pi * k / n_seg for k in range(n_seg)]
            cone_faces: list[tuple[float, np.ndarray, tuple[int, int, int], bool]] = []
            for z0, z1, col in z_levels:
                is_glow = col in (neon_accent, neon_cyan)
                t0 = (z0 - base_h) / max(1e-6, hh - base_h)
                t1 = (z1 - base_h) / max(1e-6, hh - base_h)
                r0 = r_bot * (1.0 - t0) + r_top * t0
                r1 = r_bot * (1.0 - t1) + r_top * t1
                for k in range(n_seg):
                    a0, a1 = angles[k], angles[(k + 1) % n_seg]
                    a_mid = 0.5 * (a0 + a1) if k < n_seg - 1 else (a0 + math.pi / n_seg)
                    n_loc = np.array([math.cos(a_mid), math.sin(a_mid), 0.26], dtype=np.float64)
                    n_loc /= float(np.linalg.norm(n_loc))
                    n_w = rot @ n_loc
                    pts_loc = np.array(
                        [
                            [r0 * math.cos(a0), r0 * math.sin(a0), z0],
                            [r0 * math.cos(a1), r0 * math.sin(a1), z0],
                            [r1 * math.cos(a1), r1 * math.sin(a1), z1],
                            [r1 * math.cos(a0), r1 * math.sin(a0), z1],
                        ],
                        dtype=np.float64,
                    )
                    pts_w = (pts_loc @ rot.T) + origin
                    center = np.mean(pts_w, axis=0)
                    if float(np.dot(n_w, cam_pos - center)) <= 0.0:
                        continue
                    depth = float(((center - cam_pos) @ r_wc.T)[2])
                    shade = 1.0 if is_glow else (0.65 + 0.35 * max(0.0, float(np.dot(n_w, self._light_dir))))
                    cone_faces.append((depth, pts_w, _shade_color(col, shade), is_glow))
            cone_faces.sort(key=lambda item: item[0], reverse=True)
            for _d, pts_w, col, is_glow in cone_faces:
                self._draw_3d_polygon(canvas, pts_w, col, r_wc, cam_pos)
                if is_glow and glow_half is not None:
                    self._draw_3d_polygon_scaled(glow_half, pts_w, col, r_wc, cam_pos, scale_xy=0.5)
            return

        if prop.kind == "chair":
            # Futuristic Neon Trackside Streetlamp / Marshal Light Tower
            base_h = max(0.03, hh * 0.12)
            self._draw_local_box(
                canvas, rot, origin,
                (-hw * 0.65, hw * 0.65), (-hd * 0.65, hd * 0.65), (0.0, base_h),
                dark_carbon, r_wc, cam_pos, outline_scale=0.65,
            )
            post_r = max(0.018, min(hw, hd) * 0.18)
            self._draw_local_box(
                canvas, rot, origin,
                (-post_r, post_r), (-post_r, post_r), (base_h, hh * 0.94),
                (44, 50, 62), r_wc, cam_pos, outline_scale=0.60,
            )
            # Glowing LED lamp head at top of tower
            self._draw_local_box(
                canvas, rot, origin,
                (-hw * 0.72, hw * 0.72), (-post_r * 1.4, post_r * 1.4), (hh * 0.90, hh),
                (255, 245, 210), r_wc, cam_pos, outline_scale=0.85,
            )
            # Vertical glowing neon strip + glowing top bar in bloom buffer
            v_bar = (np.array([[0.0, -post_r - 0.002, base_h + 0.02], [0.0, -post_r - 0.002, hh * 0.86]]) @ rot.T) + origin
            h_bar = (np.array([[-hw * 0.72, 0.0, hh * 0.95], [hw * 0.72, 0.0, hh * 0.95]]) @ rot.T) + origin
            self._draw_3d_polyline(canvas, v_bar, neon_cyan, r_wc, cam_pos, thickness=2)
            self._draw_3d_polyline(canvas, h_bar, (255, 250, 235), r_wc, cam_pos, thickness=3)
            if glow_half is not None:
                self._draw_3d_polyline(glow_half, v_bar, neon_cyan, r_wc, cam_pos, thickness=2, scale_xy=0.5)
                self._draw_3d_polyline(glow_half, h_bar, neon_cyan, r_wc, cam_pos, thickness=4, scale_xy=0.5)
            return

        # Neon Carbon Racing Barrier ('box') or Cyber Energy Tech Crate ('crate')
        self._draw_local_box(
            canvas, rot, origin,
            (-hw, hw), (-hd, hd), (0.0, hh),
            dark_carbon, r_wc, cam_pos, outline_scale=0.65,
        )
        strip_col = neon_accent if prop.kind == "crate" else neon_cyan
        top_loop = (
            np.array(
                [[-hw, -hd, hh + 0.002], [hw, -hd, hh + 0.002], [hw, hd, hh + 0.002], [-hw, hd, hh + 0.002]],
                dtype=np.float64,
            )
            @ rot.T
        ) + origin
        mid_loop = (
            np.array(
                [
                    [-hw - 0.002, -hd - 0.002, hh * 0.52],
                    [hw + 0.002, -hd - 0.002, hh * 0.52],
                    [hw + 0.002, hd + 0.002, hh * 0.52],
                    [-hw - 0.002, hd + 0.002, hh * 0.52],
                ],
                dtype=np.float64,
            )
            @ rot.T
        ) + origin
        self._draw_3d_polyline(canvas, top_loop, strip_col, r_wc, cam_pos, thickness=2, closed=True)
        self._draw_3d_polyline(canvas, mid_loop, strip_col, r_wc, cam_pos, thickness=2, closed=True)
        if glow_half is not None:
            self._draw_3d_polyline(glow_half, top_loop, strip_col, r_wc, cam_pos, thickness=2, closed=True, scale_xy=0.5)
            self._draw_3d_polyline(glow_half, mid_loop, strip_col, r_wc, cam_pos, thickness=2, closed=True, scale_xy=0.5)

    def _render_gate(
        self,
        canvas: np.ndarray,
        gate: GatePose,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
        *,
        glow_half: np.ndarray | None = None,
        deferred_markers: list[tuple[np.ndarray, np.ndarray, float, float, float, tuple[int, int, int]]] | None = None,
        skip_markers: bool = False,
    ) -> None:
        """Render a circular/semicircular futuristic neon racing gate + exact double-sided DICT_4X4_100 markers."""
        g = self.spec.geometry
        ho_h = g.outer_height_m

        # Determine which side faces the camera (strict front vs. back culling!)
        front_normal = gate.local_normal_to_world((0.0, -1.0, 0.0))
        to_cam = cam_pos - np.array([gate.x, gate.y, 0.5 * ho_h], dtype=np.float64)
        to_cam_unit = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        front_dot = float(np.dot(front_normal, to_cam_unit))
        viewing_front = front_dot >= 0.0
        visible_side = "front" if viewing_front else "back"
        vis_normal = front_normal if viewing_front else -front_normal

        is_finish = gate.definition.role == "finish"
        if not viewing_front:
            core_bgr = (225, 145, 255)
            glow_bgr = (185, 65, 245)
            housing_bgr = (32, 20, 40)
        elif is_finish:
            core_bgr = (175, 246, 255)
            glow_bgr = (45, 205, 255)
            housing_bgr = (28, 32, 42)
        else:
            # Vibrant electric neon cyan-blue portal (blended gently with gate.color_bgr)
            core_bgr = (255, 246, 178)
            glow_bgr = gate.color_bgr
            housing_bgr = (24, 34, 48)

        # 1. Glowing floor contact energy pads at left & right portal bases
        for pad_l in (self._pad_left_l, self._pad_right_l):
            pad_w = gate.local_points_to_world(pad_l)
            self._draw_3d_polygon_scaled(canvas, pad_w, housing_bgr, r_wc, cam_pos, alpha=0.65)
            if glow_half is not None:
                self._draw_3d_polygon_scaled(glow_half, pad_w, glow_bgr, r_wc, cam_pos, alpha=0.80, scale_xy=0.5)
            self._draw_3d_polyline(canvas, pad_w, core_bgr, r_wc, cam_pos, thickness=1, closed=True)

        # 2. Translucent dark metallic/carbon circular portal arch band
        outer_w = gate.local_points_to_world(self._arch_outer_l)
        inner_w = gate.local_points_to_world(self._arch_inner_l)
        ring1_w = gate.local_points_to_world(self._ring1_l)
        ring2_w = gate.local_points_to_world(self._ring2_l)

        band_w = np.vstack([outer_w, inner_w[::-1]])
        band_cam = (band_w - cam_pos[None, :]) @ r_wc.T
        if np.all(band_cam[:, 2] >= 0.03):
            self._draw_3d_polygon_scaled(canvas, band_w, housing_bgr, r_wc, cam_pos, alpha=0.78)
        else:
            for i in range(len(outer_w) - 1):
                seg_q = np.vstack([outer_w[i], outer_w[i + 1], inner_w[i + 1], inner_w[i]])
                self._draw_3d_polygon_scaled(canvas, seg_q, housing_bgr, r_wc, cam_pos, alpha=0.78)

        # 3. Double glowing neon portal rings + bright inner core highlight
        line_t = 3 if dist_m < 0.65 else 2 if dist_m < 1.35 else 1
        glow_t = max(2, line_t + 1)
        for ring_w in (ring1_w, ring2_w):
            if glow_half is not None:
                self._draw_3d_polyline(glow_half, ring_w, glow_bgr, r_wc, cam_pos, thickness=glow_t, scale_xy=0.5)
            self._draw_3d_polyline(canvas, ring_w, glow_bgr, r_wc, cam_pos, thickness=line_t + 1)
            self._draw_3d_polyline(canvas, ring_w, core_bgr, r_wc, cam_pos, thickness=max(1, line_t - 1))
        self._draw_3d_polyline(canvas, inner_w, core_bgr, r_wc, cam_pos, thickness=1)

        # 4. Futuristic glowing chevron accents along the circular portal rim
        if viewing_front:
            zc = 0.032
            r_mid_x, r_mid_z = 0.103, 0.089
            chev_t = 2 if dist_m < 0.75 else 1
            for idx_a, ang in enumerate((math.radians(150), math.radians(122), math.radians(58), math.radians(30))):
                tx, tz = -math.sin(ang), math.cos(ang)
                nx, nz = math.cos(ang), math.sin(ang)
                dir_s = -1.0 if idx_a < 2 else 1.0
                cx_l = r_mid_x * math.cos(ang)
                cz_l = zc + r_mid_z * math.sin(ang)
                pts_l = np.array(
                    [
                        [cx_l - dir_s * 0.006 * tx + 0.007 * nx, -0.002, cz_l - dir_s * 0.006 * tz + 0.007 * nz],
                        [cx_l + dir_s * 0.008 * tx, -0.002, cz_l + dir_s * 0.008 * tz],
                        [cx_l - dir_s * 0.006 * tx - 0.007 * nx, -0.002, cz_l - dir_s * 0.006 * tz - 0.007 * nz],
                    ],
                    dtype=np.float64,
                )
                pts_w = gate.local_points_to_world(pts_l)
                self._draw_3d_polyline(canvas, pts_w, core_bgr, r_wc, cam_pos, thickness=chev_t)
                if glow_half is not None:
                    self._draw_3d_polyline(glow_half, pts_w, glow_bgr, r_wc, cam_pos, thickness=max(1, chev_t), scale_xy=0.5)

            # 5. Holographic banner ("CHECKPOINT // GATE 0X" or "FINISH LINE // GATE 10") under the arch crown
            if abs(front_dot) > 0.08 and dist_m > 0.16:
                b_quad_l = np.array(
                    [
                        [-0.068, -0.002, 0.098],
                        [+0.068, -0.002, 0.098],
                        [+0.068, -0.002, 0.064],
                        [-0.068, -0.002, 0.064],
                    ],
                    dtype=np.float64,
                )
                self._warp_3d_quad_additive(
                    canvas,
                    self._hologram_banners[gate.gate_number],
                    gate.local_points_to_world(b_quad_l),
                    r_wc,
                    cam_pos,
                    gain=0.90,
                )

        # 6. Exact 3D double-sided ArUco markers (optionally deferred to depth-sorted post-bloom pass)
        if not skip_markers:
            self._render_gate_markers_only(canvas, gate, r_wc, cam_pos, dist_m)

    def _render_gate_markers_only(
        self,
        canvas: np.ndarray,
        gate: GatePose,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
    ) -> None:
        """Draw crisp dark-backed DICT_4X4_100 ArUco plaques for the camera-facing side of a circular gate."""
        ho_h = self.spec.geometry.outer_height_m
        front_normal = gate.local_normal_to_world((0.0, -1.0, 0.0))
        to_cam = cam_pos - np.array([gate.x, gate.y, 0.5 * ho_h], dtype=np.float64)
        to_cam_unit = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        front_dot = float(np.dot(front_normal, to_cam_unit))
        if abs(front_dot) <= 0.06:
            return
        viewing_front = front_dot >= 0.0
        visible_side = "front" if viewing_front else "back"
        vis_normal = front_normal if viewing_front else -front_normal

        depth_blur = self._depth_blur_for_distance(dist_m)
        half_vec = self._light_dir + to_cam_unit
        half_vec = half_vec / max(float(np.linalg.norm(half_vec)), 1e-6)
        spec_dot = max(0.0, float(np.dot(vis_normal, half_vec)))
        glare_amt = float(self.realism.sticker_glare_strength) * (spec_dot ** 3) * 0.65
        sticker_shade = 0.94 + 0.06 * max(0.0, float(np.dot(vis_normal, self._light_dir)))
        eps_y = -0.0005 if viewing_front else +0.0005
        right_sign = 1.0 if viewing_front else -1.0

        for marker in gate.definition.markers_for_side(visible_side):
            half_outer_s = 0.5 * (marker.sticker_outer_size_mm / 1000.0)
            half_pad = half_outer_s + 0.003
            cx_m, cy_m, cz_m = marker.center_3d_m
            dx_pad = right_sign * half_pad
            # Sleek dark carbon backing pad ensures razor-sharp white quiet zone contrast even at 0.85+ m!
            pad_loc = np.array(
                [
                    [cx_m - dx_pad, cy_m + eps_y * 0.6, cz_m + half_pad],
                    [cx_m + dx_pad, cy_m + eps_y * 0.6, cz_m + half_pad],
                    [cx_m + dx_pad, cy_m + eps_y * 0.6, cz_m - half_pad],
                    [cx_m - dx_pad, cy_m + eps_y * 0.6, cz_m - half_pad],
                ],
                dtype=np.float64,
            )
            self._draw_3d_polygon(canvas, gate.local_points_to_world(pad_loc), (18, 22, 30), r_wc, cam_pos)

            dx = right_sign * half_outer_s
            quad_loc = np.array(
                [
                    [cx_m - dx, cy_m + eps_y, cz_m + half_outer_s],
                    [cx_m + dx, cy_m + eps_y, cz_m + half_outer_s],
                    [cx_m + dx, cy_m + eps_y, cz_m - half_outer_s],
                    [cx_m - dx, cy_m + eps_y, cz_m - half_outer_s],
                ],
                dtype=np.float64,
            )
            self._warp_3d_quad(
                canvas,
                self._marker_textures[marker.marker_id],
                gate.local_points_to_world(quad_loc),
                r_wc,
                cam_pos,
                shade=sticker_shade,
                glare_amount=glare_amt,
                depth_blur_sigma=depth_blur,
            )

    def _render_traffic_light(
        self,
        canvas: np.ndarray,
        tl: TrafficLightPose,
        state: TrafficLightState,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
        *,
        glow_half: np.ndarray | None = None,
        deferred_tl: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
        skip_screen: bool = False,
    ) -> None:
        """Render the futuristic neon racing start gantry traffic light beside Gate 1 with top ArUco #60."""
        hw = 0.5 * tl.body_width_m
        hd = 0.5 * tl.body_depth_m
        hh = tl.body_height_m

        c, s = math.cos(tl.heading), math.sin(tl.heading)
        front_n = np.array([-c, -s, 0.0], dtype=np.float64)
        to_cam = cam_pos - np.array([tl.x, tl.y, 0.5 * hh], dtype=np.float64)
        to_cam_u = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        front_dot = float(np.dot(front_n, to_cam_u))

        # Glowing cyber base pad under traffic light stand
        stand = np.array(
            [[-hw * 1.15, -hd * 2.2, 0.001], [hw * 1.15, -hd * 2.2, 0.001], [hw * 1.15, hd * 3.0, 0.001], [-hw * 1.15, hd * 3.0, 0.001]],
            dtype=np.float64,
        )
        stand_w = tl.local_points_to_world(stand)
        self._draw_3d_polygon(canvas, stand_w, (24, 30, 42), r_wc, cam_pos)
        self._draw_3d_polyline(canvas, stand_w, (255, 220, 70), r_wc, cam_pos, thickness=1, closed=True)
        if glow_half is not None:
            self._draw_3d_polyline(glow_half, stand_w, (255, 185, 35), r_wc, cam_pos, thickness=2, closed=True, scale_xy=0.5)

        # Carbon dark back & side shell + glowing neon edge outline
        back_face = np.array([[-hw, hd, 0.0], [hw, hd, 0.0], [hw, hd, hh], [-hw, hd, hh]], dtype=np.float64)
        left_side = np.array([[-hw, -hd, 0.0], [-hw, hd, 0.0], [-hw, hd, hh], [-hw, -hd, hh]], dtype=np.float64)
        right_side = np.array([[hw, -hd, 0.0], [hw, hd, 0.0], [hw, hd, hh], [hw, -hd, hh]], dtype=np.float64)
        for quad, col in ((back_face, (22, 26, 36)), (left_side, (30, 36, 48)), (right_side, (30, 36, 48))):
            self._draw_3d_polygon(canvas, tl.local_points_to_world(quad), col, r_wc, cam_pos)

        if front_dot > 0.06 and glow_half is not None:
            front_quad_w = tl.local_points_to_world(
                np.array(
                    [
                        [-hw, -hd - 0.0005, hh],
                        [+hw, -hd - 0.0005, hh],
                        [+hw, -hd - 0.0005, 0.0],
                        [-hw, -hd - 0.0005, 0.0],
                    ],
                    dtype=np.float64,
                )
            )
            tl_glow = (40, 45, 255) if state == "red" else (30, 225, 255) if state == "yellow" else (55, 245, 70)
            self._draw_3d_polyline(glow_half, front_quad_w, (255, 190, 35), r_wc, cam_pos, thickness=2, closed=True, scale_xy=0.5)
            self._draw_3d_polyline(glow_half, front_quad_w, tl_glow, r_wc, cam_pos, thickness=1, closed=True, scale_xy=0.5)

        if not skip_screen:
            self._render_traffic_light_screen_only(canvas, tl, state, r_wc, cam_pos, dist_m)

    def _render_traffic_light_screen_only(
        self,
        canvas: np.ndarray,
        tl: TrafficLightPose,
        state: TrafficLightState,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
    ) -> None:
        hw = 0.5 * tl.body_width_m
        hd = 0.5 * tl.body_depth_m
        hh = tl.body_height_m
        c, s = math.cos(tl.heading), math.sin(tl.heading)
        front_n = np.array([-c, -s, 0.0], dtype=np.float64)
        to_cam = cam_pos - np.array([tl.x, tl.y, 0.5 * hh], dtype=np.float64)
        to_cam_u = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        if float(np.dot(front_n, to_cam_u)) <= 0.06:
            return
        front_quad_w = tl.local_points_to_world(
            np.array(
                [
                    [-hw, -hd - 0.0005, hh],
                    [+hw, -hd - 0.0005, hh],
                    [+hw, -hd - 0.0005, 0.0],
                    [-hw, -hd - 0.0005, 0.0],
                ],
                dtype=np.float64,
            )
        )
        self._warp_3d_quad(
            canvas,
            self._traffic_light_textures[state],
            front_quad_w,
            r_wc,
            cam_pos,
            shade=0.96,
            glare_amount=float(self.realism.sticker_glare_strength) * 0.30,
            depth_blur_sigma=self._depth_blur_for_distance(dist_m),
        )

    def _draw_local_box(
        self,
        canvas: np.ndarray,
        rot: np.ndarray,
        origin: np.ndarray,
        x_rng: tuple[float, float],
        y_rng: tuple[float, float],
        z_rng: tuple[float, float],
        color_bgr: tuple[int, int, int],
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        *,
        outline_scale: float = 0.60,
    ) -> None:
        x0, x1 = x_rng
        y0, y1 = y_rng
        z0, z1 = z_rng
        corners = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float64,
        )
        cw = (corners @ rot.T) + origin
        faces = (
            ((0, 1, 5, 4), (0.0, -1.0, 0.0)),
            ((1, 2, 6, 5), (1.0, 0.0, 0.0)),
            ((2, 3, 7, 6), (0.0, 1.0, 0.0)),
            ((3, 0, 4, 7), (-1.0, 0.0, 0.0)),
            ((4, 5, 6, 7), (0.0, 0.0, 1.0)),
        )
        outline = _shade_color(color_bgr, outline_scale)
        for idxs, n_loc in faces:
            n_w = rot @ np.array(n_loc, dtype=np.float64)
            pts = cw[list(idxs)]
            if float(np.dot(n_w, cam_pos - np.mean(pts, axis=0))) <= 0.0:
                continue
            shade = 0.66 + 0.34 * max(0.0, float(np.dot(n_w, self._light_dir)))
            self._draw_3d_polygon(canvas, pts, _shade_color(color_bgr, shade), r_wc, cam_pos, outline_bgr=outline)

    @staticmethod
    def _build_suv_mesh_template() -> dict[str, object]:
        """Precompute the sculpted 3D Porsche-style mini-SUV + FPV camera pod mesh ONCE for fast vectorized rendering."""
        # Each face entry: (verts_list, normal_loc, center_loc, layer, color_kind, fixed_bgr, shininess, spec, ambient)
        verts_all: list[list[float]] = []
        face_slices: list[tuple[int, int]] = []
        normals_loc: list[list[float]] = []
        centers_loc: list[list[float]] = []
        layers: list[int] = []
        is_body_col: list[bool] = []
        fixed_bgrs: list[tuple[int, int, int]] = []
        shininess_arr: list[float] = []
        spec_arr: list[float] = []
        ambient_arr: list[float] = []

        trim_dark = (32, 34, 38)
        glass_col = (24, 30, 38)
        glass_hi = (102, 122, 142)
        alloy_col = (194, 200, 208)
        chrome_col = (216, 222, 228)

        def _add(
            pts: list[list[float]],
            ref: tuple[float, float, float],
            col: tuple[int, int, int] | None,
            *,
            layer: int = 2,
            shininess: float = 24.0,
            spec: float = 0.28,
            ambient: float = 0.45,
            explicit_n: tuple[float, float, float] | None = None,
        ) -> None:
            arr = np.asarray(pts, dtype=np.float64)
            if len(arr) < 3:
                return
            if explicit_n is not None:
                n = np.asarray(explicit_n, dtype=np.float64)
            else:
                n = np.cross(arr[1] - arr[0], arr[2] - arr[0])
            nn = float(np.linalg.norm(n))
            if nn < 1e-9:
                return
            n = n / nn
            c = np.mean(arr, axis=0)
            if explicit_n is None and float(np.dot(n, c - np.asarray(ref, dtype=np.float64))) < 0.0:
                n = -n
            start = len(verts_all)
            verts_all.extend(pts)
            face_slices.append((start, len(verts_all)))
            normals_loc.append([float(n[0]), float(n[1]), float(n[2])])
            centers_loc.append([float(c[0]), float(c[1]), float(c[2])])
            layers.append(layer)
            is_body_col.append(col is None)
            fixed_bgrs.append((0, 0, 0) if col is None else col)
            shininess_arr.append(shininess)
            spec_arr.append(spec)
            ambient_arr.append(ambient)

        def _loft(
            rings: list[list[list[float]]],
            ref: tuple[float, float, float],
            col: tuple[int, int, int] | None,
            *,
            layer: int = 2,
            shininess: float = 26.0,
            spec: float = 0.32,
            ambient: float = 0.46,
            cap_ends: bool = True,
        ) -> None:
            n_pts = len(rings[0])
            for ri in range(len(rings) - 1):
                r0, r1 = rings[ri], rings[ri + 1]
                for pi in range(n_pts):
                    pn = (pi + 1) % n_pts
                    _add([r0[pi], r0[pn], r1[pn], r1[pi]], ref, col, layer=layer, shininess=shininess, spec=spec, ambient=ambient)
            if cap_ends:
                _add(rings[0], ref, col, layer=layer, shininess=shininess, spec=spec, ambient=ambient)
                _add(rings[-1], ref, col, layer=layer, shininess=shininess, spec=spec, ambient=ambient)

        # 1. Sculpted lower SUV body hull (Layer 2)
        def _body_ring(y: float, w_bot: float, w_mid: float, w_top: float, z_bot: float, z_mid: float, z_top: float) -> list[list[float]]:
            return [
                [-w_bot, y, z_bot],
                [-w_mid, y, z_mid],
                [-w_top, y, z_top],
                [+w_top, y, z_top],
                [+w_mid, y, z_mid],
                [+w_bot, y, z_bot],
            ]

        body_rings = [
            _body_ring(-0.0345, 0.0114, 0.0132, 0.0124, 0.0044, 0.0092, 0.0132),
            _body_ring(-0.0290, 0.0136, 0.0154, 0.0144, 0.0038, 0.0102, 0.0150),
            _body_ring(+0.0135, 0.0138, 0.0154, 0.0144, 0.0038, 0.0105, 0.0154),
            _body_ring(+0.0245, 0.0134, 0.0150, 0.0138, 0.0040, 0.0098, 0.0136),
            _body_ring(+0.0325, 0.0120, 0.0136, 0.0122, 0.0042, 0.0085, 0.0108),
            _body_ring(+0.0352, 0.0100, 0.0114, 0.0102, 0.0044, 0.0066, 0.0078),
        ]
        _loft(body_rings, (0.0, 0.0, 0.0095), None, layer=2, shininess=28.0, spec=0.34, ambient=0.46)

        # Dark lower rocker skirts between front and rear wheel arches (Layer 2)
        for sx in (-1.0, 1.0):
            _add(
                [
                    [sx * 0.0140, -0.0130, 0.0034],
                    [sx * 0.0140, +0.0130, 0.0034],
                    [sx * 0.0152, +0.0130, 0.0058],
                    [sx * 0.0152, -0.0130, 0.0058],
                ],
                (0.0, 0.0, 0.0045),
                trim_dark,
                layer=2,
                shininess=10.0,
                spec=0.10,
                explicit_n=(sx, 0.0, -0.15),
            )

        # 2. Four true 10-sided 3D cylindrical wheels sitting proud & crisp with metallic alloy rims!
        # Tire treads sit in Layer 2 (sorted with body by depth), outer tire + alloy rim + hub sit cleanly on fender side (Layer 3)
        w_n = 10
        w_angs = [2.0 * math.pi * k / w_n for k in range(w_n)]
        r_tire = 0.0064
        r_rim = 0.0040
        r_hub = 0.0014
        z_axle = r_tire
        for sx in (-1.0, 1.0):
            x_in = sx * 0.0124
            x_out = sx * 0.0172
            for wy in (-0.0205, 0.0205):
                w_ref = (sx * 0.0148, wy, z_axle)
                # Subtle dark wheel-well arch backdrop behind tire
                well_pts = [[sx * 0.0156, wy + (r_tire + 0.0010) * math.cos(a), z_axle + (r_tire + 0.0010) * math.sin(a)] for a in w_angs]
                _add(well_pts, w_ref, (18, 20, 24), layer=3, shininess=6.0, spec=0.04, ambient=0.35, explicit_n=(sx, 0.0, 0.0))
                # Tire tread barrel
                for k in range(w_n):
                    a0, a1 = w_angs[k], w_angs[(k + 1) % w_n]
                    y0, z0 = wy + r_tire * math.cos(a0), z_axle + r_tire * math.sin(a0)
                    y1, z1 = wy + r_tire * math.cos(a1), z_axle + r_tire * math.sin(a1)
                    _add(
                        [[x_in, y0, z0], [x_out, y0, z0], [x_out, y1, z1], [x_in, y1, z1]],
                        w_ref,
                        (26, 28, 32),
                        layer=2,
                        shininess=8.0,
                        spec=0.08,
                        ambient=0.40,
                    )
                # Outer rubber sidewall + brushed alloy wheel rim + center cap (Layer 3 so wheel is NEVER cut by fender!)
                outer_tire = [[x_out, wy + r_tire * math.cos(a), z_axle + r_tire * math.sin(a)] for a in w_angs]
                outer_rim = [[x_out + sx * 0.0002, wy + r_rim * math.cos(a), z_axle + r_rim * math.sin(a)] for a in w_angs]
                outer_hub = [[x_out + sx * 0.0004, wy + r_hub * math.cos(a), z_axle + r_hub * math.sin(a)] for a in w_angs]
                _add(outer_tire, w_ref, (28, 30, 34), layer=3, shininess=10.0, spec=0.10, explicit_n=(sx, 0.0, 0.0))
                _add(outer_rim, w_ref, alloy_col, layer=3, shininess=44.0, spec=0.60, ambient=0.52, explicit_n=(sx, 0.0, 0.0))
                _add(outer_hub, w_ref, (44, 48, 54), layer=3, shininess=18.0, spec=0.20, explicit_n=(sx, 0.0, 0.0))
                inner_tire = [[x_in, wy + r_tire * math.cos(a), z_axle + r_tire * math.sin(a)] for a in w_angs]
                _add(inner_tire, w_ref, (24, 26, 30), layer=1, shininess=6.0, spec=0.05, explicit_n=(-sx, 0.0, 0.0))

        # 3. Sculpted inward-tapered SUV cabin / greenhouse (Layer 4)
        cabin_rings = [
            [[-0.0140, -0.0285, 0.0148], [-0.0140, +0.0150, 0.0152], [+0.0140, +0.0150, 0.0152], [+0.0140, -0.0285, 0.0148]],
            [[-0.0110, -0.0218, 0.0228], [-0.0110, +0.0052, 0.0230], [+0.0110, +0.0052, 0.0230], [+0.0110, -0.0218, 0.0228]],
        ]
        _loft(cabin_rings, (0.0, -0.006, 0.0185), None, layer=4, shininess=28.0, spec=0.34, ambient=0.46)

        # 3D Wing Side Mirrors near A-pillars (Layer 4)
        for sx in (-1.0, 1.0):
            m_in, m_out = sx * 0.0142, sx * 0.0184
            m_rings = [
                [[m_in, 0.0085, 0.0146], [m_in, 0.0120, 0.0146], [m_in, 0.0120, 0.0168], [m_in, 0.0085, 0.0168]],
                [[m_out, 0.0090, 0.0149], [m_out, 0.0116, 0.0149], [m_out, 0.0116, 0.0166], [m_out, 0.0090, 0.0166]],
            ]
            _loft(m_rings, (sx * 0.0163, 0.0102, 0.0158), None, layer=4, shininess=28.0, spec=0.32, ambient=0.45)

        # 4. Glossy tinted windows with sky-reflection sheen + fascia details (Layer 5)
        ws_n = (0.0, 0.64, 0.77)
        _add([[-0.0120, 0.0148, 0.0154], [+0.0120, 0.0148, 0.0154], [+0.0098, 0.0058, 0.0226], [-0.0098, 0.0058, 0.0226]], (0.0, 0.0, 0.015), glass_col, layer=5, shininess=48.0, spec=0.65, ambient=0.42, explicit_n=ws_n)
        _add([[-0.0092, 0.0141, 0.0161], [-0.0018, 0.0141, 0.0161], [-0.0052, 0.0067, 0.0221], [-0.0090, 0.0067, 0.0221]], (0.0, 0.0, 0.015), glass_hi, layer=5, shininess=60.0, spec=0.52, ambient=0.52, explicit_n=ws_n)

        rw_n = (0.0, -0.74, 0.67)
        _add([[-0.0116, -0.0281, 0.0152], [+0.0116, -0.0281, 0.0152], [+0.0096, -0.0222, 0.0224], [-0.0096, -0.0222, 0.0224]], (0.0, 0.0, 0.015), glass_col, layer=5, shininess=48.0, spec=0.60, ambient=0.42, explicit_n=rw_n)

        for sx in (-1.0, 1.0):
            sw_n = (sx * 0.93, 0.0, 0.37)
            for yb0, yb1, yt0, yt1 in ((+0.0008, +0.0115, +0.0008, +0.0046), (-0.0122, -0.0012, -0.0115, -0.0012), (-0.0235, -0.0142, -0.0205, -0.0138)):
                _add([[sx * 0.0137, yb0, 0.0155], [sx * 0.0137, yb1, 0.0155], [sx * 0.0113, yt1, 0.0222], [sx * 0.0113, yt0, 0.0222]], (0.0, -0.005, 0.018), glass_col, layer=5, shininess=48.0, spec=0.58, ambient=0.42, explicit_n=sw_n)

        # Front grille + chrome slat + swept Porsche-style LED headlights
        _add([[-0.0076, 0.0353, 0.0047], [+0.0076, 0.0353, 0.0047], [+0.0068, 0.0334, 0.0094], [-0.0068, 0.0334, 0.0094]], (0.0, 0.02, 0.007), (26, 28, 32), layer=5, shininess=16.0, spec=0.14, explicit_n=(0.0, 0.94, 0.34))
        _add([[-0.0066, 0.0346, 0.0068], [+0.0066, 0.0346, 0.0068], [+0.0064, 0.0342, 0.0076], [-0.0064, 0.0342, 0.0076]], (0.0, 0.02, 0.007), chrome_col, layer=5, shininess=45.0, spec=0.55, explicit_n=(0.0, 0.94, 0.34))
        for sx in (-1.0, 1.0):
            hl_n = (sx * 0.28, 0.78, 0.56)
            _add([[sx * 0.0078, 0.0330, 0.0092], [sx * 0.0130, 0.0315, 0.0096], [sx * 0.0122, 0.0272, 0.0126], [sx * 0.0080, 0.0292, 0.0122]], (0.0, 0.02, 0.009), (182, 194, 204), layer=5, shininess=50.0, spec=0.65, ambient=0.68, explicit_n=hl_n)
            _add([[sx * 0.0088, 0.0326, 0.0098], [sx * 0.0120, 0.0314, 0.0101], [sx * 0.0115, 0.0286, 0.0120], [sx * 0.0089, 0.0299, 0.0118]], (0.0, 0.02, 0.009), (236, 246, 255), layer=5, shininess=64.0, spec=0.80, ambient=0.85, explicit_n=hl_n)

        # Rear diffuser + twin chrome exhausts + license plate + wrap-around LED taillights
        _add([[-0.0104, -0.0347, 0.0044], [+0.0104, -0.0347, 0.0044], [+0.0108, -0.0342, 0.0074], [-0.0108, -0.0342, 0.0074]], (0.0, -0.02, 0.006), trim_dark, layer=5, shininess=12.0, spec=0.10, explicit_n=(0.0, -0.98, 0.18))
        for sx in (-1.0, 1.0):
            _add([[sx * 0.0064, -0.0350, 0.0048], [sx * 0.0090, -0.0350, 0.0048], [sx * 0.0090, -0.0348, 0.0065], [sx * 0.0064, -0.0348, 0.0065]], (0.0, -0.02, 0.005), chrome_col, layer=5, shininess=55.0, spec=0.70, explicit_n=(0.0, -1.0, 0.0))
        _add([[-0.0042, -0.0343, 0.0078], [+0.0042, -0.0343, 0.0078], [+0.0042, -0.0338, 0.0106], [-0.0042, -0.0338, 0.0106]], (0.0, -0.02, 0.009), (225, 232, 238), layer=5, shininess=20.0, spec=0.18, explicit_n=(0.0, -0.98, 0.18))
        for sx in (-1.0, 1.0):
            tl_n = (sx * 0.16, -0.95, 0.25)
            _add([[sx * 0.0068, -0.0340, 0.0102], [sx * 0.0128, -0.0336, 0.0102], [sx * 0.0122, -0.0324, 0.0132], [sx * 0.0068, -0.0328, 0.0132]], (0.0, -0.02, 0.011), (36, 36, 188), layer=5, shininess=44.0, spec=0.52, ambient=0.62, explicit_n=tl_n)
            _add([[sx * 0.0078, -0.0339, 0.0109], [sx * 0.0118, -0.0336, 0.0109], [sx * 0.0115, -0.0328, 0.0124], [sx * 0.0078, -0.0331, 0.0124]], (0.0, -0.02, 0.011), (62, 76, 245), layer=5, shininess=50.0, spec=0.55, ambient=0.78, explicit_n=tl_n)

        # 5. Sleek chamfered matte-black FPV roof camera pod + 10-sided cylindrical lens barrel (Layer 6)
        pod_col = (34, 36, 40)
        pod_rings = [
            [[-0.0105, -0.0190, 0.0226], [+0.0105, -0.0190, 0.0226], [+0.0105, +0.0128, 0.0226], [-0.0105, +0.0128, 0.0226]],
            [[-0.0105, -0.0190, 0.0348], [+0.0105, -0.0190, 0.0348], [+0.0105, +0.0128, 0.0348], [-0.0105, +0.0128, 0.0348]],
            [[-0.0086, -0.0172, 0.0366], [+0.0086, -0.0172, 0.0366], [+0.0086, +0.0110, 0.0366], [-0.0086, +0.0110, 0.0366]],
        ]
        _loft(pod_rings, (0.0, -0.003, 0.029), pod_col, layer=6, shininess=10.0, spec=0.04, ambient=0.42)

        l_n = 10
        l_angs = [2.0 * math.pi * k / l_n for k in range(l_n)]
        l_cz = 0.0294
        l_rad = 0.0056
        l_y0, l_y1 = 0.0126, 0.0208
        l_ref = (0.0, 0.0168, l_cz)
        for k in range(l_n):
            a0, a1 = l_angs[k], l_angs[(k + 1) % l_n]
            x0, z0 = l_rad * math.cos(a0), l_cz + l_rad * math.sin(a0)
            x1, z1 = l_rad * math.cos(a1), l_cz + l_rad * math.sin(a1)
            _add([[x0, l_y0, z0], [x1, l_y0, z1], [x1, l_y1, z1], [x0, l_y1, z0]], l_ref, (30, 32, 36), layer=6, shininess=18.0, spec=0.14, ambient=0.40)
        bezel_pts = [[l_rad * math.cos(a), l_y1, l_cz + l_rad * math.sin(a)] for a in l_angs]
        _add(bezel_pts, l_ref, (50, 54, 62), layer=6, shininess=30.0, spec=0.28, explicit_n=(0.0, 1.0, 0.0))

        sh_angles = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
        sh_outer = np.column_stack([0.0205 * np.cos(sh_angles), 0.0395 * np.sin(sh_angles), np.zeros_like(sh_angles)])
        sh_inner = np.column_stack([0.0165 * np.cos(sh_angles), 0.0345 * np.sin(sh_angles), np.zeros_like(sh_angles)])
        ant_loc = np.array(
            [
                [0.0, -0.003, 0.0366],
                [0.0005, -0.002, 0.0415],
                [0.0020, 0.0005, 0.0462],
                [0.0048, 0.0045, 0.0504],
                [0.0082, 0.0095, 0.0534],
                [0.0110, 0.0132, 0.0550],
            ],
            dtype=np.float64,
        )

        return {
            "verts": np.asarray(verts_all, dtype=np.float64),
            "slices": face_slices,
            "normals": np.asarray(normals_loc, dtype=np.float64),
            "centers": np.asarray(centers_loc, dtype=np.float64),
            "layers": np.asarray(layers, dtype=np.int32),
            "is_body": np.asarray(is_body_col, dtype=bool),
            "fixed_bgr": np.asarray(fixed_bgrs, dtype=np.float64),
            "shininess": np.asarray(shininess_arr, dtype=np.float64),
            "spec": np.asarray(spec_arr, dtype=np.float64),
            "ambient": np.asarray(ambient_arr, dtype=np.float64),
            "sh_outer": sh_outer,
            "sh_inner": sh_inner,
            "ant_loc": ant_loc,
            "lens_y": l_y1,
            "lens_cz": l_cz,
        }

    _SUV_MESH_CACHE: dict[str, object] | None = None

    def _render_rival_car(
        self,
        canvas: np.ndarray,
        rival: RivalCarVisual,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
    ) -> None:
        """Vectorized sculpted 3D Porsche-style mini-SUV FPV RC car renderer (~1.5 ms on CPU)."""
        if GateArenaRenderer._SUV_MESH_CACHE is None:
            GateArenaRenderer._SUV_MESH_CACHE = self._build_suv_mesh_template()
        mesh = GateArenaRenderer._SUV_MESH_CACHE

        c, s = math.cos(rival.heading), math.sin(rival.heading)
        rot = np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        origin = np.array([rival.x, rival.y, 0.0], dtype=np.float64)
        w_img, h_img = canvas.shape[1], canvas.shape[0]

        # 1. Soft two-layer elliptical ambient occlusion shadow under the chassis & tires
        if self.realism.cast_shadow_alpha > 0.01:
            for sh_pts, a_mult in ((mesh["sh_outer"], 0.50), (mesh["sh_inner"], 0.80)):  # type: ignore[index]
                pts_w = (sh_pts @ rot.T) + origin
                self._draw_3d_polygon(
                    canvas,
                    pts_w,
                    (14, 16, 20),
                    r_wc,
                    cam_pos,
                    alpha=min(0.65, self.realism.cast_shadow_alpha * a_mult),
                )

        # 2. Vectorized world/camera transforms, backface culling, and Blinn-Phong lighting across ALL faces at once!
        verts_w = (mesh["verts"] @ rot.T) + origin  # type: ignore[operator,index]
        verts_cam = (verts_w - cam_pos[None, :]) @ r_wc.T
        if float(np.max(verts_cam[:, 2])) <= 0.025:
            return
        safe_z = np.maximum(verts_cam[:, 2], 0.015)
        u_all = self.fx * (verts_cam[:, 0] / safe_z) + self.cx
        v_all = self.fy * (verts_cam[:, 1] / safe_z) + self.cy
        if float(np.max(u_all)) < 0 or float(np.min(u_all)) >= w_img or float(np.max(v_all)) < 0 or float(np.min(v_all)) >= h_img:
            return
        uv_int = np.round(np.stack([u_all, v_all], axis=-1)).astype(np.int32)

        normals_w = mesh["normals"] @ rot.T  # type: ignore[operator,index]
        centers_w = (mesh["centers"] @ rot.T) + origin  # type: ignore[operator,index]
        to_cam = cam_pos[None, :] - centers_w
        to_cam_len = np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-6)
        to_cam_u = to_cam / to_cam_len
        ndotv = np.sum(normals_w * to_cam_u, axis=1)
        centers_cam_z = (centers_w - cam_pos[None, :]) @ r_wc[2, :]

        vis_idx = np.nonzero((ndotv > -0.02) & (centers_cam_z > 0.015))[0]
        if len(vis_idx) == 0:
            return

        # Vectorized hemisphere + key/fill diffuse + Blinn-Phong specular shading
        ld = self._light_dir
        fill_vec = np.array([-ld[0], -ld[1], 0.55], dtype=np.float64)
        fill_vec /= float(np.linalg.norm(fill_vec))

        n_vis = normals_w[vis_idx]
        v_vis = to_cam_u[vis_idx]
        diff = np.maximum(0.0, n_vis @ ld)
        fill = np.maximum(0.0, n_vis @ fill_vec) * 0.16
        hemi = 0.5 + 0.5 * n_vis[:, 2]
        illum = mesh["ambient"][vis_idx] + 0.18 * hemi + 0.42 * diff + fill  # type: ignore[index]

        h_vec = ld[None, :] + v_vis
        h_vec /= np.maximum(np.linalg.norm(h_vec, axis=1, keepdims=True), 1e-6)
        ndh = np.maximum(0.0, np.sum(n_vis * h_vec, axis=1))
        spec = (ndh ** mesh["shininess"][vis_idx]) * mesh["spec"][vis_idx]  # type: ignore[index]

        base_bgr = mesh["fixed_bgr"][vis_idx].copy()  # type: ignore[index]
        body_mask = mesh["is_body"][vis_idx]  # type: ignore[index]
        base_bgr[body_mask] = np.array(rival.color_bgr, dtype=np.float64)

        spec_tint = np.array([240.0, 248.0, 255.0], dtype=np.float64)
        shaded_bgr = np.clip(base_bgr * illum[:, None] + spec[:, None] * spec_tint[None, :], 0.0, 255.0).astype(np.int32)

        # Painter sort visible faces by (layer ascending, camera depth descending)
        layers_vis = mesh["layers"][vis_idx]  # type: ignore[index]
        depths_vis = centers_cam_z[vis_idx]
        order = np.lexsort((-depths_vis, layers_vis))

        slices = mesh["slices"]  # type: ignore[index]
        z_all = verts_cam[:, 2]
        for oi in order:
            fi = int(vis_idx[oi])
            s0, s1 = slices[fi]
            col = (int(shaded_bgr[oi, 0]), int(shaded_bgr[oi, 1]), int(shaded_bgr[oi, 2]))
            if float(np.min(z_all[s0:s1])) > 0.018:
                cv2.fillPoly(canvas, [uv_int[s0:s1]], col, lineType=cv2.LINE_AA)
            else:
                clipped = self._clip_polygon_near_plane(verts_cam[s0:s1], z_near=0.012)
                if clipped is not None:
                    cu = self.fx * (clipped[:, 0] / clipped[:, 2]) + self.cx
                    cv_y = self.fy * (clipped[:, 1] / clipped[:, 2]) + self.cy
                    cpoly = np.round(np.stack([cu, cv_y], axis=-1)).astype(np.int32)
                    cv2.fillPoly(canvas, [cpoly], col, lineType=cv2.LINE_AA)

        # 3. Crisp optical glass lens & blue anti-reflective catchlight on front of lens barrel
        l_y1 = float(mesh["lens_y"])  # type: ignore[arg-type]
        l_cz = float(mesh["lens_cz"])  # type: ignore[arg-type]
        if float(np.dot(rot @ np.array([0.0, 1.0, 0.0]), cam_pos - (origin + np.array([0.0, 0.0, l_cz])))) > 0.05:
            lens_center = (np.array([[0.0, l_y1 + 0.0004, l_cz]]) @ rot.T) + origin
            uv_l, zc_l = self._project_points(lens_center, r_wc, cam_pos)
            if float(zc_l[0]) > 0.04:
                r_px = max(2, int(round(self.fx * 0.0042 / float(zc_l[0]))))
                lc = (int(round(uv_l[0, 0])), int(round(uv_l[0, 1])))
                cv2.circle(canvas, lc, r_px, (16, 18, 22), -1, cv2.LINE_AA)
                cv2.circle(canvas, lc, max(1, int(r_px * 0.72)), (56, 36, 24), -1, cv2.LINE_AA)
                cv2.circle(canvas, lc, max(1, int(r_px * 0.36)), (12, 14, 18), -1, cv2.LINE_AA)
                if r_px >= 4:
                    cv2.circle(canvas, (lc[0] - r_px // 3, lc[1] - r_px // 3), max(1, r_px // 4), (215, 236, 250), -1, cv2.LINE_AA)

        # 4. Smooth curved black wire WiFi antenna rising from top of camera pod
        ant_w = (mesh["ant_loc"] @ rot.T) + origin  # type: ignore[operator,index]
        uv_a, zc_a = self._project_points(ant_w, r_wc, cam_pos)
        if float(np.min(zc_a)) > 0.04:
            pts_i = np.round(uv_a).astype(np.int32)
            cv2.polylines(canvas, [pts_i], False, (24, 26, 30), 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts_i[-1]), 2, (20, 22, 26), -1, cv2.LINE_AA)

        # 5. Optional bonus ArUco #70/#71 sticker on rear/side of matte-black camera pod
        if rival.show_marker:
            tex = self._marker_textures.get(rival.marker_id)
            if tex is not None:
                ms = 0.0145
                cz = 0.0288
                pod_tag_faces = (
                    (np.array([0.0, -1.0, 0.0]), [[-ms * 0.5, -0.0194, cz + ms * 0.5], [ms * 0.5, -0.0194, cz + ms * 0.5], [ms * 0.5, -0.0194, cz - ms * 0.5], [-ms * 0.5, -0.0194, cz - ms * 0.5]]),
                    (np.array([1.0, 0.0, 0.0]), [[0.0109, -ms * 0.5, cz + ms * 0.5], [0.0109, ms * 0.5, cz + ms * 0.5], [0.0109, ms * 0.5, cz - ms * 0.5], [0.0109, -ms * 0.5, cz - ms * 0.5]]),
                    (np.array([-1.0, 0.0, 0.0]), [[-0.0109, ms * 0.5, cz + ms * 0.5], [-0.0109, -ms * 0.5, cz + ms * 0.5], [-0.0109, -ms * 0.5, cz - ms * 0.5], [-0.0109, ms * 0.5, cz - ms * 0.5]]),
                )
                for n_loc, q_loc in pod_tag_faces:
                    n_w = rot @ n_loc
                    if float(np.dot(n_w, cam_pos - (origin + np.array([0.0, 0.0, cz])))) > 0.12:
                        self._warp_3d_quad(
                            canvas,
                            tex,
                            (np.asarray(q_loc, dtype=np.float64) @ rot.T) + origin,
                            r_wc,
                            cam_pos,
                            shade=0.92,
                            depth_blur_sigma=self._depth_blur_for_distance(dist_m),
                        )

    def _apply_camera_optics(self, img: np.ndarray, yaw_rate_rps: float) -> np.ndarray:
        """Apply (k1, k2) radial lens distortion, lens softness, motion blur, RTSP artifacts, vignette & grain."""
        if self.realism.black_frame_prob > 0.0 and self._rng.random() < self.realism.black_frame_prob:
            return np.zeros_like(img)

        out = img

        # 1. Full (k1, k2) radial lens distortion
        if self._dist_map1 is not None and self._dist_map2 is not None:
            out = cv2.remap(
                out,
                self._dist_map1,
                self._dist_map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 2. Base lens softness
        if self.realism.lens_blur_sigma > 0.05:
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=self.realism.lens_blur_sigma, sigmaY=self.realism.lens_blur_sigma)

        # 3. Horizontal turn motion blur
        if self.realism.motion_blur_scale > 0.0:
            ksize = int(round(abs(yaw_rate_rps) * self.realism.motion_blur_scale))
            if ksize >= 3:
                if ksize % 2 == 0:
                    ksize += 1
                ksize = min(ksize, 27)
                out = cv2.blur(out, (ksize, 1))

        # 4. Auto-exposure flicker + radial lens vignette
        gain = 1.0
        if self.realism.brightness_jitter > 0.0:
            gain += float(self._rng.uniform(-self.realism.brightness_jitter, self.realism.brightness_jitter))
        if self._vignette_u8 is not None:
            out = cv2.multiply(out, self._vignette_u8, scale=gain / 255.0)
        elif abs(gain - 1.0) > 1e-4:
            out = cv2.convertScaleAbs(out, alpha=gain, beta=0.0)

        # 5. RTSP / H.264 4:2:0 chroma subsampling
        if self.realism.chroma_420 and (out.shape[0] % 2 == 0) and (out.shape[1] % 2 == 0):
            yuv = cv2.cvtColor(out, cv2.COLOR_BGR2YUV_I420)
            out = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

        # 6. Subtle DCT/H.264 blockiness artifacts on markers and edges
        if self.realism.jpeg_artifact_quality > 0:
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.realism.jpeg_artifact_quality)])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    out = dec

        # 7. CMOS sensor grain
        if self._noise_pool:
            noise = self._noise_pool[int(self._rng.integers(0, len(self._noise_pool)))]
            out = cv2.add(out, noise, dtype=cv2.CV_8U)

        return out

    def render(
        self,
        layout: GateArenaLayout,
        *,
        car_x: float,
        car_y: float,
        heading: float,
        speed_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        traffic_light_state: TrafficLightState = "green",
        other_cars: Sequence[RivalCarVisual] = (),
    ) -> np.ndarray:
        """Render one 640x360 realistic FPV frame of the 4x4 m room, 10 ArUco gates, and traffic light."""
        w, h = self.camera.width, self.camera.height
        canvas = np.empty((h, w, 3), dtype=np.uint8)

        # Speed-gated 3-axis chassis vibration jitter (strictly zero when stationary)
        roll_deg = self.camera.roll_deg
        pitch_deg = self.camera.pitch_deg
        cam_h = self.camera.cam_height_m
        motion_factor = 0.0 if abs(speed_mps) < 0.02 else min(1.0, abs(speed_mps) / 0.65)
        if motion_factor > 0.0:
            if self.realism.roll_jitter_deg > 0.0:
                amp = self.realism.roll_jitter_deg * motion_factor
                roll_deg += float(self._rng.uniform(-amp, amp))
            if self.realism.pitch_jitter_deg > 0.0:
                amp = self.realism.pitch_jitter_deg * motion_factor
                pitch_deg += float(self._rng.uniform(-amp, amp))
            if self.realism.height_jitter_m > 0.0:
                amp = self.realism.height_jitter_m * motion_factor
                cam_h = max(0.015, cam_h + float(self._rng.uniform(-amp, amp)))

        r_wc, cam_pos = self._camera_matrices(
            car_x=car_x,
            car_y=car_y,
            heading=heading,
            pitch_deg=pitch_deg,
            roll_rad=math.radians(roll_deg),
            cam_height_m=cam_h,
        )

        # 1. Floor + 4x4 m neon-city perimeter walls + glowing side light rails + cast shadows
        glow_half = np.zeros((max(1, h // 2), max(1, w // 2), 3), dtype=np.uint8)
        self._render_floor_and_room_walls(canvas, r_wc, cam_pos, layout.room_half_size_m)
        self._render_perimeter_side_lights(canvas, glow_half, r_wc, cam_pos, layout.room_half_size_m)
        self._render_cast_shadows(canvas, layout, r_wc, cam_pos)

        # 2. Painter's back-to-front depth sort (by camera forward depth zc) across all 3D scene objects
        fwd_x, fwd_y = math.cos(heading), math.sin(heading)
        drawables: list[tuple[float, float, str, object]] = []

        for prop in layout.props:
            zc = (prop.x - car_x) * fwd_x + (prop.y - car_y) * fwd_y
            if zc > -prop.collision_radius_m:
                drawables.append((zc, math.hypot(prop.x - car_x, prop.y - car_y), "prop", prop))

        for gate in layout.gates:
            zc = (gate.x - car_x) * fwd_x + (gate.y - car_y) * fwd_y
            if zc > -0.15:
                drawables.append((zc, math.hypot(gate.x - car_x, gate.y - car_y), "gate", gate))

        tl = layout.traffic_light
        zc_tl = (tl.x - car_x) * fwd_x + (tl.y - car_y) * fwd_y
        if zc_tl > -0.08:
            drawables.append((zc_tl, math.hypot(tl.x - car_x, tl.y - car_y), "traffic_light", tl))

        for rival in other_cars:
            zc = (rival.x - car_x) * fwd_x + (rival.y - car_y) * fwd_y
            if zc > 0.02:
                drawables.append((zc, math.hypot(rival.x - car_x, rival.y - car_y), "rival", rival))

        drawables.sort(key=lambda item: item[0], reverse=True)

        for _zc, dist_m, kind, obj in drawables:
            if kind == "prop":
                self._render_prop(canvas, obj, r_wc, cam_pos, glow_half=glow_half)  # type: ignore[arg-type]
            elif kind == "gate":
                self._render_gate(
                    canvas,
                    obj,  # type: ignore[arg-type]
                    r_wc,
                    cam_pos,
                    dist_m,
                    glow_half=glow_half,
                    deferred_markers=None,
                    skip_markers=True,
                )
            elif kind == "traffic_light":
                self._render_traffic_light(
                    canvas,
                    obj,  # type: ignore[arg-type]
                    traffic_light_state,
                    r_wc,
                    cam_pos,
                    dist_m,
                    glow_half=glow_half,
                    deferred_tl=None,
                    skip_screen=True,
                )

        # 3. Single fast half-res neon bloom pass (~1.2 ms) BEFORE crisp depth-sorted foreground details
        bloom_h = cv2.GaussianBlur(glow_half, (15, 15), 4.6)
        bloom_full = cv2.resize(bloom_h, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(canvas, 1.0, bloom_full, 0.62, 0.0, dst=canvas)

        # 4. Crisp depth-sorted foreground pass (back-to-front: gate ArUco plaques, #60 TL screen, 3D rival cars)
        for _zc, dist_m, kind, obj in drawables:
            if kind == "gate":
                self._render_gate_markers_only(canvas, obj, r_wc, cam_pos, dist_m)  # type: ignore[arg-type]
            elif kind == "traffic_light":
                self._render_traffic_light_screen_only(canvas, obj, traffic_light_state, r_wc, cam_pos, dist_m)  # type: ignore[arg-type]
            elif kind == "rival":
                self._render_rival_car(canvas, obj, r_wc, cam_pos, dist_m)  # type: ignore[arg-type]

        return self._apply_camera_optics(canvas, yaw_rate_rps)

    def render_top_down(
        self,
        layout: GateArenaLayout,
        *,
        car_x: float,
        car_y: float,
        heading: float,
        target_gate: int | None,
        gates_passed: int,
        traffic_light_state: TrafficLightState,
        size: int = 360,
        other_cars: Sequence[RivalCarVisual] = (),
    ) -> np.ndarray:
        """Render a crisp 4x4 m top-down minimap showing gates, order arrows, FOV cone, props, and traffic light."""
        room_half = layout.room_half_size_m
        floor = _build_floor_texture(self.floor_theme, size_px=1200)
        canvas = cv2.resize(floor, (size, size), interpolation=cv2.INTER_AREA)

        def _w2px(wx: float, wy: float) -> tuple[int, int]:
            u = int(round(((wx + room_half) / (2.0 * room_half)) * (size - 1)))
            v = int(round(((wy + room_half) / (2.0 * room_half)) * (size - 1)))
            return (u, v)

        ppm = size / (2.0 * room_half)

        # Neon dashed 2x2 m racing-zone perimeter guide on minimap
        z_a = _w2px(-1.0, -1.0)
        z_b = _w2px(1.0, 1.0)
        zone_col = (220, 170, 50) if self.floor_theme != "white_surface" else (200, 130, 35)
        for seg_start, seg_end in (
            (z_a, (z_b[0], z_a[1])),
            ((z_b[0], z_a[1]), z_b),
            (z_b, (z_a[0], z_b[1])),
            ((z_a[0], z_b[1]), z_a),
        ):
            steps = 16
            for k in range(0, steps, 2):
                p1 = (
                    int(seg_start[0] + (seg_end[0] - seg_start[0]) * k / steps),
                    int(seg_start[1] + (seg_end[1] - seg_start[1]) * k / steps),
                )
                p2 = (
                    int(seg_start[0] + (seg_end[0] - seg_start[0]) * (k + 1) / steps),
                    int(seg_start[1] + (seg_end[1] - seg_start[1]) * (k + 1) / steps),
                )
                cv2.line(canvas, p1, p2, zone_col, 1, cv2.LINE_AA)

        # Glowing cyan 4x4 m neon arena border
        cv2.rectangle(canvas, (1, 1), (size - 2, size - 2), (245, 190, 45), 2)

        # Draw neon trackside props outside 2.5x2.5 m
        for prop in layout.props:
            c_px = _w2px(prop.x, prop.y)
            if prop.kind == "cone":
                r_px = max(4, int(round(0.5 * prop.width_m * ppm)))
                cv2.circle(canvas, c_px, r_px, (30, 36, 48), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, c_px, max(2, int(r_px * 0.65)), (45, 165, 255), thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, c_px, r_px, (255, 210, 50), thickness=1, lineType=cv2.LINE_AA)
            else:
                hw_p = 0.5 * prop.width_m
                hd_p = 0.5 * prop.depth_m
                cp, sp = math.cos(prop.yaw), math.sin(prop.yaw)
                corners_m = [(-hw_p, -hd_p), (hw_p, -hd_p), (hw_p, hd_p), (-hw_p, hd_p)]
                pts_px = np.array(
                    [_w2px(prop.x + lx * cp - ly * sp, prop.y + lx * sp + ly * cp) for lx, ly in corners_m],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(canvas, pts_px, (26, 30, 40), lineType=cv2.LINE_AA)
                edge_c = (225, 85, 245) if prop.kind == "crate" else (255, 210, 50)
                cv2.polylines(canvas, [pts_px], True, edge_c, 1, lineType=cv2.LINE_AA)
                if prop.kind == "chair":
                    cv2.circle(canvas, c_px, 3, (255, 248, 220), -1, cv2.LINE_AA)

        # Subtle sequential path guide connecting gates 1 -> 10
        for i in range(len(layout.gates) - 1):
            g1, g2 = layout.gates[i], layout.gates[i + 1]
            col = (70, 190, 95) if (g1.gate_number <= gates_passed) else (130, 145, 165)
            cv2.line(canvas, _w2px(g1.x, g1.y), _w2px(g2.x, g2.y), col, 1, cv2.LINE_AA)

        # Draw all 10 gates with pillar ticks, forward arrows, and numbers
        half_out = 0.5 * layout.spec.geometry.outer_width_m
        for gate in layout.gates:
            p1_w, p2_w = gate.arch_endpoints_xy(half_out)
            p1, p2 = _w2px(*p1_w), _w2px(*p2_w)
            center = _w2px(gate.x, gate.y)

            if gate.gate_number <= gates_passed:
                g_col = (55, 210, 85)     # Passed = green
                thick = 3
            elif gate.gate_number == target_gate:
                g_col = (20, 220, 255)    # Current target = bright yellow-gold
                thick = 5
            else:
                g_col = gate.color_bgr
                thick = 3

            cv2.line(canvas, p1, p2, g_col, thick, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, (25, 28, 34), -1)
            cv2.circle(canvas, p2, 3, (25, 28, 34), -1)

            # Forward direction arrow
            fx, fy = gate.forward_xy
            tip = _w2px(gate.x + 0.13 * fx, gate.y + 0.13 * fy)
            cv2.arrowedLine(canvas, center, tip, g_col, 2, cv2.LINE_AA, tipLength=0.38)

            # Gate number pill
            lbl = str(gate.gate_number)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            tx = max(4, min(size - tw - 6, center[0] - tw // 2))
            ty = max(th + 4, min(size - 4, center[1] - 6))
            cv2.rectangle(canvas, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (24, 28, 34), -1)
            cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 248, 252), 1, cv2.LINE_AA)

        # Traffic light status beacon next to Gate 1
        tl = layout.traffic_light
        tl_px = _w2px(tl.x, tl.y)
        tl_bgr = (40, 45, 255) if traffic_light_state == "red" else (30, 225, 255) if traffic_light_state == "yellow" else (55, 235, 70)
        cv2.circle(canvas, tl_px, 6, (20, 22, 26), -1, cv2.LINE_AA)
        cv2.circle(canvas, tl_px, 4, tl_bgr, -1, cv2.LINE_AA)

        # Car camera FOV cone (subtle translucent wedge)
        car_px = _w2px(car_x, car_y)
        fov_half = math.radians(self.camera.fov_h_deg * 0.5)
        cone_len = 0.75
        cone_l = _w2px(car_x + cone_len * math.cos(heading - fov_half), car_y + cone_len * math.sin(heading - fov_half))
        cone_r = _w2px(car_x + cone_len * math.cos(heading + fov_half), car_y + cone_len * math.sin(heading + fov_half))
        cone_overlay = canvas.copy()
        cv2.fillConvexPoly(cone_overlay, np.array([car_px, cone_l, cone_r], dtype=np.int32), (255, 230, 120), cv2.LINE_AA)
        cv2.addWeighted(cone_overlay, 0.16, canvas, 0.84, 0.0, dst=canvas)

        # Photographic top-down RC car sprites (scaled cleanly for clear readability like Phase 1 minimap)
        car_len_px = max(20.0, min(32.0, size * 0.068))
        car_wid_px = car_len_px * (3.0 / 6.5)

        # Optional rival cars (M10): draw tinted top-down RC car sprites (e.g. red Car 2) + subtle FOV wedge
        for rival in other_cars:
            rpx = _w2px(rival.x, rival.y)
            r_cone_l = _w2px(rival.x + 0.55 * math.cos(rival.heading - fov_half), rival.y + 0.55 * math.sin(rival.heading - fov_half))
            r_cone_r = _w2px(rival.x + 0.55 * math.cos(rival.heading + fov_half), rival.y + 0.55 * math.sin(rival.heading + fov_half))
            r_ov = canvas.copy()
            cv2.fillConvexPoly(r_ov, np.array([rpx, r_cone_l, r_cone_r], dtype=np.int32), rival.color_bgr, cv2.LINE_AA)
            cv2.addWeighted(r_ov, 0.12, canvas, 0.88, 0.0, dst=canvas)

            drew_rival = draw_car_top_sprite(
                canvas,
                float(rpx[0]),
                float(rpx[1]),
                rival.heading,
                car_len_px,
                car_wid_px,
                tint_bgr=rival.color_bgr,
                shadow_alpha=0.45,
            )
            if not drew_rival:
                rtip = _w2px(rival.x + 0.09 * math.cos(rival.heading), rival.y + 0.09 * math.sin(rival.heading))
                cv2.circle(canvas, rpx, 5, rival.color_bgr, -1, cv2.LINE_AA)
                cv2.line(canvas, rpx, rtip, (255, 255, 255), 2, cv2.LINE_AA)

        # Ego car photographic top-down RC car sprite (matches Phase 1 regular simulator)
        drew_ego = draw_car_top_sprite(
            canvas,
            float(car_px[0]),
            float(car_px[1]),
            heading,
            car_len_px,
            car_wid_px,
            tint_bgr=None,
            shadow_alpha=0.45,
        )
        if not drew_ego:
            nose_px = _w2px(car_x + 0.10 * math.cos(heading), car_y + 0.10 * math.sin(heading))
            cv2.circle(canvas, car_px, 6, (255, 110, 30), -1, cv2.LINE_AA)
            cv2.circle(canvas, car_px, 6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, car_px, nose_px, (255, 255, 255), 2, cv2.LINE_AA)

        return canvas
