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


# --- Cached floor & marker texture builders ---

_FLOOR_CACHE: dict[tuple[ArenaFloorTheme, int], np.ndarray] = {}


def _build_floor_texture(theme: ArenaFloorTheme, size_px: int = 1200) -> np.ndarray:
    """Build and cache a realistic 4.0 x 4.0 m floor texture with NO taped 2x2 m border."""
    key = (theme, size_px)
    cached = _FLOOR_CACHE.get(key)
    if cached is not None:
        return cached

    rng = np.random.default_rng(1001 if theme == "lab_tiles" else 2002 if theme == "dark_parquet" else 3003)

    if theme == "lab_tiles":
        # Light warm gray ceramic lab tiles (~33 cm tiles -> 12x12 grid across 4x4 m)
        img = np.full((size_px, size_px, 3), (186, 192, 196), dtype=np.uint8)
        n_tiles = 12
        tile_px = size_px / float(n_tiles)
        for ty in range(n_tiles):
            for tx in range(n_tiles):
                x1, y1 = int(round(tx * tile_px)), int(round(ty * tile_px))
                x2, y2 = int(round((tx + 1) * tile_px)), int(round((ty + 1) * tile_px))
                delta = int(rng.integers(-7, 8))
                col = (184 + delta, 190 + delta, 194 + delta)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, thickness=-1)
        # Subtle mineral speckle + grout seams
        speckle = rng.normal(0.0, 2.8, size=(size_px, size_px, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + speckle, 0, 255).astype(np.uint8)
        for i in range(1, n_tiles):
            p = int(round(i * tile_px))
            cv2.line(img, (p, 0), (p, size_px), (144, 150, 155), 2)
            cv2.line(img, (0, p), (size_px, p), (144, 150, 155), 2)

    elif theme == "dark_parquet":
        # Rich dark walnut wood planks with realistic staggered seams and grain streaks
        img = np.full((size_px, size_px, 3), (48, 66, 92), dtype=np.uint8)
        plank_h = max(12, size_px // 28)
        plank_w = max(48, size_px // 5)
        y = 0
        row = 0
        while y < size_px:
            y2 = min(size_px, y + plank_h)
            x_off = -(plank_w // 2) if (row % 2 == 1) else 0
            x = x_off
            while x < size_px:
                x1 = max(0, x)
                x2 = min(size_px, x + plank_w)
                if x2 > x1:
                    tone = int(rng.integers(-12, 13))
                    base = (
                        max(20, 44 + tone),
                        max(28, 62 + tone),
                        max(40, 88 + tone),
                    )
                    cv2.rectangle(img, (x1, y), (x2, y2), base, thickness=-1)
                    # Horizontal wood grain streaks inside plank
                    for _ in range(3):
                        gy = int(rng.integers(y, max(y + 1, y2)))
                        g_delta = int(rng.integers(-9, 10))
                        g_col = (
                            max(12, base[0] + g_delta),
                            max(18, base[1] + g_delta),
                            max(24, base[2] + g_delta),
                        )
                        cv2.line(img, (x1, gy), (x2, gy), g_col, 1)
                    cv2.line(img, (x1, y), (x1, y2), (24, 34, 48), 1)
                x += plank_w
            cv2.line(img, (0, y), (size_px, y), (22, 32, 46), 2)
            y = y2
            row += 1

    else:  # white_surface
        # Clean matte white studio/lab surface with very subtle lighting texture
        img = np.full((size_px, size_px, 3), (232, 234, 236), dtype=np.uint8)
        noise = rng.normal(0.0, 2.0, size=(size_px, size_px, 1)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 1.0)

    _FLOOR_CACHE[key] = img
    return img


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


def _render_traffic_light_face_bgr(
    state: TrafficLightState,
    anchor_sticker: np.ndarray,
) -> np.ndarray:
    """Render realistic smartphone screen (dark bezel + top ArUco #60 + 3 traffic light lenses)."""
    w, h = 160, 320
    img = np.full((h, w, 3), (20, 22, 26), dtype=np.uint8)
    # Outer metallic phone bezel
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (62, 66, 74), 3)

    # Top white strip hosting ArUco #60 anchor (matches user requirement: barcode at top of phone)
    # Must match TrafficLightPose.anchor_corners_local_m() aspect placement!
    # Phone body is 82 x 168 mm; anchor sticker outer is 40 x 40 mm centered at z = 168 - 4 - 16 - 5 = 143 mm
    # From top: 25 mm / 168 mm = 0.149 -> y_center = 48 px, sticker_px = round(40/82 * 160) = 78 px
    sticker_sz = 78
    sx1 = (w - sticker_sz) // 2
    sy1 = 9
    resized_anchor = cv2.resize(anchor_sticker, (sticker_sz, sticker_sz), interpolation=cv2.INTER_AREA)
    img[sy1 : sy1 + sticker_sz, sx1 : sx1 + sticker_sz] = resized_anchor

    # Traffic light display housing below the ArUco card
    tl_top = sy1 + sticker_sz + 14
    tl_bot = h - 14
    cv2.rectangle(img, (22, tl_top), (w - 22, tl_bot), (12, 13, 16), thickness=-1)
    cv2.rectangle(img, (22, tl_top), (w - 22, tl_bot), (46, 50, 58), thickness=2)

    cx = w // 2
    span = tl_bot - tl_top
    ys = (
        tl_top + int(span * 0.20),
        tl_top + int(span * 0.50),
        tl_top + int(span * 0.80),
    )
    radius = max(18, int(span * 0.135))

    lamps = (
        ("red", ys[0], (30, 32, 255), (22, 24, 64)),
        ("yellow", ys[1], (25, 225, 255), (18, 52, 64)),
        ("green", ys[2], (45, 245, 55), (20, 56, 22)),
    )
    for name, cy_l, lit_col, dim_col in lamps:
        if state == name:
            # Soft glowing halo around active traffic light lens
            halo = np.zeros_like(img)
            cv2.circle(halo, (cx, cy_l), int(radius * 1.65), lit_col, thickness=-1)
            halo = cv2.GaussianBlur(halo, (31, 31), 9.0)
            img = cv2.addWeighted(img, 1.0, halo, 0.65, 0.0)
            cv2.circle(img, (cx, cy_l), radius, lit_col, thickness=-1, lineType=cv2.LINE_AA)
            # Bright specular core
            cv2.circle(img, (cx, cy_l), int(radius * 0.52), (225, 250, 255) if name != "red" else (180, 195, 255), thickness=-1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(img, (cx, cy_l), radius, dim_col, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(img, (cx, cy_l), radius, (42, 46, 52), thickness=1, lineType=cv2.LINE_AA)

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
            self._marker_textures[rid] = _render_aruco_sticker_bgr(
                aruco_dict, rid, marker_px=96, quiet_px=12, border_bits=spec.aruco.border_bits
            )

        self._number_textures: dict[int, np.ndarray] = {
            g.gate_number: _render_number_badge_bgr(g.gate_number) for g in spec.build_gates()
        }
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
        """Render the 4x4 m floor via perspective homography + 4x4 m indoor classroom walls."""
        w, h = canvas.shape[1], canvas.shape[0]
        # Ceiling base fill above walls
        canvas[:] = (166, 172, 176)

        floor_tex = _build_floor_texture(self.floor_theme, size_px=1200)
        tex_sz = floor_tex.shape[0]
        world_span = 2.0 * room_half
        inv_ppm = world_span / float(tex_sz)

        # Floor texture pixel (u_f, v_f) -> world (X, Y, 0)
        # X = -room_half + u_f * inv_ppm, Y = -room_half + v_f * inv_ppm
        t_tex_to_world = np.array(
            [
                [inv_ppm, 0.0, -room_half],
                [0.0, inv_ppm, -room_half],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # World floor point (X, Y, 1) -> camera coords = R_wc @ ([X, Y, 0] - cam_pos)
        m_world_to_cam = np.column_stack([r_wc[:, 0], r_wc[:, 1], -(r_wc @ cam_pos)])
        homography = self.K @ m_world_to_cam @ t_tex_to_world

        border_col = (
            (176, 182, 186) if self.floor_theme == "lab_tiles"
            else (42, 58, 82) if self.floor_theme == "dark_parquet"
            else (225, 227, 230)
        )
        warped_floor = cv2.warpPerspective(
            floor_tex,
            homography,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_col,
        )
        # Only paint below-horizon floor pixels (where floor zc > 0)
        # Compute horizon line from camera forward-down projection
        # A ray at image pixel (u, v) points to world Z < 0 when (R_wc^T @ K^-1 @ [u,v,1])_z < 0
        # Equivalent linear test in (u, v): row_z @ [u, v, 1] < 0
        world_z_coeffs = (r_wc[:, 2] @ self._k_inv).astype(np.float32)
        ray_z = world_z_coeffs[0] * self._us_f32 + world_z_coeffs[1] * self._vs_f32 + world_z_coeffs[2]
        floor_mask = ray_z < -1e-4
        canvas[floor_mask] = warped_floor[floor_mask]

        # Overhead floor glare reflection band (fast uint8 additive specular sheen on floor only)
        if self.realism.floor_glare_strength > 0.01:
            gloss = 1.0 if self.floor_theme == "lab_tiles" else 0.7 if self.floor_theme == "dark_parquet" else 0.85
            add_u8 = np.clip(self._floor_glare_blob * (255.0 * self.realism.floor_glare_strength * gloss * 0.45), 0, 90).astype(np.uint8)
            add_u8[~floor_mask] = 0
            cv2.add(canvas, cv2.cvtColor(add_u8, cv2.COLOR_GRAY2BGR), dst=canvas)

        # Render 4 physical room perimeter walls at +/- room_half (height 1.1 m) with baseboard & lab accents
        wall_h = 1.15
        base_h = 0.085
        walls = (
            # (p1_xy, p2_xy, inward_normal, base_wall_bgr)
            ((-room_half, -room_half), (room_half, -room_half), (0.0, 1.0, 0.0), (176, 182, 186)),
            ((room_half, -room_half), (room_half, room_half), (-1.0, 0.0, 0.0), (168, 174, 178)),
            ((room_half, room_half), (-room_half, room_half), (0.0, -1.0, 0.0), (174, 180, 184)),
            ((-room_half, room_half), (-room_half, -room_half), (1.0, 0.0, 0.0), (164, 170, 175)),
        )
        for (x1, y1), (x2, y2), normal, wall_col in walls:
            mid = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, 0.25], dtype=np.float64)
            to_cam = cam_pos - mid
            if float(np.dot(normal, to_cam)) <= 0.0:
                continue
            shade = 0.86 + 0.14 * max(0.0, float(np.dot(normal, self._light_dir)))
            quad = np.array(
                [[x1, y1, 0.0], [x2, y2, 0.0], [x2, y2, wall_h], [x1, y1, wall_h]],
                dtype=np.float64,
            )
            self._draw_3d_polygon(canvas, quad, _shade_color(wall_col, shade), r_wc, cam_pos)
            # Baseboard trim strip along floor edge (gives clear depth perception of 4x4 m room walls)
            b_quad = np.array(
                [[x1, y1, 0.0], [x2, y2, 0.0], [x2, y2, base_h], [x1, y1, base_h]],
                dtype=np.float64,
            )
            self._draw_3d_polygon(canvas, b_quad, _shade_color((96, 106, 118), shade), r_wc, cam_pos)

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

    def _render_prop(
        self,
        canvas: np.ndarray,
        prop: ArenaProp,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
    ) -> None:
        """Render a rigid 3D box/crate/chair/cone room obstacle with shaded faces."""
        hw, hd, hh = 0.5 * prop.width_m, 0.5 * prop.depth_m, prop.height_m
        c, s = math.cos(prop.yaw), math.sin(prop.yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        origin = np.array([prop.x, prop.y, 0.0], dtype=np.float64)

        if prop.kind == "cone":
            # 4-sided traffic cone pyramid
            base = np.array([[-hw, -hd, 0.0], [hw, -hd, 0.0], [hw, hd, 0.0], [-hw, hd, 0.0]], dtype=np.float64)
            apex = np.array([[0.0, 0.0, hh]], dtype=np.float64)
            bw = (base @ rot.T) + origin
            aw = (apex @ rot.T) + origin
            for i in range(4):
                tri = np.array([bw[i], bw[(i + 1) % 4], aw[0]], dtype=np.float64)
                shade = 0.78 + 0.22 * ((i % 2) == 0)
                self._draw_3d_polygon(canvas, tri, _shade_color(prop.color_bgr, shade), r_wc, cam_pos)
            return

        # 3D box with visible side faces + top face
        corners_local = np.array(
            [
                [-hw, -hd, 0.0], [hw, -hd, 0.0], [hw, hd, 0.0], [-hw, hd, 0.0],
                [-hw, -hd, hh],  [hw, -hd, hh],  [hw, hd, hh],  [-hw, hd, hh],
            ],
            dtype=np.float64,
        )
        cw = (corners_local @ rot.T) + origin
        faces = (
            ((0, 1, 5, 4), (0.0, -1.0, 0.0)),
            ((1, 2, 6, 5), (1.0, 0.0, 0.0)),
            ((2, 3, 7, 6), (0.0, 1.0, 0.0)),
            ((3, 0, 4, 7), (-1.0, 0.0, 0.0)),
            ((4, 5, 6, 7), (0.0, 0.0, 1.0)),
        )
        outline = _shade_color(prop.color_bgr, 0.55)
        for idxs, n_loc in faces:
            n_w = rot @ np.array(n_loc, dtype=np.float64)
            face_pts = cw[list(idxs)]
            center = np.mean(face_pts, axis=0)
            if float(np.dot(n_w, cam_pos - center)) <= 0.0:
                continue
            shade = 0.62 + 0.38 * max(0.0, float(np.dot(n_w, self._light_dir)))
            self._draw_3d_polygon(canvas, face_pts, _shade_color(prop.color_bgr, shade), r_wc, cam_pos, outline_bgr=outline)

    def _render_gate(
        self,
        canvas: np.ndarray,
        gate: GatePose,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
    ) -> None:
        """Render a full 3D racing gate (arch, 3 mm sides, base feet, number, finish flags, ArUco)."""
        g = self.spec.geometry
        hi_w = 0.5 * g.inner_width_m
        ho_w = 0.5 * g.outer_width_m
        hi_h = g.inner_height_m
        ho_h = g.outer_height_m
        ch = g.chamfer_mm / 1000.0
        ht = 0.5 * (g.material_thickness_mm / 1000.0)
        foot_half_l = 0.5 * (g.foot_width_mm / 1000.0)
        foot_h = g.foot_height_mm / 1000.0

        # Determine which side faces the camera (strict front vs. back culling!)
        front_normal = gate.local_normal_to_world((0.0, -1.0, 0.0))
        to_cam = cam_pos - np.array([gate.x, gate.y, 0.5 * ho_h], dtype=np.float64)
        to_cam_unit = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        front_dot = float(np.dot(front_normal, to_cam_unit))
        viewing_front = front_dot >= 0.0
        visible_side = "front" if viewing_front else "back"
        vis_y = -ht if viewing_front else +ht
        vis_normal = front_normal if viewing_front else -front_normal

        face_shade = 0.72 + 0.28 * max(0.0, float(np.dot(vis_normal, self._light_dir)))
        face_col = _shade_color(gate.color_bgr, face_shade)
        edge_col = _shade_color(gate.color_bgr, face_shade * 0.68)
        outline_col = _shade_color(gate.color_bgr, face_shade * 0.52)

        # 1. Interlocking base stabilizer feet (perpendicular to gate plane at both pillars)
        for px in (-g.pillar_center_x_mm / 1000.0, +g.pillar_center_x_mm / 1000.0):
            foot_pts = gate.local_points_to_world(
                np.array(
                    [
                        [px, -foot_half_l, 0.0],
                        [px, +foot_half_l, 0.0],
                        [px, +foot_half_l, foot_h],
                        [px, -foot_half_l, foot_h],
                    ],
                    dtype=np.float64,
                )
            )
            self._draw_3d_polygon(canvas, foot_pts, edge_col, r_wc, cam_pos, outline_bgr=outline_col)

        # 2. Inner/outer 3 mm thickness strips (visible when viewed at oblique angles)
        side_quads = (
            # Left outer edge, left inner edge, right inner edge, right outer edge, top lintel edge
            [[-ho_w, -ht, 0.0], [-ho_w, ht, 0.0], [-ho_w, ht, ho_h - ch], [-ho_w, -ht, ho_h - ch]],
            [[-hi_w, -ht, 0.0], [-hi_w, ht, 0.0], [-hi_w, ht, hi_h - ch * 0.6], [-hi_w, -ht, hi_h - ch * 0.6]],
            [[hi_w, -ht, 0.0], [hi_w, ht, 0.0], [hi_w, ht, hi_h - ch * 0.6], [hi_w, -ht, hi_h - ch * 0.6]],
            [[ho_w, -ht, 0.0], [ho_w, ht, 0.0], [ho_w, ht, ho_h - ch], [ho_w, -ht, ho_h - ch]],
            [[-ho_w + ch, -ht, ho_h], [ho_w - ch, -ht, ho_h], [ho_w - ch, ht, ho_h], [-ho_w + ch, ht, ho_h]],
        )
        for sq in side_quads:
            self._draw_3d_polygon(canvas, gate.local_points_to_world(np.array(sq, dtype=np.float64)), edge_col, r_wc, cam_pos)

        # 3. Main visible arch face (decomposed into 3 clean convex polygons: left pillar, top lintel, right pillar)
        in_ch = ch * 0.55
        left_pillar = np.array(
            [
                [-ho_w, vis_y, 0.0],
                [-hi_w, vis_y, 0.0],
                [-hi_w, vis_y, hi_h - in_ch],
                [-hi_w + in_ch, vis_y, hi_h],
                [-ho_w + ch, vis_y, ho_h],
                [-ho_w, vis_y, ho_h - ch],
            ],
            dtype=np.float64,
        )
        top_lintel = np.array(
            [
                [-hi_w + in_ch, vis_y, hi_h],
                [hi_w - in_ch, vis_y, hi_h],
                [ho_w - ch, vis_y, ho_h],
                [-ho_w + ch, vis_y, ho_h],
            ],
            dtype=np.float64,
        )
        right_pillar = np.array(
            [
                [hi_w, vis_y, 0.0],
                [ho_w, vis_y, 0.0],
                [ho_w, vis_y, ho_h - ch],
                [ho_w - ch, vis_y, ho_h],
                [hi_w - in_ch, vis_y, hi_h],
                [hi_w, vis_y, hi_h - in_ch],
            ],
            dtype=np.float64,
        )
        for poly in (left_pillar, top_lintel, right_pillar):
            self._draw_3d_polygon(canvas, gate.local_points_to_world(poly), face_col, r_wc, cam_pos, outline_bgr=outline_col)

        # 4. Compute 3D depth blur & sticker glare for this gate
        depth_blur = self._depth_blur_for_distance(dist_m)
        # Specular glare peaks when view angle reflects overhead light
        half_vec = self._light_dir + to_cam_unit
        half_vec = half_vec / max(float(np.linalg.norm(half_vec)), 1e-6)
        spec_dot = max(0.0, float(np.dot(vis_normal, half_vec)))
        glare_amt = float(self.realism.sticker_glare_strength) * (spec_dot ** 3)
        sticker_shade = 0.88 + 0.12 * max(0.0, float(np.dot(vis_normal, self._light_dir)))

        # 5. Printed Gate Number badge on the lintel (offset beside top ArUco on front, centered on back)
        eps_y = -0.0005 if viewing_front else +0.0005
        right_sign = 1.0 if viewing_front else -1.0
        cz_num = g.lintel_center_z_mm / 1000.0
        num_hw = 0.020
        num_hh = 0.014
        num_cx = -0.056 * right_sign if viewing_front else 0.0
        num_quad_loc = np.array(
            [
                [num_cx - right_sign * num_hw, vis_y + eps_y, cz_num + num_hh],
                [num_cx + right_sign * num_hw, vis_y + eps_y, cz_num + num_hh],
                [num_cx + right_sign * num_hw, vis_y + eps_y, cz_num - num_hh],
                [num_cx - right_sign * num_hw, vis_y + eps_y, cz_num - num_hh],
            ],
            dtype=np.float64,
        )
        if abs(front_dot) > 0.08:
            self._warp_3d_quad(
                canvas,
                self._number_textures[gate.gate_number],
                gate.local_points_to_world(num_quad_loc),
                r_wc,
                cam_pos,
                shade=sticker_shade,
                glare_amount=glare_amt * 0.5,
                depth_blur_sigma=depth_blur,
            )

        # 6. Gate 10 checkered finish flags perched above left & right top shoulders
        if gate.definition.role == "finish":
            fw = self.spec.finish_flag_width_mm / 1000.0
            fh = self.spec.finish_flag_height_mm / 1000.0
            for side_s in (-1.0, 1.0):
                pole_x = side_s * (ho_w - ch * 0.9)
                pole_top = ho_h + fh + 0.012
                pole_pts = gate.local_points_to_world(
                    np.array([[pole_x, 0.0, ho_h - 0.004], [pole_x, 0.0, pole_top]], dtype=np.float64)
                )
                uv_p, zc_p = self._project_points(pole_pts, r_wc, cam_pos)
                if float(np.min(zc_p)) > 0.03:
                    cv2.line(
                        canvas,
                        tuple(np.round(uv_p[0]).astype(int)),
                        tuple(np.round(uv_p[1]).astype(int)),
                        (45, 48, 55),
                        2,
                        cv2.LINE_AA,
                    )
                fx_a = pole_x
                fx_b = pole_x + side_s * fw
                f_left, f_right = (min(fx_a, fx_b), max(fx_a, fx_b)) if viewing_front else (max(fx_a, fx_b), min(fx_a, fx_b))
                flag_quad = np.array(
                    [
                        [f_left, vis_y + eps_y, pole_top],
                        [f_right, vis_y + eps_y, pole_top],
                        [f_right, vis_y + eps_y, pole_top - fh],
                        [f_left, vis_y + eps_y, pole_top - fh],
                    ],
                    dtype=np.float64,
                )
                self._warp_3d_quad(
                    canvas,
                    self._flag_texture,
                    gate.local_points_to_world(flag_quad),
                    r_wc,
                    cam_pos,
                    shade=sticker_shade,
                    glare_amount=glare_amt * 0.4,
                    depth_blur_sigma=depth_blur,
                )

        # 7. Exact 3D double-sided ArUco markers (strictly only the side facing the camera!)
        if abs(front_dot) > 0.06:
            for marker in gate.definition.markers_for_side(visible_side):
                # Outer sticker quad includes quiet_zone_mm around the exact ArUco black square
                half_outer_s = 0.5 * (marker.sticker_outer_size_mm / 1000.0)
                cx_m, cy_m, cz_m = marker.center_3d_m
                dx = right_sign * half_outer_s
                quad_loc = np.array(
                    [
                        [cx_m - dx, cy_m + eps_y, cz_m + half_outer_s],  # TL
                        [cx_m + dx, cy_m + eps_y, cz_m + half_outer_s],  # TR
                        [cx_m + dx, cy_m + eps_y, cz_m - half_outer_s],  # BR
                        [cx_m - dx, cy_m + eps_y, cz_m - half_outer_s],  # BL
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
    ) -> None:
        """Render the standing smartphone traffic light beside Gate 1 with top ArUco #60."""
        hw = 0.5 * tl.body_width_m
        hd = 0.5 * tl.body_depth_m
        hh = tl.body_height_m

        # Back housing & side body
        c, s = math.cos(tl.heading), math.sin(tl.heading)
        front_n = np.array([-c, -s, 0.0], dtype=np.float64)
        to_cam = cam_pos - np.array([tl.x, tl.y, 0.5 * hh], dtype=np.float64)
        to_cam_u = to_cam / max(float(np.linalg.norm(to_cam)), 1e-6)
        front_dot = float(np.dot(front_n, to_cam_u))

        # Small angled rear stand foot
        stand = np.array(
            [
                [-hw * 0.7, hd, 0.0],
                [hw * 0.7, hd, 0.0],
                [hw * 0.5, hd + 0.045, 0.0],
                [-hw * 0.5, hd + 0.045, 0.0],
            ],
            dtype=np.float64,
        )
        self._draw_3d_polygon(canvas, tl.local_points_to_world(stand), (40, 44, 50), r_wc, cam_pos)

        # Back & side edges
        back_face = np.array([[-hw, hd, 0.0], [hw, hd, 0.0], [hw, hd, hh], [-hw, hd, hh]], dtype=np.float64)
        left_side = np.array([[-hw, -hd, 0.0], [-hw, hd, 0.0], [-hw, hd, hh], [-hw, -hd, hh]], dtype=np.float64)
        right_side = np.array([[hw, -hd, 0.0], [hw, hd, 0.0], [hw, hd, hh], [hw, -hd, hh]], dtype=np.float64)
        for quad, col in ((back_face, (34, 38, 44)), (left_side, (48, 52, 60)), (right_side, (48, 52, 60))):
            self._draw_3d_polygon(canvas, tl.local_points_to_world(quad), col, r_wc, cam_pos)

        # Front glowing phone screen + top ArUco #60 (strictly visible from front)
        if front_dot > 0.06:
            front_quad = np.array(
                [
                    [-hw, -hd - 0.0005, hh],   # TL
                    [+hw, -hd - 0.0005, hh],   # TR
                    [+hw, -hd - 0.0005, 0.0],  # BR
                    [-hw, -hd - 0.0005, 0.0],  # BL
                ],
                dtype=np.float64,
            )
            self._warp_3d_quad(
                canvas,
                self._traffic_light_textures[state],
                tl.local_points_to_world(front_quad),
                r_wc,
                cam_pos,
                shade=0.95,  # Backlit phone display stays bright
                glare_amount=float(self.realism.sticker_glare_strength) * 0.35,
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

    def _render_rival_car(
        self,
        canvas: np.ndarray,
        rival: RivalCarVisual,
        r_wc: np.ndarray,
        cam_pos: np.ndarray,
        dist_m: float,
    ) -> None:
        """Render a realistic 3D mini-SUV FPV RC car (matching real photos: SUV body + roof camera pod + lens + antenna)."""
        c, s = math.cos(rival.heading), math.sin(rival.heading)
        # Local frame: +x = car right, +y = car forward, +z = up
        rot = np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        origin = np.array([rival.x, rival.y, 0.0], dtype=np.float64)

        def _w(pts_loc: list[list[float]]) -> np.ndarray:
            return (np.asarray(pts_loc, dtype=np.float64) @ rot.T) + origin

        # 1. Soft floor shadow under car body
        if self.realism.cast_shadow_alpha > 0.01:
            sh = _w([[-0.018, -0.036, 0.0], [0.018, -0.036, 0.0], [0.018, 0.036, 0.0], [-0.018, 0.036, 0.0]])
            self._draw_3d_polygon(canvas, sh, (18, 20, 24), r_wc, cam_pos, alpha=self.realism.cast_shadow_alpha * 1.1)

        # 2. Four black tires with silver alloy hubs
        for wx_s in (-1.0, 1.0):
            for wy in (-0.020, 0.020):
                x_in = wx_s * 0.0130
                x_out = wx_s * 0.0165
                self._draw_local_box(
                    canvas, rot, origin,
                    (min(x_in, x_out), max(x_in, x_out)),
                    (wy - 0.0055, wy + 0.0055),
                    (0.0, 0.0110),
                    (32, 34, 38), r_wc, cam_pos, outline_scale=0.45,
                )

        # 3. Lower SUV body hull (3.0 cm wide x 6.5 cm long x 1.2 cm high)
        self._draw_local_box(
            canvas, rot, origin,
            (-0.0150, 0.0150), (-0.0325, 0.0325), (0.0030, 0.0140),
            rival.color_bgr, r_wc, cam_pos, outline_scale=0.58,
        )

        # 4. Upper SUV cabin greenhouse (tapered roof + dark tinted windows)
        self._draw_local_box(
            canvas, rot, origin,
            (-0.0130, 0.0130), (-0.0265, 0.0145), (0.0140, 0.0225),
            rival.color_bgr, r_wc, cam_pos, outline_scale=0.58,
        )

        # Tinted front windshield, rear hatchback window, side windows, headlights & taillights
        win_col = (30, 34, 40)
        # Windshield (front +y)
        if float(np.dot(rot @ np.array([0.0, 0.8, 0.6]), cam_pos - origin)) > 0.0:
            ws = _w([[-0.0115, 0.0195, 0.0142], [0.0115, 0.0195, 0.0142], [0.0110, 0.0135, 0.0218], [-0.0110, 0.0135, 0.0218]])
            self._draw_3d_polygon(canvas, ws, win_col, r_wc, cam_pos)
            # Front grille & headlights
            gr = _w([[-0.0085, 0.0328, 0.0045], [0.0085, 0.0328, 0.0045], [0.0085, 0.0328, 0.0095], [-0.0085, 0.0328, 0.0095]])
            self._draw_3d_polygon(canvas, gr, (30, 32, 36), r_wc, cam_pos)
            for hx in (-0.011, 0.011):
                hl = _w([[hx - 0.003, 0.0328, 0.009], [hx + 0.003, 0.0328, 0.009], [hx + 0.003, 0.0328, 0.0125], [hx - 0.003, 0.0328, 0.0125]])
                self._draw_3d_polygon(canvas, hl, (220, 232, 240), r_wc, cam_pos)
        # Rear window & dark red taillights (-y)
        if float(np.dot(rot @ np.array([0.0, -1.0, 0.0]), cam_pos - origin)) > 0.0:
            rw = _w([[-0.0105, -0.0270, 0.0145], [0.0105, -0.0270, 0.0145], [0.0100, -0.0245, 0.0215], [-0.0100, -0.0245, 0.0215]])
            self._draw_3d_polygon(canvas, rw, win_col, r_wc, cam_pos)
            for tx in (-0.0115, 0.0115):
                tl_q = _w([[tx - 0.003, -0.0328, 0.009], [tx + 0.003, -0.0328, 0.009], [tx + 0.003, -0.0328, 0.0125], [tx - 0.003, -0.0328, 0.0125]])
                self._draw_3d_polygon(canvas, tl_q, (35, 32, 138), r_wc, cam_pos)
        # Side dark windows
        for sx in (-1.0, 1.0):
            if float(np.dot(rot @ np.array([sx, 0.0, 0.0]), cam_pos - origin)) > 0.0:
                sw = _w([[sx * 0.0133, -0.022, 0.0148], [sx * 0.0133, 0.011, 0.0148], [sx * 0.0133, 0.009, 0.0212], [sx * 0.0133, -0.020, 0.0212]])
                self._draw_3d_polygon(canvas, sw, win_col, r_wc, cam_pos)

        # 5. Distinctive matte-black FPV roof camera pod (2.3 cm W x 3.4 cm L x 1.5 cm H)
        pod_col = (44, 46, 50)
        self._draw_local_box(
            canvas, rot, origin,
            (-0.0115, 0.0115), (-0.0200, 0.0140), (0.0225, 0.0375),
            pod_col, r_wc, cam_pos, outline_scale=0.50,
        )

        # 6. Protruding cylindrical front camera lens barrel (+y over windshield)
        self._draw_local_box(
            canvas, rot, origin,
            (-0.0062, 0.0062), (0.0140, 0.0225), (0.0245, 0.0360),
            (34, 36, 40), r_wc, cam_pos, outline_scale=0.45,
        )
        # Dark glass lens eye on front of barrel
        if float(np.dot(rot @ np.array([0.0, 1.0, 0.0]), cam_pos - origin)) > 0.0:
            lens_center = _w([[0.0, 0.0228, 0.0302]])
            uv_l, zc_l = self._project_points(lens_center, r_wc, cam_pos)
            if float(zc_l[0]) > 0.04:
                r_px = max(2, int(round(self.fx * 0.0042 / float(zc_l[0]))))
                lc = (int(round(uv_l[0, 0])), int(round(uv_l[0, 1])))
                cv2.circle(canvas, lc, r_px, (16, 18, 22), -1, cv2.LINE_AA)
                cv2.circle(canvas, lc, max(1, r_px // 2), (48, 56, 68), 1, cv2.LINE_AA)

        # 7. Curved black wire WiFi antenna rising from top of camera pod
        ant_pts = _w([[0.0, -0.003, 0.0375], [0.001, -0.001, 0.0465], [0.005, 0.006, 0.0535], [0.010, 0.012, 0.0565]])
        uv_a, zc_a = self._project_points(ant_pts, r_wc, cam_pos)
        if float(np.min(zc_a)) > 0.04:
            pts_i = np.round(uv_a).astype(np.int32)
            cv2.polylines(canvas, [pts_i], False, (26, 28, 32), 2, cv2.LINE_AA)

        # 8. Optional bonus ArUco #70/#71 sticker on rear/side of black camera pod
        if rival.show_marker:
            tex = self._marker_textures.get(rival.marker_id)
            if tex is not None:
                ms = 0.0145
                cz = 0.0300
                # Mount on rear (-y), left (-x), and right (+x) faces of camera pod with strict backface culling
                pod_tag_faces = (
                    (np.array([0.0, -1.0, 0.0]), [[-ms * 0.5, -0.0204, cz + ms * 0.5], [ms * 0.5, -0.0204, cz + ms * 0.5], [ms * 0.5, -0.0204, cz - ms * 0.5], [-ms * 0.5, -0.0204, cz - ms * 0.5]]),
                    (np.array([1.0, 0.0, 0.0]), [[0.0119, -ms * 0.5, cz + ms * 0.5], [0.0119, ms * 0.5, cz + ms * 0.5], [0.0119, ms * 0.5, cz - ms * 0.5], [0.0119, -ms * 0.5, cz - ms * 0.5]]),
                    (np.array([-1.0, 0.0, 0.0]), [[-0.0119, ms * 0.5, cz + ms * 0.5], [-0.0119, -ms * 0.5, cz + ms * 0.5], [-0.0119, -ms * 0.5, cz - ms * 0.5], [-0.0119, ms * 0.5, cz - ms * 0.5]]),
                )
                for n_loc, q_loc in pod_tag_faces:
                    n_w = rot @ n_loc
                    if float(np.dot(n_w, cam_pos - (origin + np.array([0.0, 0.0, cz])))) > 0.12:
                        self._warp_3d_quad(
                            canvas,
                            tex,
                            _w(q_loc),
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

        # 1. Floor + 4x4 m perimeter room walls + cast shadows
        self._render_floor_and_room_walls(canvas, r_wc, cam_pos, layout.room_half_size_m)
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
                self._render_prop(canvas, obj, r_wc, cam_pos)  # type: ignore[arg-type]
            elif kind == "gate":
                self._render_gate(canvas, obj, r_wc, cam_pos, dist_m)  # type: ignore[arg-type]
            elif kind == "traffic_light":
                self._render_traffic_light(canvas, obj, traffic_light_state, r_wc, cam_pos, dist_m)  # type: ignore[arg-type]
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

        # Subtle dashed 2x2 m gate-zone guide (visual helper only on minimap, NOT on FPV floor!)
        z_a = _w2px(-1.0, -1.0)
        z_b = _w2px(1.0, 1.0)
        zone_col = (110, 120, 132) if self.floor_theme != "dark_parquet" else (90, 108, 128)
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

        # Draw 4x4 m perimeter border
        cv2.rectangle(canvas, (1, 1), (size - 2, size - 2), (55, 62, 74), 3)

        # Draw rigid room props outside 2.5x2.5 m
        for prop in layout.props:
            c_px = _w2px(prop.x, prop.y)
            r_px = max(4, int(round(prop.collision_radius_m * ppm)))
            cv2.circle(canvas, c_px, r_px, prop.color_bgr, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, c_px, r_px, (35, 38, 44), thickness=1, lineType=cv2.LINE_AA)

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

        # Optional rival cars (M10)
        for rival in other_cars:
            rpx = _w2px(rival.x, rival.y)
            rtip = _w2px(rival.x + 0.09 * math.cos(rival.heading), rival.y + 0.09 * math.sin(rival.heading))
            cv2.circle(canvas, rpx, 5, rival.color_bgr, -1, cv2.LINE_AA)
            cv2.line(canvas, rpx, rtip, (255, 255, 255), 2, cv2.LINE_AA)

        # Ego car marker & heading nose
        nose_px = _w2px(car_x + 0.10 * math.cos(heading), car_y + 0.10 * math.sin(heading))
        cv2.circle(canvas, car_px, 6, (255, 110, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, car_px, 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, car_px, nose_px, (255, 255, 255), 2, cv2.LINE_AA)

        return canvas
