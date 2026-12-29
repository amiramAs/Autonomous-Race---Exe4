"""Track geometry, Ground Truth projection, and 3-theme race-mat texture generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

from src.simulator.decorations import (
    draw_gp_background_decorations,
    draw_gp_road_markings,
    draw_gp_roadside_props,
)

TrackTheme = Literal["dark_mat", "pink_board", "white_board"]
SUPPORTED_THEMES: tuple[TrackTheme, ...] = ("dark_mat", "pink_board", "white_board")
_CAR_SPRITE_PATH = Path(__file__).resolve().parent / "assets" / "rc_car_top.png"
_CAR_SPRITE_BGRA: np.ndarray | None = None
_CAR_SPRITE_LOADED: bool = False
_CAR_SPRITE_TINT_CACHE: dict[tuple[int, int, int] | None, np.ndarray | None] = {}
_CAR_SPRITE_RESIZED_GLOBAL_CACHE: dict[tuple[tuple[int, int, int] | None, int, int], np.ndarray] = {}


def _get_car_top_sprite() -> np.ndarray | None:
    """Lazily load and cache the transparent top-down RC car BGRA sprite (Unicode-path safe)."""
    global _CAR_SPRITE_BGRA, _CAR_SPRITE_LOADED
    if not _CAR_SPRITE_LOADED:
        _CAR_SPRITE_LOADED = True
        if _CAR_SPRITE_PATH.exists():
            raw = np.frombuffer(_CAR_SPRITE_PATH.read_bytes(), dtype=np.uint8)
            loaded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if loaded is not None and loaded.ndim == 3 and loaded.shape[2] == 4:
                _CAR_SPRITE_BGRA = loaded
    return _CAR_SPRITE_BGRA


def get_tinted_car_top_sprite(tint_bgr: tuple[int, int, int] | None = None) -> np.ndarray | None:
    """Return the photographic top-down RC car BGRA sprite, optionally repainted to `tint_bgr`."""
    if tint_bgr in _CAR_SPRITE_TINT_CACHE:
        return _CAR_SPRITE_TINT_CACHE[tint_bgr]

    base = _get_car_top_sprite()
    if base is None:
        return None
    if tint_bgr is None:
        _CAR_SPRITE_TINT_CACHE[None] = base
        return base

    tgt_bgr = np.array([[[int(tint_bgr[0]), int(tint_bgr[1]), int(tint_bgr[2])]]], dtype=np.uint8)
    tgt_hsv = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2HSV)[0, 0]
    tgt_h, tgt_s, tgt_v = int(tgt_hsv[0]), int(tgt_hsv[1]), int(tgt_hsv[2])

    # Keep the native photographic yellow paint untouched for yellow car configs (e.g. Car 1)
    if 15 <= tgt_h <= 36 and tgt_s >= 90:
        _CAR_SPRITE_TINT_CACHE[tint_bgr] = base
        return base

    hsv = cv2.cvtColor(base[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
    alpha = base[:, :, 3]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Select only the painted yellow body shell (leaves windshield, windows, headlights, roof rail intact)
    paint_mask = (alpha > 20) & (h_ch >= 8.0) & (h_ch <= 44.0) & (s_ch >= 38.0) & (v_ch >= 48.0)
    # Softly attenuate recolor on specular glare highlights so metallic reflections stay bright
    paint_w = np.clip((s_ch - 32.0) / 55.0, 0.0, 1.0) * paint_mask.astype(np.float32)

    out_hsv = hsv.copy()
    out_hsv[:, :, 0] = np.where(paint_mask, float(tgt_h), h_ch)
    s_target = np.clip(s_ch * 0.55 + float(tgt_s) * 0.58, 0.0, 255.0)
    out_hsv[:, :, 1] = s_ch * (1.0 - paint_w) + s_target * paint_w
    v_scale = max(0.62, min(1.08, (float(tgt_v) / 235.0) * 0.92 + 0.14))
    v_target = np.clip(v_ch * v_scale, 0.0, 255.0)
    out_hsv[:, :, 2] = v_ch * (1.0 - paint_w * 0.72) + v_target * (paint_w * 0.72)

    recolored_bgr = cv2.cvtColor(np.clip(out_hsv, 0.0, 255.0).astype(np.uint8), cv2.COLOR_HSV2BGR)
    out = np.dstack([recolored_bgr, alpha])
    _CAR_SPRITE_TINT_CACHE[tint_bgr] = out
    return out


def draw_car_top_sprite(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    heading_rad: float,
    length_px: float,
    width_px: float,
    *,
    tint_bgr: tuple[int, int, int] | None = None,
    shadow_alpha: float = 0.45,
) -> bool:
    """Composite the rotated top-down RC car photo onto `canvas` at (cx, cy). Returns True if sprite drew."""
    sprite = get_tinted_car_top_sprite(tint_bgr)
    if sprite is None:
        return False

    h_img, w_img = canvas.shape[:2]
    w_s = max(4, int(round(length_px)))
    h_s = max(3, int(round(width_px)))
    cache_key = (tint_bgr, w_s, h_s)
    resized_car = _CAR_SPRITE_RESIZED_GLOBAL_CACHE.get(cache_key)
    if resized_car is None:
        resized_car = cv2.resize(sprite, (w_s, h_s), interpolation=cv2.INTER_AREA)
        _CAR_SPRITE_RESIZED_GLOBAL_CACHE[cache_key] = resized_car

    # Rotate sprite (+X nose) to match heading_rad (positive = clockwise in screen coords)
    diag = int(math.ceil(math.hypot(w_s, h_s))) + 4
    pad_box = np.zeros((diag, diag, 4), dtype=np.uint8)
    px0 = (diag - w_s) // 2
    py0 = (diag - h_s) // 2
    pad_box[py0 : py0 + h_s, px0 : px0 + w_s] = resized_car

    rot_mat = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), -math.degrees(heading_rad), 1.0)
    rotated = cv2.warpAffine(
        pad_box,
        rot_mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    dst_x1 = int(round(cx - diag * 0.5))
    dst_y1 = int(round(cy - diag * 0.5))
    passes = ((2, 2, True), (0, 0, False)) if shadow_alpha > 0.01 else ((0, 0, False),)
    for off_x, off_y, is_shadow in passes:
        x1 = dst_x1 + off_x
        y1 = dst_y1 + off_y
        x2 = x1 + diag
        y2 = y1 + diag
        sx1 = max(0, -x1)
        sy1 = max(0, -y1)
        cx1 = max(0, x1)
        cy1 = max(0, y1)
        cx2 = min(w_img, x2)
        cy2 = min(h_img, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        sh_h = cy2 - cy1
        sh_w = cx2 - cx1
        patch = rotated[sy1 : sy1 + sh_h, sx1 : sx1 + sh_w]
        a = (patch[:, :, 3:4].astype(np.float32) / 255.0) * (shadow_alpha if is_shadow else 1.0)
        roi = canvas[cy1:cy2, cx1:cx2]
        fg = np.zeros_like(patch[:, :, :3], dtype=np.float32) if is_shadow else patch[:, :, :3].astype(np.float32)
        roi[:] = np.clip(fg * a + roi.astype(np.float32) * (1.0 - a), 0.0, 255.0).astype(np.uint8)
    return True
MatStyle = Literal["classic", "gp_mat"]


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _catmull_rom_closed(control_points: np.ndarray, points_per_seg: int = 40) -> np.ndarray:
    """Evaluate a smooth closed centripetal/uniform Catmull-Rom spline."""
    n = len(control_points)
    if n < 3:
        raise ValueError("Track requires at least 3 waypoints.")
    t = np.linspace(0.0, 1.0, points_per_seg, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    segments = []
    for i in range(n):
        p0 = control_points[(i - 1) % n]
        p1 = control_points[i]
        p2 = control_points[(i + 1) % n]
        p3 = control_points[(i + 2) % n]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        segments.append(seg)
    return np.vstack(segments)


def _smooth_closed_polyline(points: np.ndarray, sigma_samples: float = 18.0) -> np.ndarray:
    """Apply periodic Gaussian smoothing for C-infinity curvature without Catmull-Rom corner pinches."""
    radius = int(math.ceil(3.0 * sigma_samples))
    if radius < 1 or len(points) < 2 * radius + 1:
        return points
    kx = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kx / sigma_samples) ** 2)
    kernel /= kernel.sum()
    padded = np.vstack([points[-radius:], points, points[:radius]])
    xs = np.convolve(padded[:, 0], kernel, mode="valid")
    ys = np.convolve(padded[:, 1], kernel, mode="valid")
    return np.column_stack([xs, ys])


def _resample_closed_polyline(points: np.ndarray, num_samples: int = 1200) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample a closed 2D polyline at uniform arc-length intervals."""
    closed = np.vstack([points, points[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len <= 1e-6:
        raise ValueError("Track spline has zero length.")
    target_s = np.linspace(0.0, total_len, num_samples, endpoint=False)
    xs = np.interp(target_s, cum, closed[:, 0])
    ys = np.interp(target_s, cum, closed[:, 1])
    return np.column_stack([xs, ys]), target_s, total_len


@dataclass(frozen=True)
class TrackProjection:
    """Exact projection of a world pose onto the track centerline."""

    nearest_idx: int
    s_m: float
    s_norm: float
    lateral_offset_m: float
    lateral_offset: float  # Normalized by half road width (|value| > 1.0 => off track)
    heading_error: float  # Radians: positive = pointing right of track tangent
    is_off_track: bool


class Track:
    """Closed-loop race track supporting Ground Truth queries and multi-theme mat rendering."""

    def __init__(
        self,
        name: str,
        waypoints: np.ndarray,
        road_width_m: float = 0.42,
        mat_margin_m: float = 0.55,
        pixels_per_meter: int = 450,
        dash_length_m: float = 0.08,
        dash_gap_m: float = 0.07,
        theme: TrackTheme = "dark_mat",
        smooth_sigma: float = 14.0,
        mat_style: MatStyle = "classic",
        decorations: dict[str, Any] | None = None,
    ) -> None:
        if theme not in SUPPORTED_THEMES:
            raise ValueError(f"Unsupported theme {theme!r}. Choose from {SUPPORTED_THEMES}.")
        self.name = name
        self.road_width_m = float(road_width_m)
        self.half_road_width_m = self.road_width_m * 0.5
        self.mat_margin_m = float(mat_margin_m)
        self.ppm = int(pixels_per_meter)
        self.dash_length_m = float(dash_length_m)
        self.dash_gap_m = float(dash_gap_m)
        self.theme: TrackTheme = theme
        self.mat_style: MatStyle = mat_style
        self.decorations: dict[str, Any] = dict(decorations) if decorations else {}

        dense = _catmull_rom_closed(np.asarray(waypoints, dtype=np.float64), points_per_seg=50)
        rough, _, _ = _resample_closed_polyline(dense, num_samples=1200)
        smoothed = _smooth_closed_polyline(rough, sigma_samples=float(smooth_sigma))
        self.points, self.arc_lengths, self.total_length_m = _resample_closed_polyline(smoothed, num_samples=1200)

        # Compute smooth unit tangents, right normals, and curvature at each sample
        nxt = np.roll(self.points, -1, axis=0)
        prv = np.roll(self.points, 1, axis=0)
        tangents = nxt - prv
        norms = np.hypot(tangents[:, 0], tangents[:, 1])[:, None]
        self.tangents = tangents / np.maximum(norms, 1e-9)
        self.tangent_angles = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        # Right normal in screen coordinates (X right, Y down): (-ty, tx)
        self.right_normals = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])

        dtheta = np.array([wrap_angle(float(self.tangent_angles[(i + 1) % len(self.points)] - self.tangent_angles[i]))
                           for i in range(len(self.points))])
        ds = self.total_length_m / len(self.points)
        self.curvatures = np.abs(dtheta / max(ds, 1e-6))

        # World bounds for the top-down mat texture
        pad = self.half_road_width_m + self.mat_margin_m
        self.x_min = float(self.points[:, 0].min() - pad)
        self.x_max = float(self.points[:, 0].max() + pad)
        self.y_min = float(self.points[:, 1].min() - pad)
        self.y_max = float(self.points[:, 1].max() + pad)
        self.mat_width_px = int(math.ceil((self.x_max - self.x_min) * self.ppm))
        self.mat_height_px = int(math.ceil((self.y_max - self.y_min) * self.ppm))

        self._mat_cache: dict[TrackTheme, np.ndarray] = {}
        self._minimap_cache: dict[tuple[TrackTheme, int], tuple[np.ndarray, float, int, int]] = {}
        self._car_sprite_resized_cache: dict[tuple[int, int], np.ndarray] = {}
        self._world_scale: float = 1.0

    def apply_world_scale(self, scale: float) -> None:
        """Uniformly scale track geometry into true 1:1 physical meters while keeping mat textures proportional."""
        s = float(scale)
        if s <= 0.0 or abs(s - 1.0) < 1e-6:
            return
        # Pre-cache or lazily render using inverse scale inside get_mat_image(); simplest is to scale metrics
        # and adjust ppm inversely so (x - x_min) * ppm maps identically to mat pixel coordinates.
        self._render_ppm = getattr(self, "_render_ppm", self.ppm)
        self._world_scale *= s
        self.road_width_m *= s
        self.half_road_width_m *= s
        self.mat_margin_m *= s
        self.dash_length_m *= s
        self.dash_gap_m *= s
        self.points = self.points * s
        self.arc_lengths = self.arc_lengths * s
        self.total_length_m *= s
        self.curvatures = self.curvatures / s
        self.x_min *= s
        self.x_max *= s
        self.y_min *= s
        self.y_max *= s
        self.ppm = self.ppm / s
        self._minimap_cache.clear()
        self._car_sprite_resized_cache.clear()

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        theme: TrackTheme = "dark_mat",
        target_road_width_m: float | None = 0.13,
    ) -> Track:
        """Load a Track definition from a YAML config file, scaled to true 1:1 physical road width (default 13 cm)."""
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        raw_road_w = float(data.get("road_width_m", 0.42))
        track = cls(
            name=str(data.get("name", cfg_path.stem)),
            waypoints=np.asarray(data["waypoints"], dtype=np.float64),
            road_width_m=raw_road_w,
            mat_margin_m=float(data.get("mat_margin_m", 0.55)),
            pixels_per_meter=int(data.get("pixels_per_meter", 450)),
            dash_length_m=float(data.get("dash_length_m", 0.08)),
            dash_gap_m=float(data.get("dash_gap_m", 0.07)),
            theme=theme,
            smooth_sigma=float(data.get("smooth_sigma", 14.0)),
            mat_style=str(data.get("mat_style", "classic")),  # type: ignore[arg-type]
            decorations=data.get("decorations") or {},
        )
        if target_road_width_m is not None and raw_road_w > 1e-6 and abs(raw_road_w - target_road_width_m) > 1e-4:
            # Render the initial mat texture at author coordinates first so all artwork/curbs/lines
            # stay proportional, then apply uniform metric scaling via `world_scale`.
            track.apply_world_scale(float(target_road_width_m) / raw_road_w)
        return track

    def start_pose(self) -> tuple[float, float, float]:
        """Return (x, y, heading_rad) at the start line (s = 0)."""
        return float(self.points[0, 0]), float(self.points[0, 1]), float(self.tangent_angles[0])

    def world_to_mat_px(self, x: float, y: float) -> tuple[float, float]:
        """Convert world meters (x, y) to top-down mat pixel coordinates (u, v)."""
        return (x - self.x_min) * self.ppm, (y - self.y_min) * self.ppm

    def _points_to_px_int(self, pts_m: np.ndarray) -> np.ndarray:
        u = np.round((pts_m[:, 0] - self.x_min) * self.ppm).astype(np.int32)
        v = np.round((pts_m[:, 1] - self.y_min) * self.ppm).astype(np.int32)
        return np.column_stack([u, v])

    def project(self, x: float, y: float, heading: float) -> TrackProjection:
        """Project car pose (x, y, heading) onto the closest centerline point."""
        dx = self.points[:, 0] - x
        dy = self.points[:, 1] - y
        idx = int(np.argmin(dx * dx + dy * dy))
        px, py = float(self.points[idx, 0]), float(self.points[idx, 1])
        nx, ny = float(self.right_normals[idx, 0]), float(self.right_normals[idx, 1])
        lat_m = (x - px) * nx + (y - py) * ny
        lat_norm = lat_m / self.half_road_width_m
        heading_err = wrap_angle(heading - float(self.tangent_angles[idx]))
        s_m = float(self.arc_lengths[idx])
        return TrackProjection(
            nearest_idx=idx,
            s_m=s_m,
            s_norm=s_m / self.total_length_m,
            lateral_offset_m=float(lat_m),
            lateral_offset=float(lat_norm),
            heading_error=float(heading_err),
            is_off_track=abs(lat_norm) > 1.0,
        )

    def count_wheels_outside(
        self,
        x: float,
        y: float,
        heading: float,
        car_length_m: float = 0.065,
        car_width_m: float = 0.03,
    ) -> int:
        """Return how many of the 4 wheel corners lie outside the road borders (0..4)."""
        ch = math.cos(heading)
        sh = math.sin(heading)
        half_wb = 0.32 * float(car_length_m)   # ~2.08 cm (~wheelbase/2)
        half_tr = 0.48 * float(car_width_m)    # ~1.44 cm (outer edge of tire)
        outside = 0
        for lx in (-half_wb, half_wb):
            for ly in (-half_tr, half_tr):
                wx = x + lx * ch - ly * sh
                wy = y + lx * sh + ly * ch
                dx = self.points[:, 0] - wx
                dy = self.points[:, 1] - wy
                idx = int(np.argmin(dx * dx + dy * dy))
                px, py = float(self.points[idx, 0]), float(self.points[idx, 1])
                nx, ny = float(self.right_normals[idx, 0]), float(self.right_normals[idx, 1])
                if abs((wx - px) * nx + (wy - py) * ny) > self.half_road_width_m:
                    outside += 1
        return outside

    def set_theme(self, theme: TrackTheme) -> None:
        """Switch visual surface theme (cached for fast live toggling)."""
        if theme not in SUPPORTED_THEMES:
            raise ValueError(f"Unsupported theme {theme!r}. Choose from {SUPPORTED_THEMES}.")
        self.theme = theme

    def get_mat_image(self, theme: TrackTheme | None = None) -> np.ndarray:
        """Return (and cache) the high-resolution top-down BGR mat texture for the given theme."""
        selected = theme or self.theme
        if selected not in self._mat_cache:
            # Render in unscaled author coordinates so artwork/decorations/curbs stay strictly proportional
            saved_scale = self._world_scale
            if abs(saved_scale - 1.0) > 1e-6:
                self.apply_world_scale(1.0 / saved_scale)
            try:
                if selected == "dark_mat":
                    self._mat_cache[selected] = self._render_dark_mat()
                elif selected == "pink_board":
                    self._mat_cache[selected] = self._render_drawn_board(
                        board_bgr=(123, 76, 145), line_bgr=(30, 10, 32)
                    )
                elif selected == "white_board":
                    self._mat_cache[selected] = self._render_drawn_board(
                        board_bgr=(232, 232, 232), line_bgr=(28, 28, 28)
                    )
                else:
                    raise ValueError(f"Unsupported theme {selected!r}")
            finally:
                if abs(saved_scale - 1.0) > 1e-6:
                    self.apply_world_scale(saved_scale)
        return self._mat_cache[selected]

    def floor_border_bgr(self, theme: TrackTheme | None = None) -> tuple[int, int, int]:
        """Background classroom floor color shown outside the mat boundary."""
        selected = theme or self.theme
        if selected == "dark_mat":
            return (78, 102, 126)  # Warm indoor wood/linoleum classroom floor
        return (84, 110, 134)

    def _draw_dashed_centerline(
        self,
        canvas: np.ndarray,
        color_bgr: tuple[int, int, int],
        thickness_px: int,
    ) -> None:
        period = self.dash_length_m + self.dash_gap_m
        in_dash = (self.arc_lengths % period) < self.dash_length_m
        pts_px = self._points_to_px_int(self.points)
        n = len(pts_px)
        i = 0
        while i < n:
            if not in_dash[i]:
                i += 1
                continue
            start = i
            while i < n and in_dash[i]:
                i += 1
            seg = pts_px[start:i]
            if len(seg) >= 2:
                cv2.polylines(canvas, [seg], isClosed=False, color=color_bgr, thickness=thickness_px, lineType=cv2.LINE_AA)

    def _render_dark_mat(self) -> np.ndarray:
        """Render printed indoor dark race mat (classic style or detailed gp_mat style)."""
        if self.mat_style == "gp_mat":
            return self._render_gp_mat()
        return self._render_classic_dark_mat()

    def _render_gp_mat(self) -> np.ndarray:
        """Render detailed GP playmat with floor artwork (sand, grass, pond, parking, tires, trees, barriers, chevrons)."""
        h, w = self.mat_height_px, self.mat_width_px
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Background floor artwork (slate mat, sand/grass islands, pond, pit/parking bay)
        draw_gp_background_decorations(canvas, self, self.decorations)

        road_w_px = max(10, int(round(self.road_width_m * self.ppm)))
        edge_w_px = max(3, int(round(0.016 * self.ppm)))
        center_px = self._points_to_px_int(self.points)

        # 2. Red-and-white racing curbs hugging corners (drawn outside the crisp white border)
        curb_thresh = float(self.decorations.get("curb_curvature_threshold", 0.72))
        curb_offset_m = self.half_road_width_m + 0.024
        curb_thick = max(4, int(round(0.026 * self.ppm)))
        curb_period = 0.11
        for side in (-1.0, 1.0):
            edge_pts = self.points + side * curb_offset_m * self.right_normals
            edge_px = self._points_to_px_int(edge_pts)
            high_curve = self.curvatures > curb_thresh
            i = 0
            n = len(edge_px)
            while i < n:
                if not high_curve[i]:
                    i += 1
                    continue
                j = i
                is_red = (self.arc_lengths[i] % curb_period) < curb_period * 0.5
                while j < n and high_curve[j] and (((self.arc_lengths[j] % curb_period) < curb_period * 0.5) == is_red):
                    j += 1
                if j - i >= 2:
                    col = (38, 42, 206) if is_red else (220, 220, 218)
                    cv2.polylines(canvas, [edge_px[i:j]], isClosed=False, color=col, thickness=curb_thick, lineType=cv2.LINE_AA)
                i = j

        # 3. Solid crisp off-white road borders
        cv2.polylines(
            canvas,
            [center_px],
            isClosed=True,
            color=(212, 212, 210),
            thickness=road_w_px + 2 * edge_w_px,
            lineType=cv2.LINE_AA,
        )

        # 4. Dark slate-charcoal asphalt road
        cv2.polylines(
            canvas,
            [center_px],
            isClosed=True,
            color=(54, 45, 40),
            thickness=road_w_px,
            lineType=cv2.LINE_AA,
        )

        # 5. On-road markings: directional chevrons and checkered start/finish line
        draw_gp_road_markings(canvas, self, self.decorations)

        # 6. Crisp dashed white centerline
        dash_w_px = max(4, int(round(0.018 * self.ppm)))
        self._draw_dashed_centerline(canvas, color_bgr=(192, 192, 188), thickness_px=dash_w_px)

        # 7. Roadside props (tires, trees, rocks, yellow-black barriers) clipped cleanly outside road borders
        road_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(
            road_mask,
            [center_px],
            isClosed=True,
            color=255,
            thickness=road_w_px + 2 * edge_w_px + max(2, int(round(0.008 * self.ppm))),
            lineType=cv2.LINE_AA,
        )
        props_layer = canvas.copy()
        draw_gp_roadside_props(props_layer, self, self.decorations)
        off_road = road_mask == 0
        canvas[off_road] = props_layer[off_road]

        return canvas

    def _render_classic_dark_mat(self) -> np.ndarray:
        """Render printed indoor dark race mat matching sample videos (20261108*.mp4)."""
        h, w = self.mat_height_px, self.mat_width_px
        # Green grass mat base with subtle tan/sand corner patches
        canvas = np.full((h, w, 3), (52, 122, 56), dtype=np.uint8)

        # Subtle outer mat border strip (blue/tan runoff aesthetic seen on real mat)
        border_pad = max(12, int(0.05 * self.ppm))
        cv2.rectangle(canvas, (border_pad, border_pad), (w - border_pad, h - border_pad), (142, 110, 62), thickness=border_pad)

        road_w_px = max(10, int(round(self.road_width_m * self.ppm)))
        edge_w_px = max(3, int(round(0.014 * self.ppm)))
        center_px = self._points_to_px_int(self.points)

        # Tan runoff apron outside curves
        apron_w = road_w_px + int(round(0.14 * self.ppm))
        cv2.polylines(canvas, [center_px], isClosed=True, color=(82, 148, 178), thickness=apron_w, lineType=cv2.LINE_AA)

        # Solid off-white outer border band
        cv2.polylines(
            canvas,
            [center_px],
            isClosed=True,
            color=(192, 192, 190),
            thickness=road_w_px + 2 * edge_w_px,
            lineType=cv2.LINE_AA,
        )

        # Red-and-white racing curbs on higher-curvature corners
        curb_offset_m = self.half_road_width_m + 0.018
        curb_thick = max(4, int(round(0.022 * self.ppm)))
        curb_period = 0.09
        for side in (-1.0, 1.0):
            edge_pts = self.points + side * curb_offset_m * self.right_normals
            edge_px = self._points_to_px_int(edge_pts)
            high_curve = self.curvatures > 1.35
            i = 0
            n = len(edge_px)
            while i < n:
                if not high_curve[i]:
                    i += 1
                    continue
                j = i
                is_red = ((self.arc_lengths[i] % curb_period) < curb_period * 0.5)
                while j < n and high_curve[j] and (((self.arc_lengths[j] % curb_period) < curb_period * 0.5) == is_red):
                    j += 1
                if j - i >= 2:
                    col = (42, 42, 188) if is_red else (208, 208, 206)
                    cv2.polylines(canvas, [edge_px[i:j]], isClosed=False, color=col, thickness=curb_thick, lineType=cv2.LINE_AA)
                i = j

        # Dark charcoal asphalt road (measured BGR ~(46, 37, 33))
        cv2.polylines(
            canvas,
            [center_px],
            isClosed=True,
            color=(46, 37, 33),
            thickness=road_w_px,
            lineType=cv2.LINE_AA,
        )

        # Subtle yellow rumble/crosswalk strips on a short segment (~18% along track) like real mat
        rumble_idx = int(0.18 * len(self.points))
        for k in range(-2, 3):
            idx = (rumble_idx + k * 7) % len(self.points)
            p = self.points[idx]
            n_vec = self.right_normals[idx]
            p_a = self.world_to_mat_px(*(p + 0.05 * self.half_road_width_m * n_vec))
            p_b = self.world_to_mat_px(*(p + 0.85 * self.half_road_width_m * n_vec))
            cv2.line(
                canvas,
                (int(round(p_a[0])), int(round(p_a[1]))),
                (int(round(p_b[0])), int(round(p_b[1]))),
                (38, 196, 212),
                thickness=max(4, int(round(0.016 * self.ppm))),
                lineType=cv2.LINE_AA,
            )

        # Subtle start/finish line marker at s = 0
        p0 = self.points[0]
        n0 = self.right_normals[0]
        sl_a = self.world_to_mat_px(*(p0 - 0.92 * self.half_road_width_m * n0))
        sl_b = self.world_to_mat_px(*(p0 + 0.92 * self.half_road_width_m * n0))
        cv2.line(
            canvas,
            (int(round(sl_a[0])), int(round(sl_a[1]))),
            (int(round(sl_b[0])), int(round(sl_b[1]))),
            (95, 95, 95),
            thickness=max(2, int(round(0.008 * self.ppm))),
            lineType=cv2.LINE_AA,
        )

        # Dashed off-white centerline (measured BGR ~(161, 160, 156))
        dash_w_px = max(4, int(round(0.018 * self.ppm)))
        self._draw_dashed_centerline(canvas, color_bgr=(161, 160, 156), thickness_px=dash_w_px)

        return canvas

    def _render_drawn_board(
        self,
        board_bgr: tuple[int, int, int],
        line_bgr: tuple[int, int, int],
    ) -> np.ndarray:
        """Render flat pink or white board with thin black solid borders and dashed centerline (matching raw.mp4)."""
        h, w = self.mat_height_px, self.mat_width_px
        canvas = np.full((h, w, 3), board_bgr, dtype=np.uint8)

        # Subtle smooth indoor lighting sheen across the board
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        sheen = 1.0 + 0.06 * np.exp(-1.5 * (xx * xx + yy * yy)) - 0.04 * yy
        canvas = np.clip(canvas.astype(np.float32) * sheen[:, :, None], 0, 255).astype(np.uint8)

        # Thin solid black outer borders via cusp-free road-mask outline
        road_w_px = max(10, int(round(self.road_width_m * self.ppm)))
        border_thick = max(2, int(round(0.008 * self.ppm)))
        center_px = self._points_to_px_int(self.points)
        outer_mask = np.zeros((h, w), dtype=np.uint8)
        inner_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.polylines(outer_mask, [center_px], isClosed=True, color=255, thickness=road_w_px + 2 * border_thick, lineType=cv2.LINE_AA)
        cv2.polylines(inner_mask, [center_px], isClosed=True, color=255, thickness=road_w_px, lineType=cv2.LINE_AA)
        border_alpha = np.clip((outer_mask.astype(np.float32) - inner_mask.astype(np.float32)) / 255.0, 0.0, 1.0)
        line_arr = np.array(line_bgr, dtype=np.float32)[None, None, :]
        canvas = np.clip(
            canvas.astype(np.float32) * (1.0 - border_alpha[:, :, None]) + line_arr * border_alpha[:, :, None],
            0,
            255,
        ).astype(np.uint8)

        # Thin dashed black centerline
        dash_thick = max(3, int(round(0.011 * self.ppm)))
        self._draw_dashed_centerline(canvas, color_bgr=line_bgr, thickness_px=dash_thick)

        return canvas

    def render_top_down(
        self,
        car_x: float,
        car_y: float,
        car_heading: float,
        size: int = 360,
        car_length_m: float = 0.065,
        car_width_m: float = 0.03,
    ) -> np.ndarray:
        """Render a compact top-down debug/minimap view with car pose indicator."""
        # Reuse cached resized minimap base (avoids resizing 2400x1800 mat every single frame!)
        cache_key = (self.theme, size)
        cached_mini = self._minimap_cache.get(cache_key)
        if cached_mini is None:
            mat = self.get_mat_image()
            mh, mw = mat.shape[:2]
            scale = min(size / mw, size / mh)
            new_w, new_h = max(1, int(round(mw * scale))), max(1, int(round(mh * scale)))
            resized = cv2.resize(mat, (new_w, new_h), interpolation=cv2.INTER_AREA)
            base_canvas = np.full((size, size, 3), (30, 30, 34), dtype=np.uint8)
            ox = (size - new_w) // 2
            oy = (size - new_h) // 2
            base_canvas[oy : oy + new_h, ox : ox + new_w] = resized
            cached_mini = (base_canvas, scale, ox, oy)
            self._minimap_cache[cache_key] = cached_mini
        base_canvas, scale, ox, oy = cached_mini
        canvas = base_canvas.copy()

        # Draw top-down real RC car sprite scaled to exact physical car dimensions (car_length_m x car_width_m)
        u_m, v_m = self.world_to_mat_px(car_x, car_y)
        cx = ox + u_m * scale
        cy = oy + v_m * scale
        px_per_m = self.ppm * scale

        car_len_px = max(4.0, car_length_m * px_per_m)
        car_wid_px = max(3.0, car_width_m * px_per_m)
        drew_sprite = draw_car_top_sprite(
            canvas,
            cx,
            cy,
            car_heading,
            car_len_px,
            car_wid_px,
            tint_bgr=None,
            shadow_alpha=0.45,
        )
        if not drew_sprite:
            fwd = np.array([math.cos(car_heading), math.sin(car_heading)])
            right = np.array([-math.sin(car_heading), math.cos(car_heading)])
            half_l = max(3.0, 0.5 * car_length_m * px_per_m)
            half_w = max(2.0, 0.5 * car_width_m * px_per_m)
            nose = np.array([cx, cy]) + fwd * half_l
            rear_l = np.array([cx, cy]) - fwd * (half_l * 0.85) - right * half_w
            rear_r = np.array([cx, cy]) - fwd * (half_l * 0.85) + right * half_w
            tri = np.round(np.vstack([nose, rear_l, rear_r])).astype(np.int32)
            cv2.fillConvexPoly(canvas, tri, (0, 220, 255), lineType=cv2.LINE_AA)
            cv2.polylines(canvas, [tri], isClosed=True, color=(20, 20, 20), thickness=1, lineType=cv2.LINE_AA)
        return canvas
