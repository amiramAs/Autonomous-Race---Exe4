"""Procedural 3D roadside scenery props (people, close legs, tables, office chairs, trees, clutter).

Generates randomized world-space props around any Track (strictly outside the drivable road,
accounting for each prop's full physical width) and projects them into the 3 cm-high FPV camera
view with true 3D perspective, soft contact shadows, and smooth Gaussian floor glare & room shadows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from src.simulator.track import Track

PropKind = Literal["close_legs", "person_far", "office_chair", "table", "tree", "backpack"]


@dataclass(frozen=True)
class WorldProp:
    """Single 3D prop anchored on the floor (z=0) at world coordinates (x, y)."""

    kind: PropKind
    x: float
    y: float
    width_m: float
    height_m: float
    primary_bgr: tuple[int, int, int]
    secondary_bgr: tuple[int, int, int]
    accent_bgr: tuple[int, int, int]
    variant: int = 0


@dataclass(frozen=True)
class FloorLightSource:
    """Overhead ceiling light casting smooth specular floor sheen and upper-frame bloom."""

    x: float
    y: float
    z: float
    radius_m: float
    intensity: float
    tint_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class FloorShadowPatch:
    """Soft indoor floor shadow patch cast by surrounding furniture or people."""

    x: float
    y: float
    radius_x_m: float
    radius_y_m: float
    strength: float


@dataclass(frozen=True)
class WorldScenery:
    """Complete randomized 3D scenery layout bound to a Track instance."""

    props: tuple[WorldProp, ...]
    lights: tuple[FloorLightSource, ...]
    shadows: tuple[FloorShadowPatch, ...]


_SHIRT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (68, 56, 44),    # Charcoal hoodie
    (118, 82, 54),   # Navy jacket
    (66, 86, 62),    # Olive sweater
    (74, 62, 118),   # Burgundy shirt
    (142, 152, 162), # Beige pullover
    (112, 102, 74),  # Slate teal
    (48, 48, 52),    # Black tee
)

_PANTS_PALETTE: tuple[tuple[int, int, int], ...] = (
    (76, 56, 42),    # Dark denim blue
    (42, 42, 46),    # Black jeans
    (96, 84, 72),    # Gray slacks
    (82, 98, 118),   # Khaki chinos
    (62, 48, 38),    # Indigo denim
)

_SHOE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (36, 36, 40),    # Black sneakers
    (176, 178, 182), # Light gray sneakers
    (52, 66, 98),    # Brown boots
    (48, 52, 128),   # Dark red trainers
    (95, 72, 52),    # Navy runners
)

_SKIN_PALETTE: tuple[tuple[int, int, int], ...] = (
    (150, 178, 214),
    (128, 158, 198),
    (106, 136, 176),
    (165, 190, 222),
)

_TABLE_WOOD_PALETTE: tuple[tuple[int, int, int], ...] = (
    (74, 104, 142),
    (92, 124, 158),
    (64, 78, 96),
    (138, 148, 158),
)


def _min_dist_to_track(track: Track, x: float, y: float) -> float:
    dx = track.points[:, 0] - x
    dy = track.points[:, 1] - y
    return float(np.sqrt(np.min(dx * dx + dy * dy)))


def _pick_color(rng: np.random.Generator, palette: tuple[tuple[int, int, int], ...]) -> tuple[int, int, int]:
    return palette[int(rng.integers(0, len(palette)))]


def generate_world_scenery(
    track: Track,
    rng: np.random.Generator,
    *,
    num_props: int = 16,
) -> WorldScenery:
    """Randomly scatter realistic, well-spaced 3D props, overhead lights, and shadows around the track."""
    pts = track.points
    n_pts = len(pts)
    hw = track.half_road_width_m
    cx_track = 0.5 * (track.x_min + track.x_max)
    cy_track = 0.5 * (track.y_min + track.y_max)
    span_x = max(0.6, track.x_max - track.x_min)
    span_y = max(0.6, track.y_max - track.y_min)
    outer_r = 0.5 * math.hypot(span_x, span_y)

    # Balanced recipe: close spectators' legs & chairs just outside the mat, tables/trees/people further out
    recipe: list[tuple[PropKind, float, float, float, float]] = [
        # (kind, extra_dist_min, extra_dist_max, width_min, width_max)
        ("close_legs", 0.14, 0.34, 0.22, 0.28),
        ("close_legs", 0.16, 0.38, 0.22, 0.28),
        ("close_legs", 0.18, 0.42, 0.22, 0.28),
        ("office_chair", 0.22, 0.52, 0.40, 0.48),
        ("office_chair", 0.26, 0.62, 0.40, 0.48),
        ("backpack", 0.14, 0.42, 0.22, 0.30),
        ("backpack", 0.18, 0.50, 0.22, 0.30),
        ("table", 0.35, 1.05, 0.65, 0.95),
        ("table", 0.45, 1.25, 0.65, 0.95),
        ("table", 0.55, 1.45, 0.65, 0.95),
        ("tree", 0.35, 1.15, 0.42, 0.65),
        ("tree", 0.50, 1.45, 0.46, 0.72),
        ("tree", 0.65, 1.75, 0.50, 0.78),
        ("person_far", 0.65, 1.60, 0.40, 0.50),
        ("person_far", 0.80, 1.90, 0.40, 0.50),
        ("person_far", 0.95, 2.20, 0.40, 0.50),
    ]

    props: list[WorldProp] = []
    # Spread props smoothly around all 360 degrees around the track perimeter
    angles = np.linspace(0.0, 2.0 * math.pi, num_props, endpoint=False)
    rng.shuffle(angles)

    for idx_r in range(min(num_props, len(recipe))):
        kind, d_min, d_max, w_min, w_max = recipe[idx_r]
        base_angle = float(angles[idx_r])
        width_m = float(rng.uniform(w_min, w_max))
        # Guarantee prop's FULL width stays strictly clear of every point of the road!
        req_road_dist = hw + 0.5 * width_m + 0.08

        for attempt in range(40):
            if attempt < 24:
                # Sample radially outward from the track perimeter around base_angle
                ang = base_angle + float(rng.uniform(-0.35, 0.35))
                rad = outer_r * float(rng.uniform(0.78, 1.05)) + float(rng.uniform(d_min, d_max))
                wx = cx_track + rad * math.cos(ang)
                wy = cy_track + rad * math.sin(ang)
            else:
                # Fallback: offset outward from a random track boundary point
                t_idx = int(rng.integers(0, n_pts))
                vx = float(pts[t_idx, 0] - cx_track)
                vy = float(pts[t_idx, 1] - cy_track)
                vnorm = max(1e-4, math.hypot(vx, vy))
                dist = req_road_dist + float(rng.uniform(d_min, d_max))
                wx = float(pts[t_idx, 0]) + (vx / vnorm) * dist
                wy = float(pts[t_idx, 1]) + (vy / vnorm) * dist

            road_dist = _min_dist_to_track(track, wx, wy)
            if road_dist < req_road_dist:
                continue
            # Keep close props reasonably close so they actually appear beside the mat
            if kind in ("close_legs", "backpack") and road_dist > hw + 0.5 * width_m + d_max + 0.40:
                continue
            # Generous spacing between props so the scene stays open and natural
            min_sep = 0.55 if kind in ("table", "tree", "person_far") else 0.42
            if any(math.hypot(wx - p.x, wy - p.y) < min_sep for p in props):
                continue

            variant = int(rng.integers(0, 4))
            if kind == "close_legs":
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(0.75, 0.92)),
                        primary_bgr=_pick_color(rng, _PANTS_PALETTE),
                        secondary_bgr=_pick_color(rng, _SHOE_PALETTE),
                        accent_bgr=(215, 218, 222),
                        variant=variant,
                    )
                )
            elif kind == "person_far":
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(1.55, 1.76)),
                        primary_bgr=_pick_color(rng, _SHIRT_PALETTE),
                        secondary_bgr=_pick_color(rng, _PANTS_PALETTE),
                        accent_bgr=_pick_color(rng, _SKIN_PALETTE),
                        variant=variant,
                    )
                )
            elif kind == "office_chair":
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(0.84, 0.98)),
                        primary_bgr=(44, 46, 52),
                        secondary_bgr=(72, 76, 84),
                        accent_bgr=(32, 34, 38),
                        variant=variant,
                    )
                )
            elif kind == "table":
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(0.68, 0.76)),
                        primary_bgr=_pick_color(rng, _TABLE_WOOD_PALETTE),
                        secondary_bgr=(48, 52, 58),
                        accent_bgr=(36, 40, 46),
                        variant=variant,
                    )
                )
            elif kind == "tree":
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(0.95, 1.50)),
                        primary_bgr=(
                            int(rng.integers(38, 62)),
                            int(rng.integers(108, 148)),
                            int(rng.integers(42, 74)),
                        ),
                        secondary_bgr=(52, 74, 108),
                        accent_bgr=(64, 94, 140),
                        variant=variant,
                    )
                )
            else:  # backpack / lab box / bin
                props.append(
                    WorldProp(
                        kind=kind,
                        x=wx,
                        y=wy,
                        width_m=width_m,
                        height_m=float(rng.uniform(0.28, 0.40)),
                        primary_bgr=_pick_color(rng, _SHIRT_PALETTE),
                        secondary_bgr=(48, 52, 58),
                        accent_bgr=(162, 170, 180),
                        variant=variant,
                    )
                )
            break

    # Generate 4 overhead ceiling lights spread across the track bounding box (for smooth floor glare)
    lights: list[FloorLightSource] = []
    for gx in (0.28, 0.72):
        for gy in (0.28, 0.72):
            lx = track.x_min + (gx + float(rng.uniform(-0.08, 0.08))) * span_x
            ly = track.y_min + (gy + float(rng.uniform(-0.08, 0.08))) * span_y
            lz = float(rng.uniform(1.35, 1.85))
            lights.append(
                FloorLightSource(
                    x=lx,
                    y=ly,
                    z=lz,
                    radius_m=float(rng.uniform(0.22, 0.34)),
                    intensity=float(rng.uniform(0.75, 1.0)),
                    tint_bgr=(240, 248, 255),
                )
            )

    # Generate 4 soft indoor shadow patches crossing parts of the track/shoulders
    normals = track.right_normals
    shadows: list[FloorShadowPatch] = []
    for _ in range(4):
        t_idx = int(rng.integers(0, n_pts))
        off = float(rng.uniform(-hw * 1.4, hw * 1.4))
        sx = float(pts[t_idx, 0] + off * normals[t_idx, 0])
        sy = float(pts[t_idx, 1] + off * normals[t_idx, 1])
        shadows.append(
            FloorShadowPatch(
                x=sx,
                y=sy,
                radius_x_m=float(rng.uniform(0.16, 0.32)),
                radius_y_m=float(rng.uniform(0.14, 0.26)),
                strength=float(rng.uniform(0.65, 1.0)),
            )
        )

    return WorldScenery(props=tuple(props), lights=tuple(lights), shadows=tuple(shadows))


def _project_point(
    wx: float,
    wy: float,
    wz: float,
    *,
    car_x: float,
    car_y: float,
    cos_h: float,
    sin_h: float,
    cam_height_m: float,
    cos_p: float,
    sin_p: float,
    cos_r: float,
    sin_r: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float] | None:
    """Project a 3D world point (wx, wy, wz) into FPV pixels (u, v, depth_z)."""
    dx = wx - car_x
    dy = wy - car_y
    zc0 = dx * cos_h + dy * sin_h
    xc0 = -dx * sin_h + dy * cos_h
    yc0 = cam_height_m - wz

    yc1 = yc0 * cos_p - zc0 * sin_p
    zc1 = yc0 * sin_p + zc0 * cos_p
    if zc1 <= 0.08:
        return None

    xc2 = xc0 * cos_r - yc1 * sin_r
    yc2 = xc0 * sin_r + yc1 * cos_r
    u = cx + fx * (xc2 / zc1)
    v = cy + fy * (yc2 / zc1)
    return u, v, zc1


def _add_gaussian_blob(
    field_map: np.ndarray,
    u_small: float,
    v_small: float,
    rx_small: float,
    ry_small: float,
    amplitude: float,
    *,
    min_y: int = 0,
    max_y: int | None = None,
) -> None:
    """Add a smooth 2D Gaussian blob onto a low-res illumination/shadow field (zero banding, <0.1ms)."""
    sh, sw = field_map.shape
    rx = max(2.0, min(float(sw) * 0.9, rx_small))
    ry = max(1.5, min(float(sh) * 0.9, ry_small))
    x1 = max(0, int(math.floor(u_small - rx * 2.2)))
    x2 = min(sw, int(math.ceil(u_small + rx * 2.2)) + 1)
    y_lo = max(min_y, int(math.floor(v_small - ry * 2.2)))
    y_hi_lim = sh if max_y is None else min(sh, max_y)
    y2 = min(y_hi_lim, int(math.ceil(v_small + ry * 2.2)) + 1)
    if x2 <= x1 or y2 <= y_lo:
        return
    xs = (np.arange(x1, x2, dtype=np.float32) - u_small) / rx
    ys = (np.arange(y_lo, y2, dtype=np.float32) - v_small) / ry
    g = np.exp(-0.5 * (xs[None, :] ** 2 + ys[:, None] ** 2)) * float(amplitude)
    field_map[y_lo:y2, x1:x2] += g


def _blend_contact_shadow(
    canvas: np.ndarray,
    center: tuple[int, int],
    axes: tuple[int, int],
    alpha: float,
) -> None:
    """Fast C++ ROI-clipped soft contact shadow beneath a 3D prop base."""
    h, w = canvas.shape[:2]
    ax = max(3, min(w // 3, axes[0]))
    ay = max(2, min(h // 10, axes[1]))
    x1 = max(0, center[0] - ax - 1)
    y1 = max(0, center[1] - ay - 1)
    x2 = min(w, center[0] + ax + 2)
    y2 = min(h, center[1] + ay + 2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = canvas[y1:y2, x1:x2]
    layer = roi.copy()
    cv2.ellipse(layer, (center[0] - x1, center[1] - y1), (ax, ay), 0.0, 0.0, 360.0, (18, 20, 24), -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _shade(col: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(round(col[0] * factor)))),
        max(0, min(255, int(round(col[1] * factor)))),
        max(0, min(255, int(round(col[2] * factor)))),
    )


def _draw_prop_sprite(
    canvas: np.ndarray,
    prop: WorldProp,
    u_base: float,
    v_base: float,
    px_per_m: float,
) -> None:
    """Draw a stylized, grounded 3D prop anchored at (u_base, v_base) scaled by px_per_m."""
    h_img, w_img = canvas.shape[:2]
    pw = max(6, int(round(prop.width_m * px_per_m)))
    ph = max(10, int(round(prop.height_m * px_per_m)))
    bx = int(round(u_base))
    by = int(round(v_base))

    if bx + pw < -20 or bx - pw > w_img + 20 or by < -20 or by - ph > h_img + 20:
        return

    # Soft feathered floor contact shadow
    sh_rx = max(4, int(round(pw * 0.58)))
    sh_ry = max(2, int(round(min(16.0, pw * 0.12))))
    _blend_contact_shadow(canvas, (bx, by + max(1, sh_ry // 3)), (sh_rx, sh_ry), alpha=0.38)

    p1 = prop.primary_bgr
    p2 = prop.secondary_bgr
    acc = prop.accent_bgr

    if prop.kind == "close_legs":
        # Natural sneakers/shoes + cuffed trouser legs rising upward
        shoe_w = max(6, int(round(pw * 0.34)))
        shoe_h = max(4, int(round(ph * 0.075)))
        leg_w = max(4, int(round(pw * 0.24)))
        sep = max(3, int(round(pw * 0.22)))
        pant_dark = _shade(p1, 0.72)
        sole_col = acc

        for side in (-1, 1):
            lx = bx + side * sep
            x1 = lx - leg_w // 2
            x2 = lx + leg_w // 2
            y_top = by - ph
            y_ank = by - shoe_h + 2
            # Tapered pant leg with side shading fold
            cv2.rectangle(canvas, (x1, y_top), (x2, y_ank), p1, -1)
            cv2.rectangle(canvas, (x1, y_top), (x1 + max(1, leg_w // 3), y_ank), pant_dark, -1)
            cv2.line(canvas, (x1, y_top), (x1, y_ank), _shade(p1, 0.55), 1, cv2.LINE_AA)
            cv2.line(canvas, (x2, y_top), (x2, y_ank), _shade(p1, 0.55), 1, cv2.LINE_AA)

            # Low-profile sneaker silhouette at floor contact
            sx1 = lx - shoe_w // 2 + (side * max(1, shoe_w // 10))
            sx2 = sx1 + shoe_w
            sole_h = max(2, shoe_h // 3)
            upper_y = by - shoe_h
            shoe_poly = np.array(
                [
                    (sx1 + shoe_w // 6, upper_y),
                    (sx2 - shoe_w // 6, upper_y),
                    (sx2, by - sole_h),
                    (sx1, by - sole_h),
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, shoe_poly, p2, cv2.LINE_AA)
            cv2.polylines(canvas, [shoe_poly], True, _shade(p2, 0.60), 1, cv2.LINE_AA)
            # Crisp rubber sole + lace accent
            cv2.rectangle(canvas, (sx1, by - sole_h), (sx2, by), sole_col, -1)
            cv2.rectangle(canvas, (sx1, by - sole_h), (sx2, by), (50, 52, 58), 1)
            if shoe_w >= 14:
                cv2.line(canvas, (lx - shoe_w // 6, upper_y + 2), (lx + shoe_w // 6, upper_y + 2), sole_col, 1, cv2.LINE_AA)

    elif prop.kind == "office_chair":
        # 5-star caster base + wheels + central stem + seat & backrest
        wheel_r = max(2, min(22, int(round(pw * 0.07))))
        base_y = by - wheel_r
        stem_w = max(3, int(round(pw * 0.09)))
        seat_y = by - int(round(ph * 0.48))
        seat_h = max(4, int(round(ph * 0.10)))
        back_top = by - ph

        arm_y = by - int(round(ph * 0.13))
        for frac in (-0.45, -0.17, 0.17, 0.45):
            wx_c = bx + int(round(pw * frac))
            cv2.line(canvas, (bx, arm_y), (wx_c, base_y), p2, max(2, int(round(wheel_r * 0.85))), cv2.LINE_AA)
            cv2.circle(canvas, (wx_c, base_y), wheel_r, acc, -1, cv2.LINE_AA)
            cv2.circle(canvas, (wx_c, base_y), max(1, wheel_r // 2), (96, 100, 110), -1, cv2.LINE_AA)

        cv2.rectangle(canvas, (bx - stem_w // 2, seat_y), (bx + stem_w // 2, arm_y + 2), p2, -1)
        cv2.rectangle(canvas, (bx - pw // 2, seat_y - seat_h), (bx + pw // 2, seat_y), p1, -1)
        cv2.rectangle(canvas, (bx - pw // 2, seat_y - seat_h), (bx + pw // 2, seat_y), acc, 1)
        bw_half = int(round(pw * 0.42))
        cv2.rectangle(canvas, (bx - bw_half, back_top), (bx + bw_half, seat_y - seat_h), _shade(p1, 0.88), -1)
        cv2.rectangle(canvas, (bx - bw_half, back_top), (bx + bw_half, seat_y - seat_h), acc, 1)

    elif prop.kind == "table":
        leg_w = max(2, int(round(pw * 0.055)))
        top_h = max(3, int(round(ph * 0.085)))
        y_top = by - ph
        x_l = bx - pw // 2
        x_r = bx + pw // 2
        in_l = x_l + max(2, int(round(pw * 0.08)))
        in_r = x_r - max(2, int(round(pw * 0.08)))

        rear_off = max(2, int(round(pw * 0.08)))
        cv2.rectangle(canvas, (in_l + rear_off, y_top + top_h), (in_l + rear_off + leg_w, by - max(2, top_h // 2)), _shade(p2, 0.72), -1)
        cv2.rectangle(canvas, (in_r - rear_off - leg_w, y_top + top_h), (in_r - rear_off, by - max(2, top_h // 2)), _shade(p2, 0.72), -1)

        cv2.rectangle(canvas, (in_l, y_top + top_h), (in_l + leg_w, by), p2, -1)
        cv2.rectangle(canvas, (in_r - leg_w, y_top + top_h), (in_r, by), p2, -1)

        apron_h = max(2, int(round(ph * 0.055)))
        cv2.rectangle(canvas, (x_l + 2, y_top + top_h), (x_r - 2, y_top + top_h + apron_h), acc, -1)
        cv2.rectangle(canvas, (x_l, y_top), (x_r, y_top + top_h), p1, -1)
        cv2.rectangle(canvas, (x_l, y_top), (x_r, y_top + top_h), _shade(p1, 0.60), 1)

    elif prop.kind == "tree":
        pot_h = max(4, int(round(ph * 0.16)))
        pot_w_top = max(6, int(round(pw * 0.34)))
        pot_w_bot = max(4, int(round(pw * 0.24)))
        if prop.variant % 2 == 0:
            pot_poly = np.array(
                [
                    (bx - pot_w_top // 2, by - pot_h),
                    (bx + pot_w_top // 2, by - pot_h),
                    (bx + pot_w_bot // 2, by),
                    (bx - pot_w_bot // 2, by),
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, pot_poly, acc, cv2.LINE_AA)
            cv2.polylines(canvas, [pot_poly], True, _shade(acc, 0.65), 1, cv2.LINE_AA)
            trunk_bot = by - pot_h
        else:
            trunk_bot = by

        trunk_w = max(2, int(round(pw * 0.11)))
        canopy_cy = by - int(round(ph * 0.66))
        cv2.rectangle(canvas, (bx - trunk_w // 2, canopy_cy), (bx + trunk_w // 2, trunk_bot), p2, -1)
        cv2.line(canvas, (bx - trunk_w // 2, canopy_cy), (bx - trunk_w // 2, trunk_bot), _shade(p2, 0.65), 1)

        r_main = max(6, int(round(min(pw * 0.46, ph * 0.33))))
        cv2.circle(canvas, (bx, canopy_cy), r_main, _shade(p1, 0.78), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx - r_main // 2, canopy_cy + r_main // 5), int(r_main * 0.72), _shade(p1, 0.85), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx + r_main // 2, canopy_cy + r_main // 6), int(r_main * 0.70), _shade(p1, 0.80), -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx, canopy_cy - r_main // 3), int(r_main * 0.76), p1, -1, cv2.LINE_AA)
        cv2.circle(canvas, (bx - r_main // 4, canopy_cy - r_main // 2), int(r_main * 0.42), _shade(p1, 1.22), -1, cv2.LINE_AA)

    elif prop.kind == "person_far":
        head_r = max(3, int(round(ph * 0.072)))
        head_cy = by - ph + head_r + 1
        neck_y = head_cy + head_r
        hip_y = by - int(round(ph * 0.48))
        shoe_h = max(2, int(round(ph * 0.045)))

        leg_w = max(2, int(round(pw * 0.21)))
        sep = max(2, int(round(pw * 0.15)))
        for side in (-1, 1):
            lx = bx + side * sep
            cv2.rectangle(canvas, (lx - leg_w // 2, hip_y), (lx + leg_w // 2, by - shoe_h), p2, -1)
            cv2.rectangle(canvas, (lx - leg_w // 2 - 1, by - shoe_h), (lx + leg_w // 2 + 2, by), (34, 34, 38), -1)

        torso_half = max(4, int(round(pw * 0.35)))
        cv2.rectangle(canvas, (bx - torso_half, neck_y + 1), (bx + torso_half, hip_y + 2), p1, -1)
        cv2.ellipse(canvas, (bx, neck_y + max(2, head_r // 2)), (torso_half, max(2, head_r // 2)), 0, 180, 360, p1, -1, cv2.LINE_AA)
        arm_w = max(2, int(round(pw * 0.11)))
        arm_bot = hip_y + int(round((by - hip_y) * 0.14))
        cv2.rectangle(canvas, (bx - torso_half - arm_w, neck_y + 2), (bx - torso_half + 1, arm_bot), _shade(p1, 0.85), -1)
        cv2.rectangle(canvas, (bx + torso_half - 1, neck_y + 2), (bx + torso_half + arm_w, arm_bot), _shade(p1, 0.85), -1)

        cv2.circle(canvas, (bx, head_cy), head_r, acc, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx, head_cy - max(1, head_r // 4)), (head_r, max(2, int(head_r * 0.65))), 0, 180, 360, (38, 34, 32), -1, cv2.LINE_AA)

    else:  # backpack / lab box / bin
        x1 = bx - pw // 2
        x2 = bx + pw // 2
        y1 = by - ph
        if prop.variant % 2 == 0:
            cv2.rectangle(canvas, (x1, y1 + ph // 4), (x2, by), p1, -1)
            cv2.ellipse(canvas, (bx, y1 + ph // 4), (pw // 2, max(2, ph // 4)), 0, 180, 360, p1, -1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1 + pw // 6, by - ph // 2), (x2 - pw // 6, by - 2), _shade(p1, 0.78), -1)
            cv2.line(canvas, (x1 + pw // 6, by - ph // 2), (x2 - pw // 6, by - ph // 2), acc, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, by), p2, -1)
            cv2.rectangle(canvas, (x1 - 2, y1), (x2 + 2, y1 + max(3, ph // 8)), acc, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, by), (28, 30, 34), 1)


def render_world_scenery(
    canvas: np.ndarray,
    scenery: WorldScenery,
    *,
    car_x: float,
    car_y: float,
    heading: float,
    cam_height_m: float,
    pitch_deg: float,
    roll_rad: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    horizon_y: int,
    glare_intensity: float = 0.0,
    shadow_intensity: float = 0.0,
    surface_gloss: float = 1.0,
) -> None:
    """Render smooth Gaussian floor shadows & specular glare, plus painter-sorted 3D props."""
    cos_h = math.cos(heading)
    sin_h = math.sin(heading)
    p_rad = math.radians(pitch_deg)
    cos_p = math.cos(p_rad)
    sin_p = math.sin(p_rad)
    cos_r = math.cos(roll_rad)
    sin_r = math.sin(roll_rad)
    h_img, w_img = canvas.shape[:2]

    proj_kw = dict(
        car_x=car_x,
        car_y=car_y,
        cos_h=cos_h,
        sin_h=sin_h,
        cam_height_m=cam_height_m,
        cos_p=cos_p,
        sin_p=sin_p,
        cos_r=cos_r,
        sin_r=sin_r,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )

    # 1. Smooth Gaussian lighting pass (floor shadows + specular floor glare + ceiling bloom)
    # Computed on a fast 1/4-res field and upscaled bilinearly -> photorealistic smooth falloff, zero rings!
    has_shadows = shadow_intensity > 0.0 and bool(scenery.shadows)
    has_glare = glare_intensity > 0.0 and bool(scenery.lights)
    if has_shadows or has_glare:
        ds = 4
        sw = max(32, w_img // ds)
        sh = max(24, h_img // ds)
        hor_s = max(0, min(sh - 1, horizon_y // ds))

        shadow_field = np.zeros((sh, sw), dtype=np.float32) if has_shadows else None
        glare_field = np.zeros((sh, sw), dtype=np.float32) if has_glare else None

        if shadow_field is not None:
            for sh_p in scenery.shadows:
                proj = _project_point(sh_p.x, sh_p.y, 0.0, **proj_kw)
                if proj is None:
                    continue
                u, v, zc = proj
                if zc > 3.5 or v < horizon_y - 4 or v > h_img + 80:
                    continue
                rx = (sh_p.radius_x_m / zc) * fx * 0.55 / ds
                ry = (sh_p.radius_y_m / zc) * fy * 0.14 / ds
                _add_gaussian_blob(
                    shadow_field,
                    u / ds,
                    v / ds,
                    rx,
                    ry,
                    shadow_intensity * sh_p.strength,
                    min_y=hor_s,
                )

        if glare_field is not None:
            for lt in scenery.lights:
                proj_floor = _project_point(lt.x, lt.y, 0.0, **proj_kw)
                if proj_floor is not None:
                    u, v, zc = proj_floor
                    if 0.15 < zc < 3.8 and horizon_y <= v <= h_img + 60:
                        rx = (lt.radius_m / zc) * fx * 0.72 / ds
                        ry = (lt.radius_m / zc) * fy * 0.16 / ds
                        amp = glare_intensity * lt.intensity * surface_gloss
                        _add_gaussian_blob(glare_field, u / ds, v / ds, rx, ry, amp, min_y=hor_s)

                proj_ceil = _project_point(lt.x, lt.y, lt.z, **proj_kw)
                if proj_ceil is not None:
                    uc, vc, zc_c = proj_ceil
                    if 0.20 < zc_c < 4.5 and -30 <= vc <= horizon_y:
                        rc = (0.20 / zc_c) * fx * 0.65 / ds
                        _add_gaussian_blob(
                            glare_field,
                            uc / ds,
                            vc / ds,
                            rc,
                            rc * 0.55,
                            glare_intensity * 0.65,
                            max_y=hor_s + 2,
                        )

        if shadow_field is not None and float(shadow_field.max()) > 1e-4:
            sh_u8 = np.round((1.0 - np.clip(shadow_field, 0.0, 0.30)) * 255.0).astype(np.uint8)
            sh_full = cv2.resize(sh_u8, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
            cv2.multiply(canvas, cv2.cvtColor(sh_full, cv2.COLOR_GRAY2BGR), dst=canvas, scale=1.0 / 255.0)
        if glare_field is not None and float(glare_field.max()) > 1e-4:
            gl_clipped = np.clip(glare_field, 0.0, 0.42)
            inv_u8 = np.round((1.0 - gl_clipped) * 255.0).astype(np.uint8)
            inv_full = cv2.resize(inv_u8, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
            cv2.multiply(canvas, cv2.cvtColor(inv_full, cv2.COLOR_GRAY2BGR), dst=canvas, scale=1.0 / 255.0)
            gl_u8 = np.round(gl_clipped * 250.0).astype(np.uint8)
            gl_full = cv2.resize(gl_u8, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
            cv2.add(canvas, cv2.cvtColor(gl_full, cv2.COLOR_GRAY2BGR), dst=canvas)

    # 2. Project & painter-sort 3D props back-to-front (largest depth first)
    visible: list[tuple[float, float, float, float, WorldProp]] = []
    for prop in scenery.props:
        proj = _project_point(prop.x, prop.y, 0.0, **proj_kw)
        if proj is None:
            continue
        u, v, zc = proj
        if zc > 4.5:
            continue
        px_per_m = fy / zc
        visible.append((zc, u, v, px_per_m, prop))

    visible.sort(key=lambda item: item[0], reverse=True)
    for _, u, v, px_per_m, prop in visible:
        _draw_prop_sprite(canvas, prop, u, v, px_per_m)
