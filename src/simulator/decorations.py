"""Procedural floor artwork & track markings for detailed GP race mats (`mat_style: gp_mat`).

Draws off-road scenery (slate mat border, sand/grass islands, blue pond, pit/parking bay,
stacked tire barriers, trees/bushes, rocks, yellow-black roadside barriers) before the asphalt
layer, and on-road markings (checkered start/finish line, directional lane chevrons) on top.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from src.simulator.track import Track


def _poly_to_px(track: Track, pts_m: list[list[float]]) -> np.ndarray:
    arr = np.asarray(pts_m, dtype=np.float64)
    u = np.round((arr[:, 0] - track.x_min) * track.ppm).astype(np.int32)
    v = np.round((arr[:, 1] - track.y_min) * track.ppm).astype(np.int32)
    return np.column_stack([u, v])


def _pt_to_px(track: Track, x: float, y: float) -> tuple[int, int]:
    u, v = track.world_to_mat_px(x, y)
    return int(round(u)), int(round(v))


def _draw_pond(canvas: np.ndarray, track: Track, pts_m: list[list[float]]) -> None:
    """Draw a blue pond with a soft sandy shore and gentle horizontal water ripples."""
    poly = _poly_to_px(track, pts_m)
    if len(poly) < 3:
        return
    shore_w = max(4, int(round(0.03 * track.ppm)))
    cv2.polylines(canvas, [poly], isClosed=True, color=(112, 168, 214), thickness=shore_w, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [poly], color=(216, 154, 78), lineType=cv2.LINE_AA)

    # Subtle wavy lighter-blue water highlights clipped inside the pond mask
    h, w = canvas.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], color=255)
    x0, y0, bw, bh = cv2.boundingRect(poly)
    ripple_layer = canvas.copy()
    step_y = max(10, int(round(0.09 * track.ppm)))
    step_x = max(12, int(round(0.08 * track.ppm)))
    for ry in range(y0 + step_y // 2, y0 + bh, step_y):
        pts = []
        for rx in range(x0, x0 + bw + step_x, max(4, step_x // 3)):
            wy = int(round(ry + 3.0 * math.sin((rx - x0) * 0.08 + ry * 0.03)))
            pts.append([rx, wy])
        if len(pts) >= 2:
            cv2.polylines(
                ripple_layer,
                [np.asarray(pts, dtype=np.int32)],
                isClosed=False,
                color=(236, 186, 118),
                thickness=max(1, int(round(0.007 * track.ppm))),
                lineType=cv2.LINE_AA,
            )
    canvas[mask > 0] = ripple_layer[mask > 0]


def _draw_parking_bay(canvas: np.ndarray, track: Track, bay: dict[str, Any]) -> None:
    """Draw a paved gray pit/parking area with diagonal hatching, yellow angled stalls, and a blue P sign."""
    x0 = float(bay["x"])
    y0 = float(bay["y"])
    w_m = float(bay["width"])
    h_m = float(bay["height"])
    stalls = int(bay.get("stalls", 5))
    hatch_side = str(bay.get("hatch_side", "left"))  # "left" or "right"

    p0 = _pt_to_px(track, x0, y0)
    p1 = _pt_to_px(track, x0 + w_m, y0 + h_m)
    lx, rx = min(p0[0], p1[0]), max(p0[0], p1[0])
    ty, by = min(p0[1], p1[1]), max(p0[1], p1[1])
    if rx <= lx + 4 or by <= ty + 4:
        return

    # Paved slate-gray parking apron
    cv2.rectangle(canvas, (lx, ty), (rx, by), (144, 134, 122), thickness=-1)
    cv2.rectangle(canvas, (lx, ty), (rx, by), (176, 174, 170), thickness=max(2, int(round(0.008 * track.ppm))))

    bw = rx - lx
    bh = by - ty
    hatch_w = int(round(bw * 0.24))
    line_t = max(2, int(round(0.007 * track.ppm)))

    # Diagonal light-gray/white hatched no-parking apron on one side
    hx0 = lx if hatch_side == "left" else (rx - hatch_w)
    hx1 = lx + hatch_w if hatch_side == "left" else rx
    stride = max(7, int(round(0.045 * track.ppm)))
    for offset in range(-bh, hatch_w + bh, stride):
        ax = max(hx0, min(hx1, hx0 + offset))
        ay = ty + max(0, -offset)
        bx = max(hx0, min(hx1, hx0 + offset + bh))
        by_pt = by - max(0, (hx0 + offset + bh) - hx1)
        if ax < bx and ay < by_pt:
            cv2.line(canvas, (ax, by_pt), (bx, ay), (186, 184, 180), thickness=max(1, line_t - 1), lineType=cv2.LINE_AA)

    # Angled yellow parking stalls
    sx0 = (hx1 + int(bw * 0.04)) if hatch_side == "left" else (lx + int(bw * 0.06))
    sx1 = (rx - int(bw * 0.08)) if hatch_side == "left" else (hx0 - int(bw * 0.04))
    stall_top = ty + int(bh * 0.14)
    stall_bot = ty + int(bh * 0.68)
    slant = int(round((stall_bot - stall_top) * 0.35))
    yellow = (46, 202, 224)

    if sx1 > sx0 + 10 and stalls >= 1:
        cv2.line(canvas, (sx0 + slant, stall_top), (sx1, stall_top), yellow, thickness=line_t, lineType=cv2.LINE_AA)
        step = (sx1 - sx0 - slant) / float(stalls)
        for i in range(stalls + 1):
            bx_s = int(round(sx0 + i * step))
            tx_s = bx_s + slant
            cv2.line(canvas, (tx_s, stall_top), (bx_s, stall_bot), yellow, thickness=line_t, lineType=cv2.LINE_AA)

    # Circular blue 'P' parking icon in lower corner
    p_rad = max(8, int(round(min(bw, bh) * 0.15)))
    px = (rx - p_rad - int(bw * 0.05)) if hatch_side == "left" else (lx + p_rad + int(bw * 0.05))
    py = by - p_rad - int(bh * 0.08)
    cv2.circle(canvas, (px, py), p_rad, (205, 118, 42), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (px, py), p_rad, (230, 230, 230), thickness=max(1, line_t - 1), lineType=cv2.LINE_AA)
    font_scale = max(0.35, p_rad / 18.0)
    cv2.putText(
        canvas,
        "P",
        (px - int(p_rad * 0.42), py + int(p_rad * 0.42)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (242, 242, 242),
        max(1, int(round(p_rad / 8.0))),
        cv2.LINE_AA,
    )


def _draw_tire(canvas: np.ndarray, track: Track, x: float, y: float, radius_m: float = 0.065) -> None:
    """Draw a single top-down rubber racing tire (charcoal outer ring + tread + hollow center)."""
    cx, cy = _pt_to_px(track, x, y)
    r = max(5, int(round(radius_m * track.ppm)))
    # Ground shadow
    cv2.circle(canvas, (cx + max(1, r // 6), cy + max(1, r // 6)), r, (38, 46, 38), thickness=-1, lineType=cv2.LINE_AA)
    # Outer rubber tire body
    cv2.circle(canvas, (cx, cy), r, (42, 40, 38), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), max(2, int(r * 0.78)), (74, 72, 68), thickness=max(1, r // 6), lineType=cv2.LINE_AA)
    # Hollow center hole showing subtle shadowed interior
    cv2.circle(canvas, (cx, cy), max(2, int(r * 0.44)), (58, 72, 54), thickness=-1, lineType=cv2.LINE_AA)


def _draw_tree(canvas: np.ndarray, track: Track, x: float, y: float, radius_m: float = 0.11, variant: int = 0) -> None:
    """Draw a stylized top-down green tree/bush cluster with layered foliage and subtle ground shadow."""
    cx, cy = _pt_to_px(track, x, y)
    r = max(6, int(round(radius_m * track.ppm)))
    # Soft drop shadow
    cv2.circle(canvas, (cx + max(2, r // 4), cy + max(2, r // 4)), int(r * 0.96), (48, 78, 52), thickness=-1, lineType=cv2.LINE_AA)

    if variant % 2 == 0:
        # Rounded deciduous tree with 3 organic canopy lobes
        cv2.circle(canvas, (cx, cy), r, (44, 134, 62), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx - r // 3, cy - r // 4), int(r * 0.68), (58, 166, 82), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx + r // 4, cy + r // 5), int(r * 0.62), (48, 150, 68), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx - r // 4, cy - r // 3), int(r * 0.36), (82, 194, 108), thickness=-1, lineType=cv2.LINE_AA)
    else:
        # Elongated conifer/cypress silhouette like the mat's side trees
        cv2.ellipse(canvas, (cx, cy), (int(r * 1.25), int(r * 0.62)), 0, 0, 360, (44, 136, 58), thickness=-1, lineType=cv2.LINE_AA)
        cv2.ellipse(
            canvas,
            (cx - r // 6, cy - r // 8),
            (int(r * 0.92), int(r * 0.42)),
            0,
            0,
            360,
            (68, 178, 86),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        # Short brown trunk peek
        cv2.line(
            canvas,
            (cx - int(r * 1.35), cy),
            (cx - int(r * 0.95), cy),
            (46, 78, 114),
            thickness=max(2, r // 6),
            lineType=cv2.LINE_AA,
        )


def _draw_rock(canvas: np.ndarray, track: Track, x: float, y: float, radius_m: float = 0.065) -> None:
    """Draw a small rounded gray boulder on the roadside."""
    cx, cy = _pt_to_px(track, x, y)
    r = max(4, int(round(radius_m * track.ppm)))
    cv2.ellipse(canvas, (cx + 2, cy + 2), (int(r * 1.15), int(r * 0.85)), 18, 0, 360, (82, 92, 98), thickness=-1, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (int(r * 1.10), int(r * 0.82)), 18, 0, 360, (162, 162, 160), thickness=-1, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx - r // 4, cy - r // 5), (int(r * 0.55), int(r * 0.36)), 18, 0, 360, (194, 194, 192), thickness=-1, lineType=cv2.LINE_AA)


def _draw_yellow_black_barrier(
    canvas: np.ndarray,
    track: Track,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width_m: float = 0.075,
) -> None:
    """Draw a yellow-and-black striped safety barrier strip between two world points."""
    p1 = np.array(track.world_to_mat_px(x1, y1), dtype=np.float64)
    p2 = np.array(track.world_to_mat_px(x2, y2), dtype=np.float64)
    vec = p2 - p1
    length = float(np.hypot(vec[0], vec[1]))
    if length < 4.0:
        return
    u_dir = vec / length
    n_dir = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
    half_w = max(3.0, 0.5 * width_m * track.ppm)

    # Outer dark border rectangle
    corners = np.round([
        p1 - half_w * n_dir,
        p2 - half_w * n_dir,
        p2 + half_w * n_dir,
        p1 + half_w * n_dir,
    ]).astype(np.int32)
    cv2.fillConvexPoly(canvas, corners, (28, 30, 32), lineType=cv2.LINE_AA)

    # Alternating bright yellow & dark charcoal stripes
    stripe_len = max(5.0, 0.042 * track.ppm)
    n_stripes = max(2, int(round(length / stripe_len)))
    step = length / n_stripes
    for i in range(n_stripes):
        if i % 2 != 0:
            continue
        s0 = p1 + (i * step + 1.0) * u_dir
        s1 = p1 + ((i + 1) * step - 1.0) * u_dir
        quad = np.round([
            s0 - (half_w - 1.5) * n_dir,
            s1 - (half_w - 1.5) * n_dir,
            s1 + (half_w - 1.5) * n_dir,
            s0 + (half_w - 1.5) * n_dir,
        ]).astype(np.int32)
        cv2.fillConvexPoly(canvas, quad, (36, 198, 228), lineType=cv2.LINE_AA)


def draw_gp_background_decorations(canvas: np.ndarray, track: Track, decorations: dict[str, Any]) -> None:
    """Draw base mat surface, sand/grass zones, pond, and parking bays BEFORE road asphalt."""
    h, w = canvas.shape[:2]
    # Muted blue-slate GP mat outer background (matches printed race-mat aesthetic)
    canvas[:, :] = (94, 82, 62)

    # Subtle woven mat framing rectangle
    pad = max(8, int(round(0.03 * track.ppm)))
    cv2.rectangle(canvas, (pad, pad), (w - pad, h - pad), (82, 72, 54), thickness=max(2, pad // 2))

    # Sand / tan infield polygons
    for poly_m in decorations.get("sand_zones", []):
        pts = _poly_to_px(track, poly_m)
        if len(pts) >= 3:
            cv2.fillPoly(canvas, [pts], color=(116, 178, 224), lineType=cv2.LINE_AA)

    # Green grass islands & border patches
    for poly_m in decorations.get("grass_zones", []):
        pts = _poly_to_px(track, poly_m)
        if len(pts) >= 3:
            cv2.fillPoly(canvas, [pts], color=(62, 152, 74), lineType=cv2.LINE_AA)

    # Blue ponds / water features
    for pond_m in decorations.get("ponds", []):
        _draw_pond(canvas, track, pond_m)

    # Paved pit / parking bays
    for bay in decorations.get("parking_bays", []):
        _draw_parking_bay(canvas, track, bay)


def draw_gp_roadside_props(canvas: np.ndarray, track: Track, decorations: dict[str, Any]) -> None:
    """Draw roadside props (tires, trees, rocks, yellow-black barriers) AFTER road edges/curbs."""
    # Single tires or tire rows
    for tire in decorations.get("tires", []):
        if len(tire) >= 5:
            # Tire row: [x1, y1, x2, y2, count, optional_radius]
            x1, y1, x2, y2, count = float(tire[0]), float(tire[1]), float(tire[2]), float(tire[3]), int(tire[4])
            rad = float(tire[5]) if len(tire) >= 6 else 0.068
            for k in range(max(1, count)):
                t = 0.5 if count == 1 else k / float(count - 1)
                _draw_tire(canvas, track, x1 + t * (x2 - x1), y1 + t * (y2 - y1), radius_m=rad)
        elif len(tire) >= 2:
            rad = float(tire[2]) if len(tire) >= 3 else 0.068
            _draw_tire(canvas, track, float(tire[0]), float(tire[1]), radius_m=rad)

    # Roadside trees & bushes
    for idx, tree in enumerate(decorations.get("trees", [])):
        if len(tree) >= 2:
            rad = float(tree[2]) if len(tree) >= 3 else 0.105
            variant = int(tree[3]) if len(tree) >= 4 else idx
            _draw_tree(canvas, track, float(tree[0]), float(tree[1]), radius_m=rad, variant=variant)

    # Small gray boulders / rocks
    for rock in decorations.get("rocks", []):
        if len(rock) >= 2:
            rad = float(rock[2]) if len(rock) >= 3 else 0.062
            _draw_rock(canvas, track, float(rock[0]), float(rock[1]), radius_m=rad)

    # Yellow-and-black striped roadside barriers
    for bar in decorations.get("barriers", []):
        if len(bar) >= 4:
            width_m = float(bar[4]) if len(bar) >= 5 else 0.075
            _draw_yellow_black_barrier(canvas, track, float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3]), width_m)


def draw_gp_road_markings(canvas: np.ndarray, track: Track, decorations: dict[str, Any]) -> None:
    """Draw on-asphalt GP markings: subtle lane chevrons and checkered start/finish line."""
    n = len(track.points)

    # Directional lane chevrons ('>>>>') painted on both lane halves along straight zones
    # Kept muted slate-gray (low contrast vs. crisp bright white centerline & borders) like the real mat
    chev_color = (96, 86, 78)
    chev_thick = max(2, int(round(0.011 * track.ppm)))
    for s_norm in decorations.get("chevrons_s", []):
        base_s = (float(s_norm) % 1.0) * track.total_length_m
        for k in range(4):
            target_s = (base_s + k * 0.068) % track.total_length_m
            idx = int(np.searchsorted(track.arc_lengths, target_s)) % n
            p = track.points[idx]
            t_vec = track.tangents[idx]
            n_vec = track.right_normals[idx]

            # Draw one chevron in the left half-lane and one in the right half-lane
            for lane_side in (-0.50, 0.50):
                center = p + lane_side * track.half_road_width_m * n_vec
                tip = center + 0.030 * t_vec
                wing_l = center - 0.022 * t_vec - 0.044 * n_vec
                wing_r = center - 0.022 * t_vec + 0.044 * n_vec
                pts = np.array(
                    [_pt_to_px(track, *wing_l), _pt_to_px(track, *tip), _pt_to_px(track, *wing_r)],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [pts], isClosed=False, color=chev_color, thickness=chev_thick, lineType=cv2.LINE_AA)

    # Checkered black-and-white start/finish line at s = 0 (or configured s_norm)
    if decorations.get("checkered_start", True):
        start_s = (float(decorations.get("start_line_s", 0.0)) % 1.0) * track.total_length_m
        idx0 = int(np.searchsorted(track.arc_lengths, start_s)) % n
        p0 = track.points[idx0]
        t0 = track.tangents[idx0]
        n0 = track.right_normals[idx0]

        cols = 8
        rows = 2
        sq_len = 0.032
        half_w = track.half_road_width_m * 0.94
        cell_w = (2.0 * half_w) / cols

        for r in range(rows):
            s_a = (r - rows * 0.5) * sq_len
            s_b = s_a + sq_len
            for c in range(cols):
                l_a = -half_w + c * cell_w
                l_b = l_a + cell_w
                quad_m = [
                    p0 + s_a * t0 + l_a * n0,
                    p0 + s_b * t0 + l_a * n0,
                    p0 + s_b * t0 + l_b * n0,
                    p0 + s_a * t0 + l_b * n0,
                ]
                quad_px = np.array([_pt_to_px(track, float(q[0]), float(q[1])) for q in quad_m], dtype=np.int32)
                color = (205, 205, 202) if (r + c) % 2 == 0 else (32, 28, 26)
                cv2.fillConvexPoly(canvas, quad_px, color, lineType=cv2.LINE_AA)
