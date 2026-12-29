"""1:1 physical-scale A4 printable gate cutout & ArUco sticker generator (M7.2).

Generates razor-sharp PNG sheets and a ready-to-print multi-page A4 PDF using only
OpenCV + Pillow (zero extra dependencies):
  1. 1:1 A4 Landscape cardboard/foamboard arch cutout template + 2 slot-fit base feet + 100 mm ruler
  2. 1:1 A4 Portrait ArUco sticker & gate number badge sheets for Gates 1..10 (front + back)
  3. 1:1 A4 Portrait special extras sheet: Gate 10 checkered finish flags, Gate 1 traffic-light
     anchor ArUco marker (ID 60), and Phase 2B rival car markers (IDs 70, 71).

IMPORTANT: Always print at "100% / Actual Size" (disable "Fit to Page") and verify
the printed 100 mm calibration bar with a physical ruler.

Usage:
    py -m src.gates.printable --output data/gates_printable --dpi 300
    py -m src.gates.printable --spec configs/gate_spec.yaml --output data/gates_printable --slot-mm 3.0
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.gates.spec import (
    DEFAULT_GATE_SPEC_PATH,
    ArucoStandard,
    GateArenaSpec,
    GateDefinition,
    GateMarkerPlacement,
    load_gate_spec,
)

A4_PORTRAIT_MM: tuple[float, float] = (210.0, 297.0)
A4_LANDSCAPE_MM: tuple[float, float] = (297.0, 210.0)


def mm_to_px(mm: float, dpi: int) -> int:
    """Convert physical millimeters to integer pixels at the given DPI."""
    return int(round((float(mm) / 25.4) * int(dpi)))


def render_aruco_marker_patch(
    marker_id: int,
    aruco_std: ArucoStandard,
    marker_size_px: int,
    quiet_zone_px: int,
) -> np.ndarray:
    """Render a crisp BGR ArUco marker surrounded by a pure-white quiet zone."""
    sz = max(16, int(marker_size_px))
    qz = max(0, int(quiet_zone_px))
    dictionary = aruco_std.get_dictionary()
    gray = cv2.aruco.generateImageMarker(dictionary, int(marker_id), sz, borderBits=int(aruco_std.border_bits))
    total = sz + 2 * qz
    canvas = np.full((total, total, 3), 255, dtype=np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    canvas[qz : qz + sz, qz : qz + sz] = bgr
    return canvas


def _draw_dashed_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int,
    dash_px: int,
) -> None:
    """Draw a clean dashed rectangle outline."""
    step = max(4, dash_px * 2)
    for x in range(x1, x2, step):
        cv2.line(img, (x, y1), (min(x2, x + dash_px), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x2, x + dash_px), y2), color, thickness)
    for y in range(y1, y2, step):
        cv2.line(img, (x1, y), (x1, min(y2, y + dash_px)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y2, y + dash_px)), color, thickness)


def _draw_calibration_ruler(img: np.ndarray, origin_x_mm: float, origin_y_mm: float, dpi: int) -> None:
    """Draw a 100 mm physical scale verification ruler (10 mm ticks + 5 mm half-ticks)."""
    x0 = mm_to_px(origin_x_mm, dpi)
    y0 = mm_to_px(origin_y_mm, dpi)
    w_100 = mm_to_px(100.0, dpi)
    tick_big = max(4, mm_to_px(3.5, dpi))
    tick_small = max(2, mm_to_px(2.0, dpi))
    thick = max(1, int(round(dpi / 150.0)))
    font_s = dpi / 600.0

    cv2.line(img, (x0, y0), (x0 + w_100, y0), (30, 30, 30), thick)
    for mm in range(0, 101, 5):
        tx = x0 + mm_to_px(float(mm), dpi)
        is_major = mm % 10 == 0
        th = tick_big if is_major else tick_small
        cv2.line(img, (tx, y0 - th), (tx, y0 + th // 2), (30, 30, 30), thick)
        if mm in (0, 50, 100):
            lbl = f"{mm}mm"
            cv2.putText(
                img,
                lbl,
                (tx - mm_to_px(3.0, dpi), y0 + mm_to_px(4.8, dpi)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_s,
                (40, 40, 40),
                thick,
                cv2.LINE_AA,
            )
    cv2.putText(
        img,
        "SCALE CHECK: 100 mm (Print at 100% / Actual Size - NO Fit to Page)",
        (x0, y0 - mm_to_px(4.5, dpi)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_s * 0.95,
        (60, 60, 60),
        thick,
        cv2.LINE_AA,
    )


def _draw_gate_badge(
    img: np.ndarray,
    x1: int,
    y1: int,
    size_px: int,
    gate_number: int,
    role: str,
    side_label: str,
    dpi: int,
) -> None:
    """Draw a high-contrast cut-out gate number badge beside a gate's ArUco stickers."""
    thick = max(1, int(round(dpi / 150.0)))
    x2 = x1 + size_px
    y2 = y1 + size_px

    if role == "start":
        accent = (45, 165, 55)  # Racing green
        tag = "START"
    elif role == "finish":
        accent = (35, 35, 35)  # Checkered black
        tag = "FINISH"
    else:
        accent = (195, 115, 35)  # Racing blue (BGR)
        tag = f"GATE"

    cv2.rectangle(img, (x1, y1), (x2, y2), (248, 250, 252), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), accent, thick * 2)

    band_h = max(8, int(round(size_px * 0.24)))
    cv2.rectangle(img, (x1, y1), (x2, y1 + band_h), accent, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    tag_scale = size_px / 185.0
    (tw, th), _ = cv2.getTextSize(tag, font, tag_scale, thick)
    cv2.putText(
        img,
        tag,
        (x1 + (size_px - tw) // 2, y1 + (band_h + th) // 2),
        font,
        tag_scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA,
    )

    num_txt = f"#{gate_number}"
    num_scale = size_px / 85.0
    num_thick = max(2, int(round(dpi / 95.0)))
    (nw, nh), _ = cv2.getTextSize(num_txt, font, num_scale, num_thick)
    cv2.putText(
        img,
        num_txt,
        (x1 + (size_px - nw) // 2, y1 + band_h + int((size_px - band_h) * 0.56) + nh // 4),
        font,
        num_scale,
        (20, 24, 32),
        num_thick,
        cv2.LINE_AA,
    )

    sub_scale = size_px / 235.0
    (sw, _), _ = cv2.getTextSize(side_label, font, sub_scale, thick)
    cv2.putText(
        img,
        side_label,
        (x1 + (size_px - sw) // 2, y2 - max(4, int(round(size_px * 0.07)))),
        font,
        sub_scale,
        (95, 100, 110),
        thick,
        cv2.LINE_AA,
    )


def render_gate_cutout_sheet(spec: GateArenaSpec, dpi: int = 300) -> np.ndarray:
    """Render 1:1 A4 Landscape gate cardboard cutout template + 2 interlocking feet + scale ruler."""
    page_w_mm, page_h_mm = A4_LANDSCAPE_MM
    w_px = mm_to_px(page_w_mm, dpi)
    h_px = mm_to_px(page_h_mm, dpi)
    canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    g = spec.geometry
    a = spec.aruco
    thick = max(1, int(round(dpi / 150.0)))
    cut_thick = max(2, int(round(dpi / 110.0)))
    dash_px = max(4, mm_to_px(2.2, dpi))

    # Center the gate arch horizontally on A4 landscape; place bottom edge near y = 196 mm
    cx_mm = 0.5 * page_w_mm
    bottom_y_mm = page_h_mm - 14.0
    top_y_mm = bottom_y_mm - g.outer_height_mm
    left_x_mm = cx_mm - 0.5 * g.outer_width_mm
    right_x_mm = cx_mm + 0.5 * g.outer_width_mm
    inner_left_mm = cx_mm - 0.5 * g.inner_width_mm
    inner_right_mm = cx_mm + 0.5 * g.inner_width_mm
    inner_top_y_mm = bottom_y_mm - g.inner_height_mm
    notes_above_arch = top_y_mm >= 46.0

    def pt(x_mm: float, y_mm: float) -> tuple[int, int]:
        return (mm_to_px(x_mm, dpi), mm_to_px(y_mm, dpi))

    # Outer arch silhouette with 45-deg chamfered upper shoulders (matching reference arch design)
    ch = g.chamfer_mm
    inner_bevel = min(14.0, ch * 0.55)
    arch_poly_mm = [
        (left_x_mm, bottom_y_mm),
        (left_x_mm, top_y_mm + ch),
        (left_x_mm + ch, top_y_mm),
        (right_x_mm - ch, top_y_mm),
        (right_x_mm, top_y_mm + ch),
        (right_x_mm, bottom_y_mm),
        (inner_right_mm, bottom_y_mm),
        (inner_right_mm, inner_top_y_mm + inner_bevel),
        (inner_right_mm - inner_bevel, inner_top_y_mm),
        (inner_left_mm + inner_bevel, inner_top_y_mm),
        (inner_left_mm, inner_top_y_mm + inner_bevel),
        (inner_left_mm, bottom_y_mm),
    ]
    arch_pts = np.array([pt(x, y) for x, y in arch_poly_mm], dtype=np.int32)

    # Light tint fill so template shape pops clearly when printed, with bold black cut contour
    cv2.fillPoly(canvas, [arch_pts], (244, 248, 254))
    cv2.polylines(canvas, [arch_pts], isClosed=True, color=(15, 15, 15), thickness=cut_thick, lineType=cv2.LINE_AA)

    # Interlocking vertical base slots at the bottom center of each pillar
    half_slot = 0.5 * g.material_thickness_mm
    for pillar_x_mm in (cx_mm - g.pillar_center_x_mm, cx_mm + g.pillar_center_x_mm):
        sx1, sy1 = pt(pillar_x_mm - half_slot, bottom_y_mm - g.foot_slot_depth_mm)
        sx2, sy2 = pt(pillar_x_mm + half_slot, bottom_y_mm)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (255, 255, 255), -1)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (20, 20, 190), thick)

    # Marker alignment guides on Left Pillar, Right Pillar, and Top Lintel
    pillar_outer = a.pillar_marker_size_mm + 2.0 * a.quiet_zone_mm
    lintel_outer = a.lintel_marker_size_mm + 2.0 * a.quiet_zone_mm

    marker_guides = [
        ("LEFT PILLAR", cx_mm - g.pillar_center_x_mm, bottom_y_mm - a.pillar_marker_center_z_mm, pillar_outer, a.pillar_marker_size_mm),
        ("RIGHT PILLAR", cx_mm + g.pillar_center_x_mm, bottom_y_mm - a.pillar_marker_center_z_mm, pillar_outer, a.pillar_marker_size_mm),
        ("TOP LINTEL", cx_mm, bottom_y_mm - g.lintel_center_z_mm, lintel_outer, a.lintel_marker_size_mm),
    ]
    for lbl, mx_mm, my_mm, outer_mm, inner_mm in marker_guides:
        ox1, oy1 = pt(mx_mm - 0.5 * outer_mm, my_mm - 0.5 * outer_mm)
        ox2, oy2 = pt(mx_mm + 0.5 * outer_mm, my_mm + 0.5 * outer_mm)
        ix1, iy1 = pt(mx_mm - 0.5 * inner_mm, my_mm - 0.5 * inner_mm)
        ix2, iy2 = pt(mx_mm + 0.5 * inner_mm, my_mm + 0.5 * inner_mm)
        _draw_dashed_rect(canvas, ox1, oy1, ox2, oy2, (90, 130, 195), thick, dash_px)
        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (170, 185, 205), thick)
        fs = dpi / 700.0
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        cv2.putText(
            canvas,
            lbl,
            (mm_to_px(mx_mm, dpi) - tw // 2, mm_to_px(my_mm, dpi) + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            (70, 95, 135),
            thick,
            cv2.LINE_AA,
        )

    # Number badge alignment guides flanking the top lintel marker
    for side_sign, b_lbl in ((-1.0, "#N"), (1.0, "#N")):
        bx_mm = cx_mm + side_sign * 52.0
        by_mm = bottom_y_mm - g.lintel_center_z_mm
        bsz = 30.0
        bx1, by1 = pt(bx_mm - 0.5 * bsz, by_mm - 0.5 * bsz)
        bx2, by2 = pt(bx_mm + 0.5 * bsz, by_mm + 0.5 * bsz)
        _draw_dashed_rect(canvas, bx1, by1, bx2, by2, (150, 150, 150), thick, dash_px)
        fs = dpi / 600.0
        (tw, th), _ = cv2.getTextSize(b_lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        cv2.putText(
            canvas,
            b_lbl,
            (mm_to_px(bx_mm, dpi) - tw // 2, mm_to_px(by_mm, dpi) + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            (130, 130, 130),
            thick,
            cv2.LINE_AA,
        )

    # Two interlocking slot-fit stabilizer base feet inside the arch opening (zero wasted paper!)
    foot_y_top_mm = (inner_top_y_mm + 16.0) if notes_above_arch else (inner_top_y_mm + 52.0)
    foot_y_bot_mm = foot_y_top_mm + g.foot_height_mm
    foot_gap_mm = min(18.0, max(8.0, g.inner_width_mm - 2.0 * g.foot_width_mm - 16.0))
    for idx, f_sign in enumerate((-1.0, 1.0), start=1):
        fcx_mm = cx_mm + f_sign * (0.5 * g.foot_width_mm + 0.5 * foot_gap_mm)
        fx1_mm = fcx_mm - 0.5 * g.foot_width_mm
        fx2_mm = fcx_mm + 0.5 * g.foot_width_mm
        bevel = 7.0
        foot_poly_mm = [
            (fx1_mm, foot_y_bot_mm),
            (fx1_mm, foot_y_top_mm + bevel),
            (fx1_mm + bevel, foot_y_top_mm),
            (fcx_mm - half_slot, foot_y_top_mm),
            (fcx_mm - half_slot, foot_y_top_mm + g.foot_slot_depth_mm),
            (fcx_mm + half_slot, foot_y_top_mm + g.foot_slot_depth_mm),
            (fcx_mm + half_slot, foot_y_top_mm),
            (fx2_mm - bevel, foot_y_top_mm),
            (fx2_mm, foot_y_top_mm + bevel),
            (fx2_mm, foot_y_bot_mm),
        ]
        f_pts = np.array([pt(x, y) for x, y in foot_poly_mm], dtype=np.int32)
        cv2.fillPoly(canvas, [f_pts], (244, 248, 254))
        cv2.polylines(canvas, [f_pts], isClosed=True, color=(15, 15, 15), thickness=cut_thick, lineType=cv2.LINE_AA)
        flbl = f"FOOT {idx} ({g.foot_width_mm:.0f}x{g.foot_height_mm:.0f}mm)"
        fs = dpi / 680.0
        (tw, _), _ = cv2.getTextSize(flbl, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        cv2.putText(
            canvas,
            flbl,
            (mm_to_px(fcx_mm, dpi) - tw // 2, mm_to_px(foot_y_bot_mm - 4.5, dpi)),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            (50, 65, 90),
            thick,
            cv2.LINE_AA,
        )

    # Title & specs: place cleanly above the arch when vertical margin allows (e.g. compact 170x100 mm gates),
    # otherwise fall back to the upper arch window for taller gates.
    title_fs = dpi / 420.0
    body_fs = dpi / 600.0
    if notes_above_arch:
        info_x_mm = max(14.0, left_x_mm)
        title_y_mm = 19.0
        notes_start_y_mm = 26.0
        line_step_mm = 6.0
    else:
        info_x_mm = inner_left_mm + 16.0
        title_y_mm = inner_top_y_mm + 16.0
        notes_start_y_mm = inner_top_y_mm + 24.5
        line_step_mm = 6.5

    cv2.putText(
        canvas,
        "1:1 RACING GATE CUTOUT TEMPLATE (CUT 10x)",
        pt(info_x_mm, title_y_mm),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_fs,
        (20, 24, 34),
        cut_thick,
        cv2.LINE_AA,
    )
    notes = [
        f"Opening: {g.inner_width_mm:.0f} x {g.inner_height_mm:.0f} mm  |  Outer: {g.outer_width_mm:.0f} x {g.outer_height_mm:.0f} mm  |  Slot: {g.material_thickness_mm:.1f} mm",
        f"Material: 3 mm foamboard / thick cardboard / doubled 300g Bristol card",
        f"ArUco ({a.dictionary_name}): Pillars {a.pillar_marker_size_mm:.0f}mm (z={a.pillar_marker_center_z_mm:.0f}mm) | Lintel {a.lintel_marker_size_mm:.0f}mm",
        "Glue FRONT markers (L/TOP/R) on one face & BACK pillar markers (L/R) on the opposite face.",
    ]
    for i, line in enumerate(notes):
        cv2.putText(
            canvas,
            line,
            pt(info_x_mm, notes_start_y_mm + i * line_step_mm),
            cv2.FONT_HERSHEY_SIMPLEX,
            body_fs,
            (55, 60, 70),
            thick,
            cv2.LINE_AA,
        )

    # 100 mm calibration ruler centered below the feet inside the arch opening
    ruler_y_mm = bottom_y_mm - 18.0 if notes_above_arch else bottom_y_mm - 16.0
    _draw_calibration_ruler(canvas, cx_mm - 50.0, ruler_y_mm, dpi)

    # Top header margin note
    cv2.putText(
        canvas,
        "Autonomous Race Phase 2 (M7)  |  A4 Landscape 1:1 Cutout Template  |  Do NOT scale on print",
        pt(12.0, 9.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        dpi / 620.0,
        (80, 85, 95),
        max(1, int(round(dpi / 220.0))),
        cv2.LINE_AA,
    )
    return canvas


def _draw_sticker_with_crop_and_label(
    canvas: np.ndarray,
    placement: GateMarkerPlacement,
    aruco_std: ArucoStandard,
    x_mm: float,
    y_mm: float,
    dpi: int,
    label: str,
) -> None:
    """Blit one 1:1 physical-scale ArUco marker with white quiet zone, outer crop outline, and label below."""
    sz_px = mm_to_px(placement.size_mm, dpi)
    qz_px = mm_to_px(placement.quiet_zone_mm, dpi)
    patch = render_aruco_marker_patch(placement.marker_id, aruco_std, sz_px, qz_px)
    ph, pw = patch.shape[:2]

    x1 = mm_to_px(x_mm, dpi)
    y1 = mm_to_px(y_mm, dpi)
    canvas[y1 : y1 + ph, x1 : x1 + pw] = patch

    # Subtle outer cut box strictly at the outer edge of the quiet zone (never inside quiet zone)
    thick = max(1, int(round(dpi / 220.0)))
    _draw_dashed_rect(canvas, x1, y1, x1 + pw - 1, y1 + ph - 1, (165, 170, 180), thick, max(3, mm_to_px(1.5, dpi)))

    # Label cleanly beneath the sticker cut box
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = dpi / 760.0
    (tw, _), _ = cv2.getTextSize(label, font, fs, thick)
    lbl_x = x1 + (pw - tw) // 2
    lbl_y = y1 + ph + mm_to_px(4.2, dpi)
    cv2.putText(canvas, label, (lbl_x, lbl_y), font, fs, (55, 60, 72), thick, cv2.LINE_AA)


def render_gate_markers_sheet(
    spec: GateArenaSpec,
    gates: tuple[GateDefinition, ...],
    sheet_index: int,
    total_sheets: int,
    dpi: int = 300,
) -> np.ndarray:
    """Render 1:1 A4 Portrait sticker sheet holding up to 2 complete gates (front + back + badges)."""
    if not (1 <= len(gates) <= 2):
        raise ValueError(f"Each marker sheet holds 1 or 2 gates, got {len(gates)}.")

    page_w_mm, page_h_mm = A4_PORTRAIT_MM
    w_px = mm_to_px(page_w_mm, dpi)
    h_px = mm_to_px(page_h_mm, dpi)
    canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    thick = max(1, int(round(dpi / 150.0)))
    bold = max(2, int(round(dpi / 110.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    gate_nums = ", ".join(f"#{g.gate_number}" for g in gates)
    cv2.putText(
        canvas,
        f"Autonomous Race Phase 2 (M7)  |  ArUco Stickers ({spec.aruco.dictionary_name})  |  Gates {gate_nums}  ({sheet_index}/{total_sheets})",
        (mm_to_px(12.0, dpi), mm_to_px(12.5, dpi)),
        font,
        dpi / 640.0,
        (45, 50, 62),
        thick,
        cv2.LINE_AA,
    )

    block_top_mm = 18.0
    block_h_mm = 124.0
    block_gap_mm = 7.0
    margin_x_mm = 12.0
    block_w_mm = page_w_mm - 2.0 * margin_x_mm

    for idx, gate in enumerate(gates):
        by_mm = block_top_mm + idx * (block_h_mm + block_gap_mm)
        bx1 = mm_to_px(margin_x_mm, dpi)
        by1 = mm_to_px(by_mm, dpi)
        bx2 = mm_to_px(margin_x_mm + block_w_mm, dpi)
        by2 = mm_to_px(by_mm + block_h_mm, dpi)

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (185, 192, 204), thick)

        # Gate section header strip
        hdr_h_mm = 9.5
        hdr_y2 = mm_to_px(by_mm + hdr_h_mm, dpi)
        if gate.role == "start":
            hdr_col = (40, 130, 50)
            role_txt = "START GATE (Phone Traffic Light)"
        elif gate.role == "finish":
            hdr_col = (30, 34, 42)
            role_txt = "FINISH GATE (Checkered Flags)"
        else:
            hdr_col = (150, 88, 28)
            role_txt = "CHECKPOINT GATE"
        cv2.rectangle(canvas, (bx1, by1), (bx2, hdr_y2), hdr_col, -1)

        id_min = min(m.marker_id for m in gate.markers)
        id_max = max(m.marker_id for m in gate.markers)
        hdr_txt = f"GATE #{gate.gate_number:02d}  -  {role_txt}   |   ArUco IDs {id_min}..{id_max}"
        cv2.putText(
            canvas,
            hdr_txt,
            (mm_to_px(margin_x_mm + 4.0, dpi), mm_to_px(by_mm + 6.7, dpi)),
            font,
            dpi / 540.0,
            (255, 255, 255),
            bold,
            cv2.LINE_AA,
        )

        # Two rows inside each gate box: FRONT side (3 markers) and BACK side (2 pillar markers)
        row_specs = (
            ("front", "FRONT SIDE - 3 markers (facing approaching car)", by_mm + 16.5),
            ("back", "BACK SIDE - 2 pillar markers (facing behind gate; -X is viewer right)", by_mm + 70.5),
        )
        col_x_mm = (margin_x_mm + 6.0, margin_x_mm + 48.0, margin_x_mm + 94.0, margin_x_mm + 138.0)

        for side, side_desc, row_y_mm in row_specs:
            cv2.putText(
                canvas,
                side_desc,
                (mm_to_px(margin_x_mm + 6.0, dpi), mm_to_px(row_y_mm - 2.0, dpi)),
                font,
                dpi / 680.0,
                (60, 68, 82),
                thick,
                cv2.LINE_AA,
            )

            m_left = gate.marker_at(side, "left_pillar")
            m_right = gate.marker_at(side, "right_pillar")
            lintel_outer_mm = spec.aruco.lintel_marker_size_mm + 2.0 * spec.aruco.quiet_zone_mm

            # Vertically center 34mm pillar stickers against 38mm lintel height
            pillar_y_offset = 0.5 * (lintel_outer_mm - m_left.sticker_outer_size_mm)

            _draw_sticker_with_crop_and_label(
                canvas,
                m_left,
                spec.aruco,
                col_x_mm[0],
                row_y_mm + pillar_y_offset,
                dpi,
                f"G{gate.gate_number:02d} {side[0].upper()}-LEFT | ID:{m_left.marker_id}",
            )
            if side == "front":
                m_top = gate.marker_at(side, "top_lintel")
                _draw_sticker_with_crop_and_label(
                    canvas,
                    m_top,
                    spec.aruco,
                    col_x_mm[1],
                    row_y_mm,
                    dpi,
                    f"G{gate.gate_number:02d} {side[0].upper()}-TOP | ID:{m_top.marker_id}",
                )
            else:
                # Subtle guide box noting back lintel is intentionally omitted
                nx1 = mm_to_px(col_x_mm[1], dpi)
                ny1 = mm_to_px(row_y_mm + pillar_y_offset, dpi)
                nsz = mm_to_px(m_left.sticker_outer_size_mm, dpi)
                _draw_dashed_rect(canvas, nx1, ny1, nx1 + nsz, ny1 + nsz, (210, 214, 222), thick, max(3, mm_to_px(1.8, dpi)))
                note_lines = ("NO BACK", "LINTEL", "(2 pillars)")
                for li, ntxt in enumerate(note_lines):
                    nfs = dpi / 740.0
                    (ntw, _), _ = cv2.getTextSize(ntxt, font, nfs, thick)
                    cv2.putText(
                        canvas,
                        ntxt,
                        (nx1 + (nsz - ntw) // 2, ny1 + mm_to_px(11.5 + li * 6.0, dpi)),
                        font,
                        nfs,
                        (145, 150, 160),
                        thick,
                        cv2.LINE_AA,
                    )

            _draw_sticker_with_crop_and_label(
                canvas,
                m_right,
                spec.aruco,
                col_x_mm[2],
                row_y_mm + pillar_y_offset,
                dpi,
                f"G{gate.gate_number:02d} {side[0].upper()}-RIGHT | ID:{m_right.marker_id}",
            )

            badge_mm = 30.0
            badge_y_offset = 0.5 * (lintel_outer_mm - badge_mm)
            _draw_gate_badge(
                canvas,
                mm_to_px(col_x_mm[3], dpi),
                mm_to_px(row_y_mm + badge_y_offset, dpi),
                mm_to_px(badge_mm, dpi),
                gate.gate_number,
                gate.role,
                side.upper(),
                dpi,
            )

    _draw_calibration_ruler(canvas, 0.5 * page_w_mm - 50.0, page_h_mm - 12.0, dpi)
    return canvas


def _draw_checkered_flag(
    canvas: np.ndarray,
    x_mm: float,
    y_mm: float,
    width_mm: float,
    height_mm: float,
    cols: int,
    rows: int,
    tab_side: str,
    dpi: int,
    label: str,
) -> None:
    """Draw a 1:1 printable black-and-white checkered finish flag with a glue tab."""
    tab_mm = 14.0
    thick = max(1, int(round(dpi / 150.0)))
    dash_px = max(3, mm_to_px(1.8, dpi))

    if tab_side == "left":
        tab_x_mm = x_mm
        flag_x_mm = x_mm + tab_mm
    else:
        flag_x_mm = x_mm
        tab_x_mm = x_mm + width_mm

    # Glue tab
    tx1, ty1 = mm_to_px(tab_x_mm, dpi), mm_to_px(y_mm, dpi)
    tx2, ty2 = mm_to_px(tab_x_mm + tab_mm, dpi), mm_to_px(y_mm + height_mm, dpi)
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (242, 244, 248), -1)
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (90, 95, 105), thick)
    cv2.putText(
        canvas,
        "GLUE",
        (tx1 + mm_to_px(1.5, dpi), ty1 + mm_to_px(0.5 * height_mm + 1.5, dpi)),
        cv2.FONT_HERSHEY_SIMPLEX,
        dpi / 750.0,
        (95, 100, 110),
        thick,
        cv2.LINE_AA,
    )

    # Fold dashed line between tab and flag
    fold_x = mm_to_px(flag_x_mm if tab_side == "left" else tab_x_mm, dpi)
    for y in range(ty1, ty2, dash_px * 2):
        cv2.line(canvas, (fold_x, y), (fold_x, min(ty2, y + dash_px)), (40, 90, 190), thick)

    # Checkered grid
    cell_w = width_mm / float(cols)
    cell_h = height_mm / float(rows)
    for r in range(rows):
        for c in range(cols):
            cx1 = mm_to_px(flag_x_mm + c * cell_w, dpi)
            cy1 = mm_to_px(y_mm + r * cell_h, dpi)
            cx2 = mm_to_px(flag_x_mm + (c + 1) * cell_w, dpi)
            cy2 = mm_to_px(y_mm + (r + 1) * cell_h, dpi)
            col = (15, 15, 15) if ((r + c) % 2 == 0) else (255, 255, 255)
            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), col, -1)

    fx1, fy1 = mm_to_px(flag_x_mm, dpi), mm_to_px(y_mm, dpi)
    fx2, fy2 = mm_to_px(flag_x_mm + width_mm, dpi), mm_to_px(y_mm + height_mm, dpi)
    cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (15, 15, 15), thick * 2)

    cv2.putText(
        canvas,
        label,
        (mm_to_px(x_mm, dpi), mm_to_px(y_mm + height_mm + 5.0, dpi)),
        cv2.FONT_HERSHEY_SIMPLEX,
        dpi / 680.0,
        (60, 65, 75),
        thick,
        cv2.LINE_AA,
    )


def render_special_extras_sheet(spec: GateArenaSpec, dpi: int = 300) -> np.ndarray:
    """Render 1:1 A4 Portrait sheet with Gate 10 finish flags, Gate 1 traffic-light marker, and rival markers."""
    page_w_mm, page_h_mm = A4_PORTRAIT_MM
    w_px = mm_to_px(page_w_mm, dpi)
    h_px = mm_to_px(page_h_mm, dpi)
    canvas = np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    thick = max(1, int(round(dpi / 150.0)))
    bold = max(2, int(round(dpi / 110.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    a = spec.aruco

    cv2.putText(
        canvas,
        "Autonomous Race Phase 2 (M7)  |  Special Gate Extras (Finish Flags + Traffic Light + Rival Cars)",
        (mm_to_px(12.0, dpi), mm_to_px(14.0, dpi)),
        font,
        dpi / 580.0,
        (30, 35, 45),
        bold,
        cv2.LINE_AA,
    )

    # Section 1: Gate 10 Checkered Finish Flags (2 pairs = double-sided left & right flags)
    cv2.putText(
        canvas,
        f"1. GATE #{spec.finish_gate_number} (FINISH) - Checkered Flags (glue back-to-back onto Gate #{spec.finish_gate_number} upper corners)",
        (mm_to_px(14.0, dpi), mm_to_px(26.0, dpi)),
        font,
        dpi / 600.0,
        (25, 25, 30),
        bold,
        cv2.LINE_AA,
    )
    fw = spec.finish_flag_width_mm
    fh = spec.finish_flag_height_mm
    _draw_checkered_flag(canvas, 18.0, 32.0, fw, fh, spec.finish_flag_cols, spec.finish_flag_rows, "left", dpi, "FINISH FLAG - LEFT (Front)")
    _draw_checkered_flag(canvas, 114.0, 32.0, fw, fh, spec.finish_flag_cols, spec.finish_flag_rows, "right", dpi, "FINISH FLAG - RIGHT (Front)")
    _draw_checkered_flag(canvas, 18.0, 78.0, fw, fh, spec.finish_flag_cols, spec.finish_flag_rows, "right", dpi, "FINISH FLAG - LEFT (Back)")
    _draw_checkered_flag(canvas, 114.0, 78.0, fw, fh, spec.finish_flag_cols, spec.finish_flag_rows, "left", dpi, "FINISH FLAG - RIGHT (Back)")

    # Section 2: Reserved Utility ArUco Markers (Traffic Light Anchor + Phase 2B Rival Cars)
    sec2_y = 132.0
    cv2.line(canvas, (mm_to_px(14.0, dpi), mm_to_px(sec2_y - 6.0, dpi)), (mm_to_px(page_w_mm - 14.0, dpi), mm_to_px(sec2_y - 6.0, dpi)), (200, 205, 212), thick)
    cv2.putText(
        canvas,
        f"2. GATE #{spec.start_gate_number} TRAFFIC LIGHT ANCHOR & PHASE 2B RIVAL CAR MARKERS ({a.dictionary_name})",
        (mm_to_px(14.0, dpi), mm_to_px(sec2_y + 2.0, dpi)),
        font,
        dpi / 600.0,
        (25, 25, 30),
        bold,
        cv2.LINE_AA,
    )

    utility_items = [
        (a.traffic_light_anchor_id, a.lintel_marker_size_mm, 18.0, f"TRAFFIC LIGHT | ID:{a.traffic_light_anchor_id}"),
        (a.rival_car_1_id, a.pillar_marker_size_mm, 78.0, f"RIVAL CAR 1 | ID:{a.rival_car_1_id}"),
        (a.rival_car_2_id, a.pillar_marker_size_mm, 134.0, f"RIVAL CAR 2 | ID:{a.rival_car_2_id}"),
    ]
    for uid, umm, ux_mm, ulbl in utility_items:
        dummy = GateMarkerPlacement(
            marker_id=uid,
            gate_number=0,
            side="front",
            position="top_lintel",
            size_mm=umm,
            quiet_zone_mm=a.quiet_zone_mm,
            center_x_mm=0.0,
            center_y_mm=0.0,
            center_z_mm=0.0,
            normal_xyz=(0.0, -1.0, 0.0),
        )
        _draw_sticker_with_crop_and_label(canvas, dummy, a, ux_mm, sec2_y + 10.0, dpi, ulbl)

    # Section 3: Concise Physical Assembly & Arena Setup Guide
    sec3_y = 198.0
    cv2.line(canvas, (mm_to_px(14.0, dpi), mm_to_px(sec3_y - 6.0, dpi)), (mm_to_px(page_w_mm - 14.0, dpi), mm_to_px(sec3_y - 6.0, dpi)), (200, 205, 212), thick)
    cv2.putText(
        canvas,
        "3. PHYSICAL BUILD & ARENA CHECKLIST (2.0 x 2.0 m)",
        (mm_to_px(14.0, dpi), mm_to_px(sec3_y + 2.0, dpi)),
        font,
        dpi / 580.0,
        (25, 25, 30),
        bold,
        cv2.LINE_AA,
    )
    g = spec.geometry
    checklist = [
        "1. Print ALL pages at 100% / Actual Size (disable Fit-to-Page) and check the 100 mm ruler.",
        f"2. Trace Sheet 1 onto 3 mm foamboard or doubled 300g cardboard -> cut 10 arches + 20 slot-fit feet.",
        f"3. Cut {g.material_thickness_mm:.1f} mm interlocking slots on pillar bottoms and foot tops; slide feet into pillars.",
        "4. Cut ArUco stickers along the outer dashed crop line - ALWAYS keep the 4 mm white border intact!",
        "5. Glue FRONT stickers (L/TOP/R) on one arch face and BACK pillar stickers (L/R) on the opposite face.",
        f"6. Gate #{spec.start_gate_number} (START): place smartphone (/traffic-light) beside Gate #{spec.start_gate_number} with Anchor ID:{a.traffic_light_anchor_id}.",
        f"7. Gate #{spec.finish_gate_number} (FINISH): glue checkered flags back-to-back on the upper chamfered shoulders.",
        f"8. Arrange Gates #1..#{spec.gate_count} in the 2x2 m arena ({spec.min_gate_spacing_m:.2f}-{spec.max_gate_spacing_m:.2f} m apart) with line-of-sight to next gate.",
    ]
    for i, line in enumerate(checklist):
        cv2.putText(
            canvas,
            line,
            (mm_to_px(16.0, dpi), mm_to_px(sec3_y + 11.0 + i * 7.8, dpi)),
            font,
            dpi / 660.0,
            (45, 50, 62),
            thick,
            cv2.LINE_AA,
        )

    _draw_calibration_ruler(canvas, 0.5 * page_w_mm - 50.0, page_h_mm - 12.0, dpi)
    return canvas


def generate_print_pack(
    spec: GateArenaSpec,
    output_dir: str | Path,
    *,
    dpi: int = 300,
    build_pdf: bool = True,
) -> dict[str, Path | list[Path]]:
    """Generate all 1:1 A4 printable PNG sheets and combined multi-page PDF."""
    if dpi < 72 or dpi > 600:
        raise ValueError(f"dpi must be in [72, 600], got {dpi}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages_bgr: list[tuple[str, np.ndarray]] = []

    # Page 1: 1:1 Cutout template
    pages_bgr.append(("01_gate_cutout_template_A4_landscape.png", render_gate_cutout_sheet(spec, dpi=dpi)))

    # Pages 2..N: Gate marker sheets (2 gates per sheet)
    all_gates = spec.build_gates()
    chunks = [all_gates[i : i + 2] for i in range(0, len(all_gates), 2)]
    for idx, chunk in enumerate(chunks, start=1):
        g_start = chunk[0].gate_number
        g_end = chunk[-1].gate_number
        fname = f"{idx + 1:02d}_aruco_gates_{g_start:02d}_to_{g_end:02d}_A4_portrait.png"
        pages_bgr.append((fname, render_gate_markers_sheet(spec, chunk, idx, len(chunks), dpi=dpi)))

    # Final page: Special extras (Finish flags + Traffic light anchor + Rival cars + checklist)
    extras_idx = len(chunks) + 2
    pages_bgr.append((f"{extras_idx:02d}_special_gate_extras_A4_portrait.png", render_special_extras_sheet(spec, dpi=dpi)))

    png_paths: list[Path] = []
    pil_pages: list[Image.Image] = []
    for fname, bgr in pages_bgr:
        png_path = out_dir / fname
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.save(png_path, format="PNG", dpi=(dpi, dpi))
        png_paths.append(png_path)
        pil_pages.append(pil_img)

    pdf_path: Path | None = None
    if build_pdf and pil_pages:
        pdf_path = out_dir / "gate_print_pack_A4.pdf"
        pil_pages[0].save(
            pdf_path,
            format="PDF",
            resolution=float(dpi),
            save_all=True,
            append_images=pil_pages[1:],
        )

    result: dict[str, Path | list[Path]] = {"png_files": png_paths}
    if pdf_path is not None:
        result["pdf_file"] = pdf_path
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 1:1 physical-scale A4 printable ArUco markers and cardboard gate cutout templates."
    )
    parser.add_argument(
        "--spec",
        default=str(DEFAULT_GATE_SPEC_PATH),
        help="Path to gate_spec.yaml (default: configs/gate_spec.yaml).",
    )
    parser.add_argument(
        "--output",
        default="data/gates_printable",
        help="Directory to write A4 PNG sheets and gate_print_pack_A4.pdf.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Print resolution in DPI (150 for quick draft, 300 for sharp final print).",
    )
    parser.add_argument(
        "--slot-mm",
        type=float,
        default=None,
        help="Override cardboard/foamboard slot width in mm (e.g. 1.5 for Bristol, 3.0 for foamboard).",
    )
    parser.add_argument("--no-pdf", action="store_true", help="Write PNG sheets only without combined PDF.")
    args = parser.parse_args()

    spec_path = Path(args.spec)
    spec = load_gate_spec(spec_path) if spec_path.exists() else GateArenaSpec()
    if args.slot_mm is not None:
        spec = replace(spec, geometry=replace(spec.geometry, material_thickness_mm=float(args.slot_mm)))

    outputs = generate_print_pack(spec, args.output, dpi=args.dpi, build_pdf=not args.no_pdf)
    pngs = outputs["png_files"]
    assert isinstance(pngs, list)
    print(f"Generated {len(pngs)} A4 sheets at {args.dpi} DPI in {Path(args.output).resolve()}:")
    for p in pngs:
        print(f"  - {p.name}")
    if "pdf_file" in outputs:
        print(f"Combined multi-page PDF: {outputs['pdf_file']}")


if __name__ == "__main__":
    main()
