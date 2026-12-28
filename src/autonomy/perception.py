"""Surface-agnostic contrast-based lane perception (dashed centerline + solid left/right borders).

Extracts local horizontal contrast chains bottom-up, classifies dashed vs. solid lines directly
from pixel-level gap/fill signatures, and fuses centerline + left/right borders cleanly across
dark printed mats and light pink/white drawn boards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.core.interfaces import Perception
from src.core.models import Frame, LaneState


@dataclass(frozen=True)
class PerceptionConfig:
    """Tunable parameters for surface-agnostic contrast lane detection."""

    proc_width: int = 320
    roi_top_ratio: float = 0.56
    roi_bottom_ratio: float = 0.98
    num_strips: int = 16
    strip_half_height: int = 2
    bg_blur_kernel_x: int = 33
    min_frame_brightness: float = 12.0
    min_frame_std: float = 3.0
    polarity_dark_thresh: float = 66.0
    polarity_light_thresh: float = 78.0
    bright_line_min_contrast: float = 17.0
    dark_line_min_contrast: float = 14.0
    max_white_saturation: float = 105.0  # Rejects yellow strips, red curbs & green grass on dark_mat
    min_valid_points: int = 3
    lookahead_row_ratio: float = 0.34  # Inside ROI (0 = top/horizon, 1 = bottom/bumper)
    near_row_ratio: float = 0.85


@dataclass
class _LineChain:
    """Candidate lane line built bottom-up from horizontal contrast peaks."""

    points: list[tuple[float, float, float]] = field(default_factory=list)  # (x, y_roi, strength)
    last_strip: int = 0
    slope_dx_dy: float = 0.0
    fill_ratio: float = 0.0
    num_gaps: int = 0
    is_dashed: bool = False
    is_solid: bool = False
    is_curb_like: bool = False
    _cache_len: int = field(default=-1, init=False, repr=False, compare=False)
    _ys_sorted: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _xs_sorted: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _lo_slope: float = field(default=0.0, init=False, repr=False, compare=False)
    _hi_slope: float = field(default=0.0, init=False, repr=False, compare=False)

    def _ensure_sorted_cache(self) -> tuple[np.ndarray, np.ndarray]:
        """Lazily build and cache ascending-y arrays and clamped endpoint slopes."""
        n = len(self.points)
        if self._cache_len != n or self._ys_sorted is None or self._xs_sorted is None:
            pts = self.points
            if n == 1:
                ys_s = np.array([pts[0][1]], dtype=np.float64)
                xs_s = np.array([pts[0][0]], dtype=np.float64)
                self._lo_slope = 0.0
                self._hi_slope = 0.0
            else:
                # Points are built bottom-to-top (decreasing y); reverse in O(n) if already monotonic, else sort.
                is_desc = all(pts[i][1] >= pts[i + 1][1] for i in range(n - 1))
                if is_desc:
                    ordered = pts[::-1]
                elif all(pts[i][1] <= pts[i + 1][1] for i in range(n - 1)):
                    ordered = pts
                else:
                    ordered = sorted(pts, key=lambda p: p[1])
                ys_s = np.fromiter((p[1] for p in ordered), dtype=np.float64, count=n)
                xs_s = np.fromiter((p[0] for p in ordered), dtype=np.float64, count=n)
                i_lo = min(2, n - 1)
                dy_lo = max(1.0, float(ys_s[i_lo] - ys_s[0]))
                lo_s = float(xs_s[i_lo] - xs_s[0]) / dy_lo
                self._lo_slope = -3.5 if lo_s < -3.5 else (3.5 if lo_s > 3.5 else lo_s)
                i_hi = max(0, n - 3)
                dy_hi = max(1.0, float(ys_s[-1] - ys_s[i_hi]))
                hi_s = float(xs_s[-1] - xs_s[i_hi]) / dy_hi
                self._hi_slope = -3.5 if hi_s < -3.5 else (3.5 if hi_s > 3.5 else hi_s)
            self._ys_sorted = ys_s
            self._xs_sorted = xs_s
            self._cache_len = n
        return self._ys_sorted, self._xs_sorted

    def x_at_y(self, y: float) -> float:
        """Linearly interpolate/extrapolate chain x at ROI row y."""
        ys_s, xs_s = self._ensure_sorted_cache()
        if len(xs_s) == 1:
            return float(xs_s[0])
        y0 = float(ys_s[0])
        if y <= y0:
            return float(xs_s[0]) + self._lo_slope * (y - y0)
        y1 = float(ys_s[-1])
        if y >= y1:
            return float(xs_s[-1]) + self._hi_slope * (y - y1)
        return float(np.interp(y, ys_s, xs_s))

    def xs_at_ys(self, ys_query: np.ndarray) -> np.ndarray:
        """Vectorized linear interpolation/extrapolation for an array of ROI rows."""
        ys_s, xs_s = self._ensure_sorted_cache()
        if len(xs_s) == 1:
            return np.full(ys_query.shape, float(xs_s[0]), dtype=np.float64)
        out = np.interp(ys_query, ys_s, xs_s)
        y0 = ys_s[0]
        below = ys_query < y0
        if np.any(below):
            out[below] = xs_s[0] + self._lo_slope * (ys_query[below] - y0)
        y1 = ys_s[-1]
        above = ys_query > y1
        if np.any(above):
            out[above] = xs_s[-1] + self._hi_slope * (ys_query[above] - y1)
        return out

    @property
    def y_bottom(self) -> float:
        return self.points[0][1]

    @property
    def y_top(self) -> float:
        return self.points[-1][1]

    @property
    def y_span(self) -> float:
        return self.y_bottom - self.y_top


def _extract_1d_peaks(
    profile: np.ndarray,
    threshold: float,
    min_merge_dist: int = 6,
    xs_grid: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Return [(x_centroid, peak_strength), ...] for above-threshold 1D segments."""
    above = profile > threshold
    if not above.any():
        return []

    n = len(profile)
    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = above
    edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
    xs_all = xs_grid if xs_grid is not None else np.arange(n, dtype=np.float32)

    raw_peaks: list[tuple[float, float]] = []
    for start, end in edges:
        seg = profile[start:end]
        w_sum = float(seg.sum())
        if w_sum <= 1e-6:
            continue
        cx = float(np.dot(xs_all[start:end], seg) / w_sum)
        strength = float(seg.max())
        raw_peaks.append((cx, strength))

    if len(raw_peaks) <= 1:
        return raw_peaks
    merged: list[tuple[float, float]] = [raw_peaks[0]]
    for x, st in raw_peaks[1:]:
        px, pst = merged[-1]
        if abs(x - px) < min_merge_dist:
            tot = st + pst
            merged[-1] = ((x * st + px * pst) / tot, max(st, pst))
        else:
            merged.append((x, st))
    return merged


class ContrastLanePerception(Perception):
    """Detects dashed centerline and solid left/right borders via surface-agnostic local contrast."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        self.config = config or PerceptionConfig()
        self._polarity: str | None = None  # "bright_on_dark" or "dark_on_light"
        self._prev_bottom_cx: float | None = None
        self._prev_lateral_offset: float | None = None
        self._prev_lookahead_offset: float | None = None
        self._invalid_streak: int = 0
        self._width_scale: float = 1.0

    def reset(self) -> None:
        """Reset temporal tracking state between separate runs or videos."""
        self._polarity = None
        self._prev_bottom_cx = None
        self._prev_lateral_offset = None
        self._prev_lookahead_offset = None
        self._invalid_streak = 0
        self._width_scale = 1.0

    def _expected_half_width(self, y_rel: float, width: int) -> float:
        """Perspective-scaled half lane width at normalized ROI row y_rel in [0, 1]."""
        return width * (0.065 + 0.385 * y_rel) * self._width_scale

    def _detect_polarity(self, gray_roi: np.ndarray) -> str:
        """Infer bright-on-dark vs. dark-on-light contrast polarity with temporal hysteresis."""
        rh, rw = gray_roi.shape
        core = gray_roi[int(rh * 0.45) : int(rh * 0.95), int(rw * 0.22) : int(rw * 0.78)]
        med = float(np.median(core))
        if self._polarity is None:
            self._polarity = "bright_on_dark" if med < 72.0 else "dark_on_light"
        elif self._polarity == "bright_on_dark" and med > self.config.polarity_light_thresh:
            self._polarity = "dark_on_light"
        elif self._polarity == "dark_on_light" and med < self.config.polarity_dark_thresh:
            self._polarity = "bright_on_dark"
        return self._polarity

    def _compute_contrast_map(
        self,
        bgr_roi: np.ndarray,
        gray_roi: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        """Compute non-negative 2D local contrast map highlighting both vertical AND horizontal corner lines."""
        polarity = self._detect_polarity(gray_roi)
        kx = self.config.bg_blur_kernel_x | 1
        ky = 15  # 2D kernel preserves horizontal 90-degree corner dashes and borders!
        gray_f = gray_roi.astype(np.float32)
        bg = cv2.GaussianBlur(gray_f, (kx, ky), 0)

        sat_roi: np.ndarray | None = None
        if polarity == "bright_on_dark":
            resp = np.maximum(0.0, gray_f - bg)
            hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
            sat_roi = hsv[:, :, 1].astype(np.float32)
            neutral_w = np.clip((self.config.max_white_saturation - sat_roi) / 40.0, 0.0, 1.0)
            resp *= neutral_w
            p95 = float(np.percentile(resp, 95))
            thresh = max(self.config.bright_line_min_contrast, p95 * 0.42)
        else:
            # Morphological black-hat responds strictly to thin dark valleys (drawn lines surrounded by
            # bright board on both sides), suppressing one-sided step edges like the physical boundary
            # between the white/pink board and the darker floor.
            k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            resp = cv2.morphologyEx(gray_f, cv2.MORPH_BLACKHAT, k_bh)
            p96 = float(np.percentile(resp, 96))
            thresh = max(self.config.dark_line_min_contrast, p96 * 0.38)

        return resp, thresh, sat_roi

    def _build_chains(
        self,
        strip_peaks: list[list[tuple[float, float]]],
        y_coords: np.ndarray,
        y_rels: np.ndarray,
        proc_w: int,
    ) -> list[_LineChain]:
        """Link contrast peaks bottom-up into smooth candidate chains (bridging dash gaps)."""
        chains: list[_LineChain] = []
        max_gap_strips = 4  # Bridges dashed centerline gaps cleanly

        for k, peaks in enumerate(strip_peaks):
            y = float(y_coords[k])
            hw = self._expected_half_width(float(y_rels[k]), proc_w)
            max_match_dist = max(13.0, min(38.0, 0.34 * hw))

            # Build all feasible (cost, chain_idx, peak_idx) pairs and assign greedily
            pairs: list[tuple[float, int, int]] = []
            for ci, ch in enumerate(chains):
                gap = k - ch.last_strip
                if gap <= 0 or gap > max_gap_strips:
                    continue
                last_x, last_y, _ = ch.points[-1]
                pred_x = last_x + ch.slope_dx_dy * (y - last_y)
                allowed = max_match_dist * (1.0 + 0.28 * (gap - 1))
                for pi, (px, _) in enumerate(peaks):
                    dist = abs(px - pred_x)
                    if dist <= allowed:
                        pairs.append((dist, ci, pi))

            pairs.sort(key=lambda item: item[0])
            used_chains: set[int] = set()
            used_peaks: set[int] = set()

            for _, ci, pi in pairs:
                if ci in used_chains or pi in used_peaks:
                    continue
                ch = chains[ci]
                px, pst = peaks[pi]
                prev_x, prev_y, _ = ch.points[-1]
                dy = y - prev_y
                if abs(dy) > 1e-3:
                    raw_slope = (px - prev_x) / dy
                    if raw_slope < -3.8:
                        raw_slope = -3.8
                    elif raw_slope > 3.8:
                        raw_slope = 3.8
                    ch.slope_dx_dy = raw_slope if len(ch.points) == 1 else (0.50 * ch.slope_dx_dy + 0.50 * raw_slope)
                ch.points.append((px, y, pst))
                ch.last_strip = k
                used_chains.add(ci)
                used_peaks.add(pi)

            # Start new chains from unmatched peaks in lower 78% of ROI (ignores far background loops)
            if k < int(len(strip_peaks) * 0.78):
                for pi, (px, pst) in enumerate(peaks):
                    if pi not in used_peaks:
                        chains.append(_LineChain(points=[(px, y, pst)], last_strip=k))

        return [ch for ch in chains if len(ch.points) >= 2 and ch.y_span >= 8.0]

    @staticmethod
    def _classify_chains(
        chains: list[_LineChain],
        resp_map: np.ndarray,
        thresh: float,
        sat_blur: np.ndarray | None = None,
        chroma_blur: np.ndarray | None = None,
    ) -> None:
        """Measure pixel-level continuity, gaps, and surrounding saturation along each chain."""
        if not chains:
            return
        roi_h, roi_w = resp_map.shape
        active_thresh = thresh * 0.65
        # 1x7 horizontal max dilation replaces per-row [x-3:x+4].max() lookups across all chains
        dilated_resp = cv2.dilate(resp_map, np.ones((1, 7), dtype=np.uint8), borderType=cv2.BORDER_REPLICATE)

        for ch in chains:
            y0 = max(0, int(round(ch.y_top)))
            y1 = min(roi_h - 1, int(round(ch.y_bottom)))
            if y1 <= y0 + 2:
                continue

            ys = np.arange(y0, y1 + 1, dtype=np.int32)
            xs_int = np.rint(ch.xs_at_ys(ys.astype(np.float64))).astype(np.int32)
            xc = np.clip(xs_int, 0, roi_w - 1)
            in_bounds = (xs_int >= -3) & (xs_int <= roi_w + 2)
            active = in_bounds & (dilated_resp[ys, xc] > active_thresh)

            ch.fill_ratio = float(active.mean())
            # Count distinct inactive gaps of length >= 2 rows between active dashes
            active_idx = np.flatnonzero(active)
            gaps = int(np.count_nonzero(np.diff(active_idx) >= 3)) if len(active_idx) >= 2 else 0

            ch.num_gaps = gaps
            # Red-white curbs or grass edges on dark_mat have high neighboring saturation (asphalt centerline is neutral).
            # Overhead white glare compresses HSV saturation (S = chroma / V), whereas raw RGB chroma
            # (max(B,G,R) - min(B,G,R)) is invariant to additive white glare — catch both!
            sat_mean = float(sat_blur[ys, xc].mean()) if sat_blur is not None else 0.0
            chroma_mean = float(chroma_blur[ys, xc].mean()) if chroma_blur is not None else 0.0
            ch.is_curb_like = bool(
                sat_blur is not None
                and (sat_mean > 68.0 or (chroma_blur is not None and chroma_mean > 34.0 and sat_mean > 48.0))
            )
            if ch.is_curb_like:
                ch.is_dashed = False
                ch.is_solid = True
            else:
                # Never classify sparse 2-point background noise specks (fill < 0.35) as a dashed centerline
                min_dash_fill = 0.35 if len(ch.points) <= 2 else 0.25
                ch.is_dashed = (
                    ch.fill_ratio >= min_dash_fill
                    and (
                        (gaps >= 1 and ch.fill_ratio <= 0.84)
                        or (gaps >= 2 and ch.fill_ratio <= 0.89)
                        or (ch.fill_ratio < 0.68 and len(ch.points) >= 3)
                    )
                )
                ch.is_solid = (
                    not ch.is_dashed
                    and (
                        (ch.fill_ratio >= 0.82 and gaps == 0)
                        or (ch.fill_ratio > 0.84 and gaps <= 2)
                        or (ch.fill_ratio >= 0.88)
                    )
                )

    def _assign_lane_roles(
        self,
        chains: list[_LineChain],
        roi_h: int,
        proc_w: int,
    ) -> tuple[_LineChain | None, _LineChain | None, _LineChain | None]:
        """Classify candidate chains into (left_border, dashed_centerline, right_border)."""
        if not chains:
            return None, None, None

        prior_cx = proc_w * 0.5 if self._prev_bottom_cx is None else self._prev_bottom_cx
        y_ref = roi_h * 0.72
        hw_ref = self._expected_half_width(0.72, proc_w)

        # Evaluate each chain as candidate dashed centerline.
        # Filter out sparse 2-point background noise specks (e.g. 3D props / distant track texture)
        # that have almost no continuous contrast pixels between their endpoints.
        valid_chains = [
            c
            for c in chains
            if not (c.fill_ratio < 0.22 or (len(c.points) <= 2 and c.fill_ratio < 0.38))
        ]
        if not valid_chains:
            valid_chains = chains

        # Prefer chains reaching the lower half of the ROI so tiny top-edge background fragments
        # cannot steal centerline role from a real lower-half dashed line or foreground border.
        has_foreground = any(c.y_bottom >= roi_h * 0.72 and len(c.points) >= 4 for c in valid_chains)
        min_y_bot = roi_h * 0.48 if any(c.y_bottom >= roi_h * 0.48 for c in valid_chains) else roi_h * 0.35
        best_c: _LineChain | None = None
        best_c_score = -1e9

        for ch in valid_chains:
            cx_bot = ch.x_at_y(roi_h * 0.88)
            cx_ref = ch.x_at_y(y_ref)
            if ch.y_bottom < min_y_bot:
                continue
            if has_foreground and len(ch.points) <= 3 and ch.y_bottom < roi_h * 0.62:
                continue
            # Ignore tiny 2-3 point fragments clipped against the far left/right frame edge
            x_bot_own = ch.x_at_y(ch.y_bottom)
            if len(ch.points) <= 3 and (x_bot_own <= 8.0 or x_bot_own >= proc_w - 8.0):
                continue

            # Detect sweeping outer-edge borders: chains whose extrapolated bottom lies off-screen
            # or that start clipped at the far left/right edge and sweep diagonally inward without
            # reaching the bottom quarter of the ROI (classic sharp-corner outer border under glare).
            slope_dx = ch.x_at_y(ch.y_top) - x_bot_own
            is_outer_left_sweep = (
                ch.y_bottom < roi_h * 0.72
                and slope_dx > 12.0
                and (cx_bot < -12.0 or x_bot_own <= 12.0)
            )
            is_outer_right_sweep = (
                ch.y_bottom < roi_h * 0.72
                and slope_dx < -12.0
                and (cx_bot > proc_w + 12.0 or x_bot_own >= proc_w - 12.0)
            )

            score = 0.0
            if is_outer_left_sweep or is_outer_right_sweep:
                score -= 4.2
            # Primary cue: dashedness vs. solidness (curbs are strictly borders, never centerline)
            if ch.is_curb_like:
                score -= 4.5
            elif ch.is_dashed and not ch.is_solid:
                score += 3.0 + min(1.5, 0.5 * ch.num_gaps)
            elif ch.is_solid:
                score -= 2.2

            # Geometric neighbors: solid left border ~hw left and/or solid right border ~hw right
            has_left_border = False
            has_right_border = False
            for other in chains:
                if other is ch:
                    continue
                ox_ref = other.x_at_y(y_ref)
                dx = ox_ref - cx_ref
                if -1.65 * hw_ref <= dx <= -0.50 * hw_ref:
                    has_left_border = True
                    if other.is_solid:
                        score += 1.8
                    else:
                        score += 0.6
                elif 0.50 * hw_ref <= dx <= 1.65 * hw_ref:
                    has_right_border = True
                    if other.is_solid:
                        score += 1.8
                    else:
                        score += 0.6

            if has_left_border and has_right_border:
                score += 1.5  # Middle of a 3-line triple is unmistakably the centerline!

            # Continuity, proximity to prior centerline, and strong vertical presence
            dist_prior = abs(cx_bot - prior_cx) / (proc_w * 0.5)
            score += max(-2.2, 1.5 - 2.3 * dist_prior)
            score += 1.4 * min(1.0, ch.y_span / (roi_h * 0.55)) + 0.5 * min(1.0, len(ch.points) / 8.0)

            if score > best_c_score:
                best_c_score = score
                best_c = ch

        # Check if best_c is actually a solid border and there is a clear (solid_L, solid_R) pair straddling prior_cx.
        # Require span >= 1.55 * hw_ref (true left+right borders span ~2.0 * hw_ref) so a (border, centerline)
        # pair (~1.0-1.4 * hw_ref) is NEVER misclassified as (LB, RB) on sharp turns.
        if best_c is not None and best_c.is_solid and not best_c.is_dashed:
            best_pair: tuple[_LineChain, _LineChain] | None = None
            best_pair_score = -1e9
            for i in range(len(chains)):
                for j in range(i + 1, len(chains)):
                    a, b = chains[i], chains[j]
                    if a.is_dashed or b.is_dashed:
                        continue
                    # Require vertical overlap so disjoint fragments of ONE horizontal border are never paired
                    if min(a.y_bottom, b.y_bottom) - max(a.y_top, b.y_top) < -8.0:
                        continue
                    xa, xb = a.x_at_y(y_ref), b.x_at_y(y_ref)
                    if xa > xb:
                        a, b, xa, xb = b, a, xb, xa
                    span = xb - xa
                    if 1.55 * hw_ref <= span <= 2.75 * hw_ref:
                        mid = 0.5 * (xa + xb)
                        # Both borders must actually straddle (or sit near) prior_cx;
                        # never pair the current outer border with an adjacent track's border!
                        if (
                            abs(mid - prior_cx) > 0.95 * hw_ref
                            or xa > prior_cx + 0.40 * hw_ref
                            or xb < prior_cx - 0.40 * hw_ref
                        ):
                            continue
                        pscore = 2.0 - abs(mid - prior_cx) / (proc_w * 0.5)
                        if a.is_solid:
                            pscore += 1.0
                        if b.is_solid:
                            pscore += 1.0
                        if pscore > best_pair_score:
                            best_pair_score = pscore
                            best_pair = (a, b)
            if best_pair is not None:
                return best_pair[0], None, best_pair[1]

        if best_c is None:
            return None, None, None

        # Match best solid left border and right border relative to best_c
        c_ref = best_c.x_at_y(y_ref)
        left_b: _LineChain | None = None
        left_best = float("inf")
        right_b: _LineChain | None = None
        right_best = float("inf")

        for other in valid_chains:
            if other is best_c:
                continue
            if best_c.is_solid and not best_c.is_dashed:
                if min(other.y_bottom, best_c.y_bottom) - max(other.y_top, best_c.y_top) < -8.0:
                    continue
            # Check spacing at overlapping y region between other and best_c
            y_ov = 0.5 * (min(other.y_bottom, best_c.y_bottom) + max(other.y_top, best_c.y_top))
            y_ov_rel = y_ov / max(1.0, roi_h - 1.0)
            if y_ov_rel < 0.1:
                y_ov_rel = 0.1
            elif y_ov_rel > 0.95:
                y_ov_rel = 0.95
            hw_ov = self._expected_half_width(y_ov_rel, proc_w)
            dx = other.x_at_y(y_ov) - best_c.x_at_y(y_ov)
            err = abs(abs(dx) - hw_ov) / max(hw_ov, 10.0)
            solid_bonus = -0.25 if other.is_solid else 0.15
            cost = err + solid_bonus

            if -1.75 * hw_ov <= dx <= -0.45 * hw_ov and cost < left_best:
                left_best = cost
                left_b = other
            elif 0.45 * hw_ov <= dx <= 1.75 * hw_ov and cost < right_best:
                right_best = cost
                right_b = other

        # Safety sanity check: a solid/curb line without flanking borders is a road BORDER, never the centerline!
        # Also catch lone sweeping outer-edge borders whose solidness was broken by specular glare.
        bc_x_bot = best_c.x_at_y(roi_h * 0.88)
        bc_x_own = best_c.x_at_y(best_c.y_bottom)
        bc_slope_dx = best_c.x_at_y(best_c.y_top) - bc_x_own
        lone_outer_left = (
            left_b is None
            and right_b is None
            and best_c.y_bottom < roi_h * 0.72
            and bc_slope_dx > 12.0
            and (bc_x_bot < -12.0 or bc_x_own <= 12.0)
        )
        lone_outer_right = (
            left_b is None
            and right_b is None
            and best_c.y_bottom < roi_h * 0.72
            and bc_slope_dx < -12.0
            and (bc_x_bot > proc_w + 12.0 or bc_x_own >= proc_w - 12.0)
        )
        if lone_outer_left:
            return best_c, None, None
        if lone_outer_right:
            return None, None, best_c

        if (best_c.is_solid or best_c.is_curb_like) and not best_c.is_dashed:
            if (left_b is None) ^ (right_b is None):
                neighbor = right_b if right_b is not None else left_b
                nb_x_own = neighbor.x_at_y(neighbor.y_bottom) if neighbor is not None else proc_w * 0.5
                nb_is_outer_sweep = neighbor is not None and (
                    neighbor.y_bottom < roi_h * 0.72
                    and (nb_x_own <= 12.0 or nb_x_own >= proc_w - 12.0)
                )
                if (
                    best_c.num_gaps >= 1
                    and not best_c.is_curb_like
                    and neighbor is not None
                    and (neighbor.num_gaps == 0 or nb_is_outer_sweep)
                ):
                    return left_b, best_c, right_b
                # Preserve true left/right ordering ONLY if the pair actually straddles/frames prior_cx;
                # otherwise the neighbor belongs to an adjacent track loop and best_c is a lone border.
                if right_b is not None:
                    pair_mid = 0.5 * (c_ref + right_b.x_at_y(y_ref))
                    if abs(pair_mid - prior_cx) <= 0.95 * hw_ref:
                        return best_c, None, right_b
                    right_b = None
                elif left_b is not None:
                    pair_mid = 0.5 * (left_b.x_at_y(y_ref) + c_ref)
                    if abs(pair_mid - prior_cx) <= 0.95 * hw_ref:
                        return left_b, None, best_c
                    left_b = None
            if left_b is None and right_b is None and (best_c.num_gaps == 0 or best_c.is_curb_like):
                # Use diagonal sweep slope: an outer left border sweeps bottom-left -> top-right (dx > 0);
                # an outer right border sweeps bottom-right -> top-left (dx < 0).
                slope_dx = best_c.x_at_y(best_c.y_top) - best_c.x_at_y(best_c.y_bottom)
                if slope_dx > 8.0:
                    return best_c, None, None
                if slope_dx < -8.0:
                    return None, None, best_c
                if c_ref < prior_cx:
                    return best_c, None, None
                return None, None, best_c

        return left_b, best_c, right_b

    def process(self, frame: Frame) -> LaneState:
        """Analyze one BGR Frame and extract centerline, left/right borders, and Pure Pursuit metrics."""
        img = frame.image
        if img is None or img.size == 0 or img.ndim != 3:
            return LaneState.invalid("empty_frame")

        orig_h, orig_w = img.shape[:2]
        proc_w = self.config.proc_width
        proc_h = max(60, int(round(orig_h * (proc_w / orig_w))))
        small = cv2.resize(img, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        # Stage 1: Frame Quality Gate
        gray_full = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if float(gray_full.mean()) < self.config.min_frame_brightness or float(gray_full.std()) < self.config.min_frame_std:
            return LaneState.invalid("black_or_flat_frame")

        # Stage 2: Surface-agnostic local horizontal contrast map below horizon
        roi_y0 = int(round(proc_h * self.config.roi_top_ratio))
        roi_y1 = int(round(proc_h * self.config.roi_bottom_ratio))
        bgr_roi = small[roi_y0:roi_y1, :]
        gray_roi = gray_full[roi_y0:roi_y1, :]
        roi_h, _ = gray_roi.shape

        resp_map, thresh, sat_roi = self._compute_contrast_map(bgr_roi, gray_roi)

        # Stage 3: Extract 1D contrast peaks across bottom-to-top horizontal strips
        n_strips = self.config.num_strips
        y_rels = np.linspace(0.95, 0.08, n_strips)
        y_coords = np.round(y_rels * (roi_h - 1)).astype(np.int32)
        hh = self.config.strip_half_height
        xs_grid = np.arange(proc_w, dtype=np.float32)

        strip_peaks: list[list[tuple[float, float]]] = []
        for y in y_coords:
            band = resp_map[max(0, y - hh) : min(roi_h, y + hh + 1), :]
            strip_peaks.append(_extract_1d_peaks(band.mean(axis=0), threshold=thresh, min_merge_dist=5, xs_grid=xs_grid))

        # Stage 4: Build chains, classify dashed vs. solid, and assign (Left, Center, Right)
        chains = self._build_chains(strip_peaks, y_coords, y_rels, proc_w)
        sat_blur: np.ndarray | None = None
        chroma_blur: np.ndarray | None = None
        if sat_roi is not None:
            sat_blur = cv2.boxFilter(sat_roi, -1, (17, 1))
            chroma_roi = (bgr_roi.max(axis=2).astype(np.float32) - bgr_roi.min(axis=2).astype(np.float32))
            chroma_blur = cv2.boxFilter(chroma_roi, -1, (17, 1))
        self._classify_chains(chains, resp_map, thresh, sat_blur=sat_blur, chroma_blur=chroma_blur)
        left_b, center_c, right_b = self._assign_lane_roles(chains, roi_h, proc_w)

        # Stage 5: Fuse centerline + border observations across ROI strips
        fused_x: list[float] = []
        fused_y: list[float] = []
        fused_w: list[float] = []
        measured_ratios: list[float] = []

        for y_val, y_rel in zip(y_coords, y_rels):
            y = float(y_val)
            hw = self._expected_half_width(float(y_rel), proc_w)
            has_c = center_c is not None and (center_c.y_top - 4.0) <= y <= (center_c.y_bottom + 4.0)
            has_l = left_b is not None and (left_b.y_top - 4.0) <= y <= (left_b.y_bottom + 4.0)
            has_r = right_b is not None and (right_b.y_top - 4.0) <= y <= (right_b.y_bottom + 4.0)

            xc = center_c.x_at_y(y) if (has_c and center_c is not None) else None
            xl = left_b.x_at_y(y) if (has_l and left_b is not None) else None
            xr = right_b.x_at_y(y) if (has_r and right_b is not None) else None

            if xl is not None and xr is not None and xr > xl + 12.0:
                mid = 0.5 * (xl + xr)
                base_hw = proc_w * (0.065 + 0.385 * float(y_rel))
                obs_hw = 0.5 * (xr - xl)
                if 0.65 * base_hw <= obs_hw <= 1.45 * base_hw:
                    measured_ratios.append(obs_hw / base_hw)
                if xc is not None:
                    fused_x.append(0.70 * xc + 0.30 * mid)
                    fused_w.append(1.6)
                else:
                    fused_x.append(mid)
                    fused_w.append(1.3)
                fused_y.append(y)
            elif xc is not None:
                fused_x.append(xc)
                fused_y.append(y)
                fused_w.append(1.4)
            elif xl is not None:
                fused_x.append(xl + hw)
                fused_y.append(y)
                fused_w.append(0.9)
            elif xr is not None:
                fused_x.append(xr - hw)
                fused_y.append(y)
                fused_w.append(0.9)

        if len(fused_x) < self.config.min_valid_points:
            self._invalid_streak += 1
            if self._invalid_streak >= 4:
                self._prev_bottom_cx = None
                self._prev_lateral_offset = None
                self._prev_lookahead_offset = None
            return LaneState.invalid("lane_lost")

        if len(measured_ratios) >= 2:
            target_scale = float(np.clip(np.median(measured_ratios), 0.72, 1.35))
            self._width_scale = 0.85 * self._width_scale + 0.15 * target_scale

        # Stage 6: Fit smooth polynomial x(y) to fused centerline
        xs_arr = np.array(fused_x, dtype=np.float64)
        ys_arr = np.array(fused_y, dtype=np.float64)
        ws_arr = np.array(fused_w, dtype=np.float64)

        # Corner-extension scan: if the road bends sharply (90-deg turn) near the top of the detected
        # centerline, look horizontally across the top band to capture horizontal dashes going left/right.
        top_idx = int(np.argmin(ys_arr))
        bot_idx = int(np.argmax(ys_arr))
        top_x = float(xs_arr[top_idx])
        top_y = float(ys_arr[top_idx])
        curve_dx = top_x - float(xs_arr[bot_idx])
        if top_y < roi_h * 0.55 and top_y > roi_h * 0.14:
            band_y0 = max(int(roi_h * 0.14), int(round(top_y - 6)))
            band_y1 = min(roi_h, int(round(top_y + 7)))
            # Only extend into the open corner side AND never opposite to an already-committed bend direction
            left_blocked = (
                (left_b is not None and left_b.y_top <= top_y + 6.0 and left_b.x_at_y(top_y) < top_x - 8.0)
                or curve_dx > 22.0
            )
            right_blocked = (
                (right_b is not None and right_b.y_top <= top_y + 6.0 and right_b.x_at_y(top_y) > top_x + 8.0)
                or curve_dx < -22.0
            )
            # Check horizontal dash energy to the left vs. right of top_x inside the upper turn band
            span_px = int(proc_w * 0.32)
            l_x0 = max(0, int(round(top_x - span_px)))
            l_x1 = max(l_x0 + 1, int(round(top_x - 14)))
            r_x0 = min(proc_w - 1, int(round(top_x + 14)))
            r_x1 = min(proc_w, int(round(top_x + span_px)))
            left_hits = resp_map[band_y0:band_y1, l_x0:l_x1] > thresh
            right_hits = resp_map[band_y0:band_y1, r_x0:r_x1] > thresh
            left_cols = int(np.any(left_hits, axis=0).sum()) if not left_blocked else 0
            right_cols = int(np.any(right_hits, axis=0).sum()) if not right_blocked else 0
            # Clear asymmetric horizontal corner turn (one side blocked/empty, other side has dashes!)
            if right_cols >= 12 and right_cols > left_cols * 1.8:
                col_idx = np.flatnonzero(np.any(right_hits, axis=0))
                ext_x = float(r_x0 + np.median(col_idx))
                xs_arr = np.append(xs_arr, ext_x)
                ys_arr = np.append(ys_arr, max(2.0, top_y - 4.0))
                ws_arr = np.append(ws_arr, 1.35)
            elif left_cols >= 12 and left_cols > right_cols * 1.8:
                col_idx = np.flatnonzero(np.any(left_hits, axis=0))
                ext_x = float(l_x0 + np.median(col_idx))
                xs_arr = np.append(xs_arr, ext_x)
                ys_arr = np.append(ys_arr, max(2.0, top_y - 4.0))
                ws_arr = np.append(ws_arr, 1.35)

        deg = 2 if len(xs_arr) >= 5 else 1
        poly = np.poly1d(np.polyfit(ys_arr, xs_arr, deg=deg, w=ws_arr))

        sample_ys = np.linspace(float(ys_arr.max()), float(ys_arr.min()), 12)
        sample_xs = np.clip(poly(sample_ys), 0.0, float(proc_w - 1))

        # Compute normalized lane geometry & Pure Pursuit target
        img_cx = proc_w * 0.5
        y_near = float(roi_h - 1) * self.config.near_row_ratio
        y_look = float(roi_h - 1) * self.config.lookahead_row_ratio
        y_top = float(roi_h - 1) * 0.15

        x_near = float(poly(y_near))
        x_look = float(poly(y_look))
        x_top = float(poly(y_top))
        hw_near = max(20.0, self._expected_half_width(self.config.near_row_ratio, proc_w))

        # lateral_offset > 0 => car RIGHT of centerline; lookahead_offset > 0 => target RIGHT of nose -> steer RIGHT
        lateral_offset = float(np.clip((img_cx - x_near) / hw_near, -2.0, 2.0))
        lookahead_offset = float(np.clip((x_look - img_cx) / (proc_w * 0.5), -1.5, 1.5))
        heading_error = float(math.atan2(x_near - x_look, max(1.0, y_near - y_look)))

        # Temporal anti-teleport guard (symmetric Left & Right): during a committed turn, a sudden
        # single-frame lateral teleport (> 0.85 lane half-widths) combined with lookahead sign flip
        # indicates a glare-induced swap onto an outer border. Reject so the controller holds its
        # committed hairpin turn instead of steering into the opposite ditch, and do NOT poison priors.
        if (
            self._invalid_streak < 3
            and self._prev_lateral_offset is not None
            and self._prev_lookahead_offset is not None
            and abs(self._prev_lookahead_offset) >= 0.25
            and (self._prev_lookahead_offset * lookahead_offset) < -0.04
            and abs(lateral_offset - self._prev_lateral_offset) > 0.85
        ):
            self._invalid_streak += 1
            return LaneState.invalid("lane_lost")

        new_bottom_cx = float(np.clip(poly(float(roi_h - 1) * 0.90), 0.0, float(proc_w - 1)))
        if self._prev_bottom_cx is not None and self._invalid_streak == 0:
            max_cx_jump = proc_w * 0.16  # ~51 px at 320w: prevents one glitch frame from poisoning prior_cx
            new_bottom_cx = float(
                np.clip(new_bottom_cx, self._prev_bottom_cx - max_cx_jump, self._prev_bottom_cx + max_cx_jump)
            )
        self._prev_bottom_cx = new_bottom_cx
        self._prev_lateral_offset = lateral_offset
        self._prev_lookahead_offset = lookahead_offset
        self._invalid_streak = 0

        x_mid = float(poly(0.5 * (y_near + y_top)))
        bend = abs(x_top - 2.0 * x_mid + x_near) / (proc_w * 0.42)
        sweep = abs(x_top - x_near) / (proc_w * 0.50)
        curvature = float(min(1.5, bend + 0.55 * sweep))

        # Confidence
        coverage = len(fused_x) / float(n_strips)
        bonus = (0.25 if center_c is not None else 0.0) + (0.12 if left_b is not None else 0.0) + (0.12 if right_b is not None else 0.0)
        confidence = float(np.clip(0.55 * coverage + bonus, 0.0, 1.0))

        # Map centerline & borders back to full original image coordinates
        sx = orig_w / float(proc_w)
        sy = orig_h / float(proc_h)

        max_x = orig_w - 1
        max_y = orig_h - 1

        def _to_orig(pts_xy: list[tuple[float, float]]) -> list[tuple[int, int]]:
            out: list[tuple[int, int]] = []
            for x, y in pts_xy:
                ix = int(round(x * sx))
                if ix < 0:
                    ix = 0
                elif ix > max_x:
                    ix = max_x
                iy = int(round((y + roi_y0) * sy))
                if iy < 0:
                    iy = 0
                elif iy > max_y:
                    iy = max_y
                out.append((ix, iy))
            return out

        centerline_pts = _to_orig(list(zip(sample_xs.tolist(), sample_ys.tolist())))
        left_pts = _to_orig([(p[0], p[1]) for p in left_b.points]) if left_b is not None else []
        right_pts = _to_orig([(p[0], p[1]) for p in right_b.points]) if right_b is not None else []

        # Build full matched-row left/right lane edges along sample_ys (using detected borders where
        # available, falling back to perspective half-width around the fitted centerline).
        edge_left_raw: list[tuple[float, float]] = []
        edge_right_raw: list[tuple[float, float]] = []
        roi_denom = max(1.0, float(roi_h - 1))
        for cx_val, y_val in zip(sample_xs.tolist(), sample_ys.tolist()):
            y_rel = max(0.05, min(1.0, y_val / roi_denom))
            hw = self._expected_half_width(y_rel, proc_w)
            lx = cx_val - hw
            if left_b is not None and (left_b.y_top - 4.0) <= y_val <= (left_b.y_bottom + 4.0):
                cand_l = left_b.x_at_y(y_val)
                if 0.35 * hw <= (cx_val - cand_l) <= 1.75 * hw:
                    lx = cand_l
            rx = cx_val + hw
            if right_b is not None and (right_b.y_top - 4.0) <= y_val <= (right_b.y_bottom + 4.0):
                cand_r = right_b.x_at_y(y_val)
                if 0.35 * hw <= (cand_r - cx_val) <= 1.75 * hw:
                    rx = cand_r
            edge_left_raw.append((max(0.0, min(float(proc_w - 1), lx)), y_val))
            edge_right_raw.append((max(0.0, min(float(proc_w - 1), rx)), y_val))

        lane_left_edge_pts = _to_orig(edge_left_raw)
        lane_right_edge_pts = _to_orig(edge_right_raw)
        lookahead_pt = _to_orig([(max(0.0, min(float(proc_w - 1), x_look)), y_look)])[0]

        return LaneState(
            is_valid=True,
            lateral_offset=lateral_offset,
            heading_error=heading_error,
            centerline_points=centerline_pts,
            left_border_points=left_pts,
            right_border_points=right_pts,
            lane_left_edge_points=lane_left_edge_pts,
            lane_right_edge_points=lane_right_edge_pts,
            lookahead_point=lookahead_pt,
            curvature=curvature,
            lookahead_offset=lookahead_offset,
            confidence=confidence,
        )
