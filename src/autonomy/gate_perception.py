"""Real-time ArUco gate perception, upright multi-marker solvePnP, and #60-anchored traffic light detector (M9.1, M9.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml

from src.core.models import Frame
from src.gates.spec import DEFAULT_GATE_SPEC_PATH, GateArenaSpec, GateMarkerPlacement, GateSide, load_gate_spec
from src.simulator.renderer import CameraConfig

DetectedLightColor = Literal["red", "yellow", "green", "unknown"]

DEFAULT_CAMERA_CAL_PATH = Path("configs/camera_calibration.yaml")

# Rotation matrices from OpenCV marker-local (Xm=right, Ym=up, Zm=outward normal) to gate-local (gx=right, gy=fwd, gz=up)
_R_MARKER_TO_GATE_FRONT = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
_R_MARKER_TO_GATE_BACK = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Camera intrinsics K, distortion coefficients, and mount geometry for solvePnP."""

    width: int = 640
    height: int = 360
    K: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros((4, 1), dtype=np.float64))
    cam_height_m: float = 0.03
    pitch_deg: float = -0.8

    @classmethod
    def from_camera_config(cls, cfg: CameraConfig | None = None) -> CameraIntrinsics:
        c = cfg or CameraConfig()
        fx = (c.width * 0.5) / math.tan(math.radians(c.fov_h_deg) * 0.5)
        K = np.array([[fx, 0.0, c.width * 0.5], [0.0, fx, c.height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        return cls(
            width=c.width,
            height=c.height,
            K=K,
            dist_coeffs=np.zeros((4, 1), dtype=np.float64),
            cam_height_m=c.cam_height_m,
            pitch_deg=c.pitch_deg,
        )

    @classmethod
    def load_or_default(cls, path: str | Path = DEFAULT_CAMERA_CAL_PATH) -> CameraIntrinsics:
        """Load optional chessboard camera calibration YAML, or fall back to calibrated 88-deg HFOV defaults."""
        p = Path(path)
        if not p.exists():
            return cls.from_camera_config()
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        width = int(data.get("width", 640))
        height = int(data.get("height", 360))
        K_raw = data.get("camera_matrix")
        if K_raw is not None:
            K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
        else:
            fov = float(data.get("fov_h_deg", 88.0))
            fx = (width * 0.5) / math.tan(math.radians(fov) * 0.5)
            K = np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_raw = data.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0])
        dist = np.asarray(dist_raw, dtype=np.float64).reshape(-1, 1)
        return cls(
            width=width,
            height=height,
            K=K,
            dist_coeffs=dist,
            cam_height_m=float(data.get("cam_height_m", 0.03)),
            pitch_deg=float(data.get("pitch_deg", -0.8)),
        )

    def scaled_for(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Scale intrinsics K cleanly when input frames differ from calibration resolution."""
        if width == self.width and height == self.height:
            return self.K, self.dist_coeffs
        sx = float(width) / max(1.0, float(self.width))
        sy = float(height) / max(1.0, float(self.height))
        K_s = self.K.copy()
        K_s[0, 0] *= sx
        K_s[0, 2] *= sx
        K_s[1, 1] *= sy
        K_s[1, 2] *= sy
        return K_s, self.dist_coeffs


@dataclass(frozen=True)
class GateObservation:
    """Single-frame 3D pose estimate of one detected racing gate in car-body coordinates."""

    gate_number: int
    side: GateSide                         # "front" or "back"
    marker_ids: tuple[int, ...]
    forward_m: float                       # Distance ahead along car forward axis (+X_car)
    right_m: float                         # Lateral offset to car's right (+Y_car)
    distance_m: float                      # Planar Euclidean distance sqrt(fwd^2 + right^2)
    bearing_rad: float                     # atan2(right_m, forward_m); >0 means gate is to the right
    rel_gate_yaw_rad: float                # Gate forward (+gy) heading relative to car heading
    center_px: tuple[float, float]         # Projected 2D gate opening center in image pixels
    bbox_px: tuple[int, int, int, int]     # Tight image bbox (x1, y1, x2, y2) around detected markers
    marker_corners_px: tuple[np.ndarray, ...]
    confidence: float                      # 0..1 (higher with multiple markers & close range)


@dataclass(frozen=True)
class TrafficLightObservation:
    """Detected smartphone traffic light anchored by ArUco #60."""

    anchor_detected: bool
    raw_color: DetectedLightColor = "unknown"
    debounced_color: DetectedLightColor = "unknown"
    green_confirmed: bool = False
    anchor_corners_px: np.ndarray | None = None
    lamp_centers_px: dict[str, tuple[int, int]] = field(default_factory=dict)
    lamp_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RivalObservation:
    """Detected rival RC car via bonus ArUco #70/#71 or markerless visual pod+body detection."""

    detected: bool = False
    source: Literal["aruco", "visual", "none"] = "none"
    marker_id: int | None = None
    distance_m: float = 99.0
    bearing_rad: float = 0.0
    right_m: float = 0.0
    bbox_px: tuple[int, int, int, int] | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class GatePerceptionState:
    """Complete per-frame visual perception output for Phase 2 gate racing."""

    is_valid: bool
    frame_id: int
    timestamp: float
    observations: tuple[GateObservation, ...] = ()
    target_observation: GateObservation | None = None
    traffic_light: TrafficLightObservation = field(default_factory=lambda: TrafficLightObservation(False))
    rival: RivalObservation = field(default_factory=RivalObservation)
    motion_score: float = 0.0
    rejection_reason: str | None = None

    def observation_for(self, gate_number: int) -> GateObservation | None:
        for obs in self.observations:
            if obs.gate_number == gate_number:
                return obs
        return None


def _build_aruco_detector(spec: GateArenaSpec, *, min_perimeter_rate: float = 0.018) -> cv2.aruco.ArucoDetector:
    aruco_dict = spec.aruco.get_dictionary()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 10
    params.minMarkerPerimeterRate = float(min_perimeter_rate)
    # Zero bit-error correction + stricter Otsu contrast & cell margin eliminate floor/chair hallucinations (ID=17/37)
    params.errorCorrectionRate = 0.0
    params.minOtsuStdDev = 8.0
    params.perspectiveRemoveIgnoredMarginPerCell = 0.18
    return cv2.aruco.ArucoDetector(aruco_dict, params)


def _is_valid_gate_marker_quad(corners: np.ndarray) -> bool:
    """Strict 2D geometric filter rejecting degenerate sliver/micro quads before solvePnP."""
    pts = corners.reshape(4, 2).astype(np.float64)
    if not np.all(np.isfinite(pts)):
        return False
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    min_edge = min(edges)
    if min_edge < 8.0:
        return False
    area = float(cv2.contourArea(pts.astype(np.float32)))
    if area < 65.0:
        return False
    bw = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
    bh = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    if bh <= 1e-3:
        return False
    aspect = bw / bh
    if aspect < 0.35 or aspect > 2.8:
        return False
    return True


class GatePerception:
    """Real-time DICT_4X4_100 gate detector + multi-marker solvePnP + #60 traffic light classifier."""

    def __init__(
        self,
        spec: GateArenaSpec | None = None,
        *,
        intrinsics: CameraIntrinsics | None = None,
        green_debounce_frames: int = 3,
        visual_rival_confirm_frames: int = 2,
        visual_rival_miss_grace: int = 2,
        tl_fallback_gamma: float = 2.8,
    ) -> None:
        self.spec = spec or load_gate_spec(DEFAULT_GATE_SPEC_PATH)
        self.intrinsics = intrinsics or CameraIntrinsics.load_or_default()
        self.green_debounce_frames = max(1, int(green_debounce_frames))
        self.visual_rival_confirm_frames = max(1, int(visual_rival_confirm_frames))
        self.visual_rival_miss_grace = max(0, int(visual_rival_miss_grace))

        self._detector = _build_aruco_detector(self.spec, min_perimeter_rate=0.018)
        self._tl_fallback_detector = _build_aruco_detector(self.spec, min_perimeter_rate=0.012)
        gamma = max(1.0, float(tl_fallback_gamma))
        self._tl_gamma_lut = np.array(
            [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        self._marker_table: dict[int, GateMarkerPlacement] = self.spec.marker_lookup_table()

        # Precompute un-pitch matrix R_pitch^T mapping camera coords -> horizontal car body frame
        p = math.radians(self.intrinsics.pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        self._r_pitch_t = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float64)

        self._green_streak: int = 0
        self._last_light_color: DetectedLightColor = "unknown"
        self._prev_gray_small: np.ndarray | None = None
        self._visual_rival_streak: int = 0
        self._last_visual_rival_center_px: tuple[float, float] | None = None
        self._last_confirmed_rival: RivalObservation | None = None
        self._visual_rival_miss_count: int = 0

    def reset(self) -> None:
        self._green_streak = 0
        self._last_light_color = "unknown"
        self._prev_gray_small = None
        self._visual_rival_streak = 0
        self._last_visual_rival_center_px = None
        self._last_confirmed_rival = None
        self._visual_rival_miss_count = 0

    def _compute_motion_score(self, image: np.ndarray) -> float:
        """Fast downsampled frame-to-frame motion magnitude (low value under throttle -> stuck!)."""
        small = cv2.resize(image, (80, 45), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev_gray_small is None or self._prev_gray_small.shape != gray.shape:
            self._prev_gray_small = gray
            return 10.0
        # Evaluate full frame difference (sensitive to both floor flow and gate movement)
        diff = float(np.mean(cv2.absdiff(gray, self._prev_gray_small)))
        self._prev_gray_small = gray
        return diff

    def _detect_rival_car(
        self,
        image: np.ndarray,
        rival_aruco: tuple[int, np.ndarray] | None,
        marker_mask_rects: list[tuple[int, int, int, int, bool]],
        tl_anchor_corners: np.ndarray | None,
        K: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> RivalObservation:
        """Hybrid rival detector: ArUco #70/#71 priority, else floor-filtered contour-based pod+body with debounce."""
        h, w = image.shape[:2]
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx_i = float(K[0, 2])
        cy_i = float(K[1, 2])

        # 1. Bonus exact ArUco #70/#71 detection (immediate 1-frame confirmation, zero floor false positives)
        if rival_aruco is not None:
            mid, c_arr = rival_aruco
            pts = c_arr.reshape(4, 2).astype(np.float64)
            s_half = 0.00725  # 14.5 mm camera-pod rival tag
            obj_sq = np.array(
                [[-s_half, s_half, 0.0], [s_half, s_half, 0.0], [s_half, -s_half, 0.0], [-s_half, -s_half, 0.0]],
                dtype=np.float64,
            )
            ok, _rv, tv = cv2.solvePnP(obj_sq, pts, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            cx_m = float(np.mean(pts[:, 0]))
            bearing = math.atan2(cx_m - cx_i, max(1.0, fx))
            if ok and np.all(np.isfinite(tv)) and 0.04 < float(tv[2, 0]) < 3.0:
                dist = float(np.linalg.norm(tv))
            else:
                side_px = max(4.0, float(np.linalg.norm(pts[1] - pts[0])))
                dist = (0.0145 * fx) / side_px
            x1, y1 = int(np.min(pts[:, 0])) - 10, int(np.min(pts[:, 1])) - 8
            x2, y2 = int(np.max(pts[:, 0])) + 10, int(np.max(pts[:, 1])) + 24
            bbox = (max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2))
            self._visual_rival_streak = self.visual_rival_confirm_frames
            self._last_visual_rival_center_px = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
            obs_aruco = RivalObservation(
                detected=True,
                source="aruco",
                marker_id=mid,
                distance_m=dist,
                bearing_rad=bearing,
                right_m=dist * math.sin(bearing),
                bbox_px=bbox,
                confidence=0.95,
            )
            self._last_confirmed_rival = None
            self._visual_rival_miss_count = 0
            return obs_aruco

        # 2. Markerless visual detection: matte-black roof camera pod sitting above a compact colorful SUV body / LEDs
        y_top = int(h * 0.42)
        y_bot = int(h * 0.94)
        x_left = int(w * 0.08)
        x_right = int(w * 0.92)
        roi = image[y_top:y_bot, x_left:x_right]
        if roi.size == 0:
            self._visual_rival_streak = 0
            self._last_visual_rival_center_px = None
            self._last_confirmed_rival = None
            self._visual_rival_miss_count = 0
            return RivalObservation()

        # Dynamically sample floor color from bottom-left & bottom-right frame margins
        # (avoiding bottom-center where a bumper-to-bumper rival car sits!) so parquet/wood floors are never "car body"
        fl_y1, fl_y2 = int(h * 0.84), int(h * 0.97)
        fl_samples = np.concatenate(
            [
                image[fl_y1:fl_y2, : max(1, int(w * 0.22))].reshape(-1, 3),
                image[fl_y1:fl_y2, min(w - 1, int(w * 0.78)) :].reshape(-1, 3),
            ],
            axis=0,
        )
        fl_lab = cv2.cvtColor(fl_samples.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        floor_med_lab = np.median(fl_lab, axis=0)
        floor_dists = np.linalg.norm(fl_lab - floor_med_lab[None, :], axis=1)
        floor_mad = float(np.median(floor_dists))
        floor_lab_thresh = max(26.0, 2.6 * floor_mad)

        roi_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_diff = np.linalg.norm(roi_lab - floor_med_lab[None, None, :], axis=2)
        not_floor_mask = lab_diff >= floor_lab_thresh

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        # Matte-black FPV roof camera pod signature (also tolerates indoor cool/blue camera tint on dark matte plastic)
        pod_mask = (
            ((v_ch < 74) & (s_ch < 115))
            | ((v_ch < 84) & (s_ch < 155) & (lab_diff >= 34.0))
        ).astype(np.uint8) * 255
        # Distinct saturated chassis colors + glowing blue wheel/chassis LEDs:
        # Warm wood/tan hues (H in [8, 30]) stay strict (only vivid yellow/orange well separated from floor) so
        # parquet glare never matches; blue/red/green/magenta (including physical car blue underglow LEDs) match cleanly.
        is_warm_wood_hue = (h_ch >= 8) & (h_ch <= 30)
        vivid_color = (
            (is_warm_wood_hue & (s_ch > 148) & (v_ch > 105) & not_floor_mask)
            | ((~is_warm_wood_hue) & (s_ch > 105) & (v_ch > 72) & not_floor_mask)
        )
        body_mask = vivid_color.astype(np.uint8) * 255

        # Mask out detected gate pillars (down to the floor!) and lintel markers from pod_mask
        # so gate posts / black cups never generate false pod candidates, while preserving rival fenders in front of gates
        roi_h, roi_w = roi.shape[:2]
        for gx1, gy1, gx2, gy2, extend_to_floor in marker_mask_rects:
            pad_x = 14 if extend_to_floor else 8
            pad_y_top = 14 if extend_to_floor else 6
            rx1 = max(0, gx1 - x_left - pad_x)
            ry1 = max(0, gy1 - y_top - pad_y_top)
            rx2 = min(roi_w, gx2 - x_left + pad_x)
            ry2 = roi_h if extend_to_floor else min(roi_h, gy2 - y_top + 6)
            if rx2 > rx1 and ry2 > ry1:
                pod_mask[ry1:ry2, rx1:rx2] = 0

        # Mask out the entire smartphone traffic-light housing down to the floor whenever #60 is detected
        if tl_anchor_corners is not None:
            pts_tl = tl_anchor_corners.reshape(4, 2).astype(np.float32)
            tl_c, tr_c, br_c, bl_c = pts_tl[0], pts_tl[1], pts_tl[2], pts_tl[3]
            top_mid_tl = 0.5 * (tl_c + tr_c)
            right_tl = 0.5 * ((tr_c - tl_c) + (br_c - bl_c))
            down_tl = 0.5 * ((bl_c - tl_c) + (br_c - tr_c))
            phone_px = np.array(
                [
                    top_mid_tl - 0.90 * right_tl - 0.35 * down_tl,
                    top_mid_tl + 0.90 * right_tl - 0.35 * down_tl,
                    top_mid_tl + 0.90 * right_tl + 3.65 * down_tl,
                    top_mid_tl - 0.90 * right_tl + 3.65 * down_tl,
                ],
                dtype=np.float32,
            )
            px1 = max(0, int(math.floor(float(np.min(phone_px[:, 0])))) - x_left - 6)
            py1 = max(0, int(math.floor(float(np.min(phone_px[:, 1])))) - y_top - 6)
            px2 = min(roi_w, int(math.ceil(float(np.max(phone_px[:, 0])))) - x_left + 6)
            if px2 > px1 and py1 < roi_h:
                pod_mask[py1:roi_h, px1:px2] = 0
                body_mask[py1:roi_h, px1:px2] = 0

        kernel3 = np.ones((3, 3), np.uint8)
        pod_mask = cv2.morphologyEx(pod_mask, cv2.MORPH_OPEN, kernel3)
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, kernel3)
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(pod_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_obs: RivalObservation | None = None
        best_score = 0.0
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 10 or bh < 8 or bw > int(w * 0.42) or bh > int(h * 0.34):
                continue
            aspect = bw / float(max(1, bh))
            if aspect < 0.45 or aspect > 3.2:
                continue

            # Search for a compact car-body / underglow-LED contour directly beneath the camera pod
            sub_y1 = max(0, by + int(bh * 0.65))
            sub_y2 = min(roi_h, by + bh + max(18, int(bh * 2.55)))
            sub_x1 = max(0, bx - int(bw * 0.72))
            sub_x2 = min(roi_w, bx + bw + int(bw * 0.72))
            if sub_y2 <= sub_y1 + 4 or sub_x2 <= sub_x1 + 6:
                continue

            sub_body = body_mask[sub_y1:sub_y2, sub_x1:sub_x2]
            body_cnts, _ = cv2.findContours(sub_body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not body_cnts:
                continue

            pod_cx = bx + 0.5 * bw
            pod_bot = by + bh
            # Aggregate valid compact body contours directly beneath the pod (handles solid side/rear
            # chassis, head-on fenders, and chassis underglow LEDs beneath shadowed bodies)
            valid_area = 0.0
            ux1, uy1, ux2, uy2 = roi_w, roi_h, 0, 0
            valid_cnt = 0
            for bcnt in body_cnts:
                b_area = float(cv2.contourArea(bcnt))
                if b_area < 50.0:
                    continue
                cbx, cby, cbw, cbh = cv2.boundingRect(bcnt)
                if cbw < 6 or cbh < 5 or cbh > int(h * 0.45):
                    continue
                fill_ratio = b_area / float(max(1, cbw * cbh))
                if fill_ratio < 0.16:
                    continue
                # Must sit directly below the roof pod (tolerate shadowed rear glass / bumper above blue wheel LEDs)
                body_top_roi = sub_y1 + cby
                if body_top_roi > pod_bot + max(14, int(bh * 1.65)):
                    continue
                body_x1_roi = sub_x1 + cbx
                body_x2_roi = body_x1_roi + cbw
                body_y2_roi = body_top_roi + cbh
                valid_area += b_area
                ux1 = min(ux1, body_x1_roi)
                uy1 = min(uy1, body_top_roi)
                ux2 = max(ux2, body_x2_roi)
                uy2 = max(uy2, body_y2_roi)
                valid_cnt += 1

            if valid_cnt == 0:
                continue
            ubw = ux2 - ux1
            ubh = uy2 - uy1
            if ubw < max(10, int(bw * 0.70)) or ubw > int(w * 0.68) or ubh < 6 or ubh > int(h * 0.45):
                continue
            if valid_area < max(70.0, 0.18 * bw * bh):
                continue
            union_fill = valid_area / float(max(1, ubw * ubh))
            if union_fill < 0.12:
                continue
            if not (ux1 - 6 <= pod_cx <= ux2 + 6):
                continue

            # Full-frame bounding box of pod + actual detected SUV body contour (accurate fy2!)
            fx1 = x_left + min(bx, ux1)
            fy1 = y_top + by
            fx2 = x_left + max(bx + bw, ux2)
            fy2 = y_top + uy2
            # Must sit below the horizon on the floor plane and have compact car-like aspect ratio (reject tall pillars)
            if fy2 <= int(cy_i + 12):
                continue
            full_aspect = (fx2 - fx1) / float(max(1, fy2 - fy1))
            if full_aspect < 0.58 or full_aspect > 3.2:
                continue

            dist_est = max(0.08, min(1.8, (self.intrinsics.cam_height_m * fy) / float(max(10.0, fy2 - cy_i))))
            cx_r = 0.5 * (fx1 + fx2)
            bearing = math.atan2(cx_r - cx_i, max(1.0, fx))
            score = (valid_area * union_fill) / max(0.15, dist_est)
            if score > best_score:
                best_score = score
                best_obs = RivalObservation(
                    detected=True,
                    source="visual",
                    marker_id=None,
                    distance_m=dist_est,
                    bearing_rad=bearing,
                    right_m=dist_est * math.sin(bearing),
                    bbox_px=(fx1, fy1, fx2, fy2),
                    confidence=min(0.85, 0.42 + 0.55 * union_fill),
                )

        if best_obs is None or best_obs.bbox_px is None:
            if self._last_confirmed_rival is not None and self._visual_rival_miss_count < self.visual_rival_miss_grace:
                self._visual_rival_miss_count += 1
                prev = self._last_confirmed_rival
                return RivalObservation(
                    detected=True,
                    source=prev.source,
                    marker_id=prev.marker_id,
                    distance_m=prev.distance_m,
                    bearing_rad=prev.bearing_rad,
                    right_m=prev.right_m,
                    bbox_px=prev.bbox_px,
                    confidence=max(0.25, prev.confidence * 0.80),
                )
            self._visual_rival_streak = 0
            self._last_visual_rival_center_px = None
            self._last_confirmed_rival = None
            self._visual_rival_miss_count = 0
            return RivalObservation()

        cx_new = 0.5 * (best_obs.bbox_px[0] + best_obs.bbox_px[2])
        cy_new = 0.5 * (best_obs.bbox_px[1] + best_obs.bbox_px[3])
        if self._last_visual_rival_center_px is not None:
            prev_cx, prev_cy = self._last_visual_rival_center_px
            jump_px = math.hypot(cx_new - prev_cx, cy_new - prev_cy)
            if jump_px <= max(55.0, 0.18 * w):
                self._visual_rival_streak += 1
            else:
                self._visual_rival_streak = 1
        else:
            self._visual_rival_streak = 1
        self._last_visual_rival_center_px = (cx_new, cy_new)

        if self._visual_rival_streak < self.visual_rival_confirm_frames:
            return RivalObservation()
        self._last_confirmed_rival = best_obs
        self._visual_rival_miss_count = 0
        return best_obs

    @staticmethod
    def _check_frame_quality(image: np.ndarray) -> str | None:
        if image is None or image.size == 0 or image.ndim != 3:
            return "empty_frame"
        mean_luma = float(np.mean(image[::8, ::8]))
        if mean_luma < 4.0:
            return "black_frame"
        return None

    def _solve_single_marker_upright(
        self,
        placement: GateMarkerPlacement,
        img_corners: np.ndarray,
        K: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Solve single-marker pose using IPPE_SQUARE + upright-gate physical disambiguation."""
        s_half = 0.5 * placement.size_m
        obj_sq = np.array(
            [[-s_half, s_half, 0.0], [s_half, s_half, 0.0], [s_half, -s_half, 0.0], [-s_half, -s_half, 0.0]],
            dtype=np.float64,
        )
        img_pts = img_corners.reshape(4, 2).astype(np.float64)

        r_m2g = _R_MARKER_TO_GATE_FRONT if placement.side == "front" else _R_MARKER_TO_GATE_BACK
        center_m = np.array(placement.center_3d_m, dtype=np.float64)

        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        try:
            retval, rvecs, tvecs, reproj = cv2.solvePnPGeneric(
                obj_sq, img_pts, K, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if retval > 0:
                for rv, tv, err in zip(rvecs, tvecs, reproj):
                    if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
                        continue
                    t_mc = tv.reshape(3)
                    if t_mc[2] <= 0.03 or t_mc[2] > 6.0:
                        continue
                    r_mc, _ = cv2.Rodrigues(rv)
                    r_gc = r_mc @ r_m2g.T
                    t_gc = t_mc - (r_gc @ center_m)
                    # Gate +gz axis (col 2 of r_gc) must point vertically UP in unpitched camera (yc0 ≈ -1)
                    gz_cam0 = self._r_pitch_t @ r_gc[:, 2]
                    up_score = -float(gz_cam0[1])  # +1.0 = perfectly upright
                    # Reject markers lying flat on the floor (hallucinated floor tiles/scuffs)
                    if up_score < 0.72:
                        continue
                    # Reject high reprojection error candidates (> 2.5 px RMS)
                    reproj_err = (float(err[0]) if np.ndim(err) > 0 else float(err)) * math.sqrt(2.0)
                    if reproj_err > 2.5:
                        continue
                    # Reject markers at non-physical heights above the floor (chairs/doors/below floor)
                    t_mc_cam0 = self._r_pitch_t @ t_mc
                    z_est = self.intrinsics.cam_height_m - float(t_mc_cam0[1])
                    if not (0.01 <= z_est <= 0.22):
                        continue
                    # Floor-plane consistency: gate origin (z_world=0) sits cam_height_m below camera (yc0 ≈ +cam_height_m)
                    t_gc_cam0 = self._r_pitch_t @ t_gc
                    floor_err = abs(float(t_gc_cam0[1]) - self.intrinsics.cam_height_m)
                    # Strongly prefer upright, floor-grounded solution (eliminates planar flip ambiguity!)
                    score = up_score * 10.0 - 2.5 * min(0.25, floor_err) - 0.15 * reproj_err
                    candidates.append((score, r_gc, t_gc))
        except cv2.error:
            pass

        if not candidates:
            ok, rv, tv = cv2.solvePnP(obj_sq, img_pts, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
                return None
            t_mc = tv.reshape(3)
            if t_mc[2] <= 0.03 or t_mc[2] > 6.0:
                return None
            r_mc, _ = cv2.Rodrigues(rv)
            r_gc = r_mc @ r_m2g.T
            t_gc = t_mc - (r_gc @ center_m)
            gz_cam0 = self._r_pitch_t @ r_gc[:, 2]
            if -float(gz_cam0[1]) < 0.72:
                return None
            t_mc_cam0 = self._r_pitch_t @ t_mc
            z_est = self.intrinsics.cam_height_m - float(t_mc_cam0[1])
            if not (0.01 <= z_est <= 0.22):
                return None
            proj, _ = cv2.projectPoints(obj_sq, rv, tv, K, dist_coeffs)
            rms_err = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - img_pts) ** 2, axis=1))))
            if rms_err > 2.5:
                return None
            return r_gc, t_gc

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_r, best_t = candidates[0]
        return best_r, best_t

    def _estimate_gate_observation(
        self,
        gate_number: int,
        side: GateSide,
        detections: list[tuple[GateMarkerPlacement, np.ndarray]],
        K: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> GateObservation | None:
        """Fuse all detected markers on one side of a gate via upright-initialized multi-marker solvePnP."""
        # Prefer largest / closest marker as initial pose seed
        detections_sorted = sorted(
            detections,
            key=lambda d: float(cv2.contourArea(d[1].reshape(4, 2).astype(np.float32))),
            reverse=True,
        )

        init_pose = None
        for placement, corners in detections_sorted:
            init_pose = self._solve_single_marker_upright(placement, corners, K, dist_coeffs)
            if init_pose is not None:
                break
        if init_pose is None:
            return None

        r_gc, t_gc = init_pose

        # Refine with multi-marker solvePnP across the wide pillar baseline when 2+ markers are visible!
        if len(detections_sorted) >= 2:
            obj_all = np.vstack(
                [np.asarray(p.corners_3d_local_m(), dtype=np.float64) for p, _ in detections_sorted]
            )
            img_all = np.vstack([c.reshape(4, 2).astype(np.float64) for _, c in detections_sorted])
            rvec_init, _ = cv2.Rodrigues(r_gc)
            tvec_init = t_gc.reshape(3, 1).copy()
            try:
                ok, rv_ref, tv_ref = cv2.solvePnP(
                    obj_all,
                    img_all,
                    K,
                    dist_coeffs,
                    rvec=rvec_init,
                    tvec=tvec_init,
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok and np.all(np.isfinite(rv_ref)) and np.all(np.isfinite(tv_ref)):
                    r_ref, _ = cv2.Rodrigues(rv_ref)
                    t_ref = tv_ref.reshape(3)
                    gz_cam0 = self._r_pitch_t @ r_ref[:, 2]
                    # Accept refined multi-marker pose if upright and physically in front of camera
                    if (-float(gz_cam0[1]) > 0.70) and (0.04 < float(t_ref[2]) < 5.0):
                        r_gc, t_gc = r_ref, t_ref
            except cv2.error:
                pass

        # Convert gate-local origin (0,0,0) and +gy forward vector into horizontal car body frame
        t_cam0 = self._r_pitch_t @ t_gc
        g_fwd_cam0 = self._r_pitch_t @ r_gc[:, 1]
        rel_gate_yaw = math.atan2(float(g_fwd_cam0[0]), float(g_fwd_cam0[2]))

        # Stabilize single-marker pillar-to-center lever arm when planar yaw flips steeply (>58 deg)
        if len(detections_sorted) == 1 and abs(rel_gate_yaw) > math.radians(58.0):
            sole_placement, _ = detections_sorted[0]
            center_m = np.array(sole_placement.center_3d_m, dtype=np.float64)
            t_mc_cam0 = self._r_pitch_t @ (t_gc + r_gc @ center_m)
            clamped_yaw = max(-math.radians(55.0), min(math.radians(55.0), rel_gate_yaw))
            # Gate local +gx (right) in car horizontal frame is (fwd=-sin(yaw), right=cos(yaw))
            gx_offset = float(center_m[0])
            forward_m = float(t_mc_cam0[2]) - gx_offset * (-math.sin(clamped_yaw))
            right_m = float(t_mc_cam0[0]) - gx_offset * math.cos(clamped_yaw)
            rel_gate_yaw = clamped_yaw
        else:
            forward_m = float(t_cam0[2])
            right_m = float(t_cam0[0])

        if forward_m <= 0.02 or forward_m > 5.0:
            return None

        dist_m = math.hypot(forward_m, right_m)
        bearing_rad = math.atan2(right_m, forward_m)

        # Project gate opening center (0, 0, pillar_marker_center_z) into image pixels for HUD targeting
        target_local = np.array([0.0, 0.0, self.spec.aruco.pillar_marker_center_z_mm / 1000.0], dtype=np.float64)
        p_cam = r_gc @ target_local + t_gc
        if p_cam[2] > 0.02:
            uv = K @ (p_cam / p_cam[2])
            center_px = (float(uv[0]), float(uv[1]))
        else:
            all_pts = np.vstack([c.reshape(4, 2) for _, c in detections_sorted])
            center_px = (float(np.mean(all_pts[:, 0])), float(np.mean(all_pts[:, 1])))

        all_corners = np.vstack([c.reshape(4, 2) for _, c in detections_sorted])
        bbox_px = (
            int(math.floor(float(np.min(all_corners[:, 0])))),
            int(math.floor(float(np.min(all_corners[:, 1])))),
            int(math.ceil(float(np.max(all_corners[:, 0])))),
            int(math.ceil(float(np.max(all_corners[:, 1])))),
        )

        # Confidence increases with multi-marker baseline and decreases gracefully at long range
        marker_bonus = 0.55 if len(detections_sorted) == 1 else 0.85 if len(detections_sorted) == 2 else 1.0
        dist_factor = max(0.25, min(1.0, 1.15 - 0.35 * dist_m))
        confidence = max(0.1, min(1.0, marker_bonus * dist_factor))

        return GateObservation(
            gate_number=gate_number,
            side=side,
            marker_ids=tuple(p.marker_id for p, _ in detections_sorted),
            forward_m=forward_m,
            right_m=right_m,
            distance_m=dist_m,
            bearing_rad=bearing_rad,
            rel_gate_yaw_rad=rel_gate_yaw,
            center_px=center_px,
            bbox_px=bbox_px,
            marker_corners_px=tuple(c.reshape(4, 2).astype(np.float32) for _, c in detections_sorted),
            confidence=confidence,
        )

    def _detect_traffic_light(
        self,
        image: np.ndarray,
        anchor_corners: np.ndarray | None,
    ) -> TrafficLightObservation:
        """Scan the traffic-light lamp housing below ArUco #60 using stable affine vectors + hue-gated scoring."""
        if anchor_corners is None:
            self._green_streak = 0
            return TrafficLightObservation(anchor_detected=False, debounced_color=self._last_light_color)

        pts = anchor_corners.reshape(4, 2).astype(np.float32)
        tl, tr, br, bl = pts[0], pts[1], pts[2], pts[3]
        # Averaged affine basis is far more robust than 8-DOF homography on tiny (~13 px) #60 markers
        top_mid = 0.5 * (tl + tr)
        right_vec = 0.5 * ((tr - tl) + (br - bl))
        down_vec = 0.5 * ((bl - tl) + (br - tr))
        side_px = 0.5 * (float(np.linalg.norm(right_vec)) + float(np.linalg.norm(down_vec)))

        h_img, w_img = image.shape[:2]
        # Enlarged vertical slot windows across the lamp housing (v in [1.30..3.40]) tolerate slight phone tilt,
        # while hue-gated scoring guarantees a bright green halo can never win the yellow slot!
        lamp_slot_specs: tuple[tuple[DetectedLightColor, float, float, float], ...] = (
            ("red", 1.69, 1.30, 2.08),
            ("yellow", 2.31, 1.92, 2.70),
            ("green", 2.93, 2.48, 3.40),
        )
        lamp_names: tuple[DetectedLightColor, ...] = ("red", "yellow", "green")
        lamp_centers: dict[str, tuple[int, int]] = {}
        lamp_scores: dict[str, float] = {}
        lamp_color_energies: dict[str, float] = {}
        min_half_px = max(3, int(round(side_px * 0.22)))

        for name, v_nom, v_start, v_end in lamp_slot_specs:
            center_pt = top_mid + v_nom * down_vec
            cx, cy = int(round(float(center_pt[0]))), int(round(float(center_pt[1])))
            lamp_centers[name] = (cx, cy)

            # Build slot quad spanning horizontal lamp width (u in [0.20, 0.80]) and vertical slot [v_start, v_end]
            slot_pts = np.array(
                [
                    top_mid - 0.30 * right_vec + v_start * down_vec,
                    top_mid + 0.30 * right_vec + v_start * down_vec,
                    top_mid + 0.30 * right_vec + v_end * down_vec,
                    top_mid - 0.30 * right_vec + v_end * down_vec,
                ],
                dtype=np.float32,
            )
            x1 = max(0, min(cx - min_half_px, int(math.floor(float(np.min(slot_pts[:, 0]))))))
            y1 = max(0, min(cy - min_half_px, int(math.floor(float(np.min(slot_pts[:, 1]))))))
            x2 = min(w_img, max(cx + min_half_px + 1, int(math.ceil(float(np.max(slot_pts[:, 0])))) + 1))
            y2 = min(h_img, max(cy + min_half_px + 1, int(math.ceil(float(np.max(slot_pts[:, 1])))) + 1))
            if x2 <= x1 + 1 or y2 <= y1 + 1:
                lamp_scores[name] = 0.0
                lamp_color_energies[name] = 0.0
                continue

            patch = image[y1:y2, x1:x2]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            h_ch = hsv[:, :, 0].astype(np.float32)
            s_ch = hsv[:, :, 1].astype(np.float32) / 255.0
            v_ch = hsv[:, :, 2].astype(np.float32) / 255.0

            if name == "red":
                hue_match = ((h_ch <= 14.0) | (h_ch >= 165.0)).astype(np.float32)
            elif name == "yellow":
                hue_match = ((h_ch >= 15.0) & (h_ch <= 40.0)).astype(np.float32)
            else:  # green
                hue_match = ((h_ch >= 42.0) & (h_ch <= 95.0)).astype(np.float32)

            matched_energy = hue_match * s_ch * v_ch
            color_energy = float(np.mean(matched_energy))
            hue_peak = float(np.percentile(matched_energy, 92))
            hue_frac = float(np.mean((hue_match > 0.5) & (s_ch > 0.20) & (v_ch > 0.25)))
            bright_peak = float(np.percentile(v_ch, 90))

            # Gate bright_peak strictly by local hue overlap so an adjacent glowing lamp (e.g. green halo)
            # can NEVER earn brightness credit in the wrong color slot (e.g. yellow)!
            lamp_color_energies[name] = color_energy
            if color_energy >= 0.035 and hue_frac >= 0.03:
                hue_gate = min(1.0, hue_frac / 0.10)
                lamp_scores[name] = (bright_peak * hue_gate) * 0.40 + color_energy * 1.45 + hue_peak * 0.35
            else:
                lamp_scores[name] = color_energy * 1.45

        best_color = max(lamp_names, key=lambda n: lamp_scores[n])
        sorted_scores = sorted(lamp_scores.values(), reverse=True)
        best_score = sorted_scores[0]
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

        raw_color: DetectedLightColor
        if best_score > 0.30 and (best_score - second_score) > 0.10 and lamp_color_energies[best_color] >= 0.035:
            raw_color = best_color
        else:
            raw_color = "unknown"

        if raw_color == "green":
            self._green_streak += 1
        elif raw_color in ("red", "yellow"):
            self._green_streak = 0

        if raw_color != "unknown":
            self._last_light_color = raw_color

        green_confirmed = self._green_streak >= self.green_debounce_frames
        debounced: DetectedLightColor = "green" if green_confirmed else (
            raw_color if raw_color in ("red", "yellow") else self._last_light_color
        )

        return TrafficLightObservation(
            anchor_detected=True,
            raw_color=raw_color,
            debounced_color=debounced,
            green_confirmed=green_confirmed,
            anchor_corners_px=pts,
            lamp_centers_px=lamp_centers,
            lamp_scores={k: round(v, 3) for k, v in lamp_scores.items()},
        )

    def process(
        self,
        frame: Frame,
        *,
        target_gate: int | None = 1,
        detect_rival: bool = True,
    ) -> GatePerceptionState:
        """Detect all visible ArUco gates + Gate 1 traffic light (+ optional rival in race mode) in a single BGR Frame."""
        reason = self._check_frame_quality(frame.image)
        if reason is not None:
            return GatePerceptionState(
                is_valid=False,
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                rejection_reason=reason,
            )

        K, dist_coeffs = self.intrinsics.scaled_for(frame.width, frame.height)
        motion_score = self._compute_motion_score(frame.image)
        corners_list, ids, _ = self._detector.detectMarkers(frame.image)

        grouped: dict[tuple[int, GateSide], list[tuple[GateMarkerPlacement, np.ndarray]]] = {}
        marker_mask_rects: list[tuple[int, int, int, int, bool]] = []
        tl_anchor_corners: np.ndarray | None = None
        rival_aruco: tuple[int, np.ndarray] | None = None
        tl_anchor_id = self.spec.aruco.traffic_light_anchor_id
        rival_ids = (self.spec.aruco.rival_car_1_id, self.spec.aruco.rival_car_2_id)

        if ids is not None and len(ids) > 0:
            for c_arr, id_arr in zip(corners_list, ids):
                mid = int(id_arr[0])
                if mid == tl_anchor_id:
                    tl_anchor_corners = c_arr
                    continue
                if mid in rival_ids:
                    rival_aruco = (mid, c_arr)
                    continue
                placement = self._marker_table.get(mid)
                if placement is None:
                    continue
                if not _is_valid_gate_marker_quad(c_arr):
                    continue
                grouped.setdefault((placement.gate_number, placement.side), []).append((placement, c_arr))
                pts_m = c_arr.reshape(4, 2)
                extend_floor = placement.position in ("left_pillar", "right_pillar")
                marker_mask_rects.append(
                    (
                        int(math.floor(float(np.min(pts_m[:, 0])))),
                        int(math.floor(float(np.min(pts_m[:, 1])))),
                        int(math.ceil(float(np.max(pts_m[:, 0])))),
                        int(math.ceil(float(np.max(pts_m[:, 1])))),
                        extend_floor,
                    )
                )

        # Fast anti-bloom fallback pass for smartphone ArUco #60 when waiting on Gate 1
        if target_gate == 1 and tl_anchor_corners is None:
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            darkened = cv2.LUT(gray, self._tl_gamma_lut)
            fb_corners, fb_ids, _ = self._tl_fallback_detector.detectMarkers(darkened)
            if fb_ids is not None and len(fb_ids) > 0:
                for c_arr, id_arr in zip(fb_corners, fb_ids):
                    if int(id_arr[0]) == tl_anchor_id:
                        tl_anchor_corners = c_arr
                        break

        observations: list[GateObservation] = []
        for (g_num, side), dets in grouped.items():
            obs = self._estimate_gate_observation(g_num, side, dets, K, dist_coeffs)
            if obs is not None:
                observations.append(obs)

        # Sort observations deterministically: target gate first, then by distance
        observations.sort(key=lambda o: (0 if o.gate_number == target_gate else 1, o.distance_m, o.gate_number))

        target_obs: GateObservation | None = None
        if target_gate is not None:
            # Prefer front observation of target gate if both ever appeared
            for o in observations:
                if o.gate_number == target_gate and o.side == "front":
                    target_obs = o
                    break
            if target_obs is None:
                for o in observations:
                    if o.gate_number == target_gate:
                        target_obs = o
                        break

        tl_obs = self._detect_traffic_light(frame.image, tl_anchor_corners)
        if detect_rival:
            rival_obs = self._detect_rival_car(
                frame.image, rival_aruco, marker_mask_rects, tl_anchor_corners, K, dist_coeffs
            )
        else:
            self._visual_rival_streak = 0
            self._last_visual_rival_center_px = None
            rival_obs = RivalObservation()

        return GatePerceptionState(
            is_valid=True,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            observations=tuple(observations),
            target_observation=target_obs,
            traffic_light=tl_obs,
            rival=rival_obs,
            motion_score=motion_score,
        )
