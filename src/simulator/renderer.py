"""Fast perspective FPV camera renderer with classroom horizon backdrop and realism noise."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.simulator.track import Track


@dataclass(frozen=True)
class CameraConfig:
    """FPV camera geometry calibrated from real mini RC car videos (H=3 cm, ~88 deg H-FOV, horizon ~51%)."""

    width: int = 640
    height: int = 360
    fov_h_deg: float = 88.0   # Computed from real 90-deg turn shift (~521 px / (pi/2) -> f=331.5 px)
    cam_height_m: float = 0.03  # 3.0 cm measured camera lens center height above floor
    pitch_deg: float = -0.8   # Nearly level, horizon sits at ~51.3% of frame height (measured 50.6-51.4%)
    roll_deg: float = 0.0


@dataclass(frozen=True)
class NoiseConfig:
    """Realistic FPV camera softness, motion blur, and sensor noise matching real RTSP footage."""

    lens_blur_sigma: float = 0.55    # Matches real 640x360 RTSP road Laplacian variance (~350-450 vs ~1380 sharp)
    motion_blur_scale: float = 1.5   # Horizontal turn blur proportional to |yaw_rate|
    brightness_jitter: float = 0.02  # Subtle +/-2% auto-exposure flicker
    gaussian_noise_std: float = 2.0  # Subtle CMOS/H.264 grain
    black_frame_prob: float = 0.0    # Probability of emitting a corrupted all-black frame
    roll_jitter_deg: float = 0.0     # Subtle mat ripple / bump roll jitter


class FpvRenderer:
    """Projects a 2D high-res Track mat into a realistic FPV camera frame via exact homography."""

    def __init__(
        self,
        camera: CameraConfig | None = None,
        noise: NoiseConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.camera = camera or CameraConfig()
        self.noise = noise or NoiseConfig()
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

        # Horizon row for zero roll: v_h = cy - fy * tan(pitch)
        pitch_rad = math.radians(self.camera.pitch_deg)
        self.horizon_y = int(round(self.cy - self.fy * math.tan(pitch_rad)))
        self.horizon_y = max(1, min(h - 2, self.horizon_y))

        self._pano = self._build_classroom_panorama(pano_w=1920, pano_h=self.horizon_y + 24)
        self._noise_pool: list[np.ndarray] = []
        if self.noise.gaussian_noise_std > 0.0:
            for _ in range(8):
                n = np.round(self._rng.normal(0.0, self.noise.gaussian_noise_std, size=(h, w, 3))).astype(np.int16)
                self._noise_pool.append(n)

    @staticmethod
    def _build_classroom_panorama(pano_w: int, pano_h: int) -> np.ndarray:
        """Create a seamless 360-degree indoor lecture-hall backdrop above the horizon."""
        pano = np.full((pano_h, pano_w, 3), (156, 166, 174), dtype=np.uint8)  # Warm beige wall

        # Soft ceiling gradient at top
        ceil_h = max(10, int(pano_h * 0.28))
        for y in range(ceil_h):
            t = y / max(1, ceil_h)
            val = int(130 + 30 * t)
            pano[y, :] = (val - 10, val, val + 6)

        # Periodic fluorescent ceiling lights
        for x in range(40, pano_w, 160):
            cv2.rectangle(pano, (x, 8), (x + 48, 22), (235, 240, 242), thickness=-1)

        # Periodic wooden acoustic wall panels (seen in the real classroom footage)
        panel_top = int(pano_h * 0.26)
        panel_bot = int(pano_h * 0.78)
        for x in range(80, pano_w, 240):
            cv2.rectangle(pano, (x, panel_top), (x + 56, panel_bot), (78, 108, 148), thickness=-1)
            cv2.rectangle(pano, (x, panel_top), (x + 56, panel_bot), (48, 60, 74), thickness=2)

        # Classroom desk/wall baseboard strip right above the floor horizon
        rail_top = int(pano_h * 0.78)
        cv2.rectangle(pano, (0, rail_top), (pano_w, pano_h), (82, 108, 134), thickness=-1)
        cv2.line(pano, (0, rail_top), (pano_w, rail_top), (54, 66, 78), thickness=2)
        return pano

    def _compute_homography(
        self,
        track: Track,
        car_x: float,
        car_y: float,
        heading: float,
        roll_rad: float,
    ) -> np.ndarray:
        """Compute exact 3x3 homography mapping top-down mat pixels (u_m, v_m) -> FPV (u, v)."""
        # Mat pixel -> world meters on floor plane (z=0)
        inv_ppm = 1.0 / track.ppm
        t_mat_to_world = np.array(
            [
                [inv_ppm, 0.0, track.x_min],
                [0.0, inv_ppm, track.y_min],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # World floor point (X, Y, 1) -> unpitched camera coordinates (xc0, yc0, zc0)
        c = math.cos(heading)
        s = math.sin(heading)
        t_world_to_cam0 = np.array(
            [
                [-s, c, s * car_x - c * car_y],
                [0.0, 0.0, self.camera.cam_height_m],
                [c, s, -c * car_x - s * car_y],
            ],
            dtype=np.float64,
        )

        # Pitch around camera X axis (positive = nose down)
        p = math.radians(self.camera.pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        r_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )

        # Roll around camera Z axis
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        r_roll = np.array(
            [
                [cr, -sr, 0.0],
                [sr, cr, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        return self.K @ r_roll @ r_pitch @ t_world_to_cam0 @ t_mat_to_world

    def _apply_noise(self, img: np.ndarray, yaw_rate_rps: float) -> np.ndarray:
        """Apply optional motion blur, exposure jitter, and sensor noise."""
        if self.noise.black_frame_prob > 0.0 and self._rng.random() < self.noise.black_frame_prob:
            return np.zeros_like(img)

        out = img
        if self.noise.lens_blur_sigma > 0.0:
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=self.noise.lens_blur_sigma, sigmaY=self.noise.lens_blur_sigma)

        if self.noise.motion_blur_scale > 0.0:
            ksize = int(round(abs(yaw_rate_rps) * self.noise.motion_blur_scale))
            if ksize >= 3:
                if ksize % 2 == 0:
                    ksize += 1
                ksize = min(ksize, 31)
                kernel = np.zeros((1, ksize), dtype=np.float32)
                kernel[0, :] = 1.0 / ksize
                out = cv2.filter2D(out, -1, kernel)

        if self.noise.brightness_jitter > 0.0:
            gain = 1.0 + float(self._rng.uniform(-self.noise.brightness_jitter, self.noise.brightness_jitter))
            out = np.clip(out.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

        if self._noise_pool:
            noise = self._noise_pool[int(self._rng.integers(0, len(self._noise_pool)))]
            out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return out

    def render(
        self,
        track: Track,
        car_x: float,
        car_y: float,
        heading: float,
        yaw_rate_rps: float = 0.0,
    ) -> np.ndarray:
        """Render a single BGR FPV camera image of the track from the car's roof mount."""
        w, h = self.camera.width, self.camera.height
        roll_deg = self.camera.roll_deg
        if self.noise.roll_jitter_deg > 0.0:
            roll_deg += float(self._rng.uniform(-self.noise.roll_jitter_deg, self.noise.roll_jitter_deg))
        roll_rad = math.radians(roll_deg)

        mat = track.get_mat_image()
        homography = self._compute_homography(track, car_x, car_y, heading, roll_rad)
        fpv = cv2.warpPerspective(
            mat,
            homography,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=track.floor_border_bgr(),
        )

        # Paste rotating indoor classroom backdrop above the horizon line (masks behind-camera warp)
        pano_h, pano_w = self._pano.shape[:2]
        offset_x = int(((heading % (2.0 * math.pi)) / (2.0 * math.pi)) * pano_w) % pano_w
        if offset_x + w <= pano_w:
            sky = self._pano[: self.horizon_y, offset_x : offset_x + w]
        else:
            first = pano_w - offset_x
            sky = np.hstack([self._pano[: self.horizon_y, offset_x:], self._pano[: self.horizon_y, : w - first]])

        if abs(roll_deg) < 0.05:
            fpv[: self.horizon_y, :] = sky
        else:
            # Tilted horizon mask when camera rolls
            xs = np.arange(w, dtype=np.float32) - self.cx
            horizon_curve = self.horizon_y + xs * math.tan(roll_rad)
            ys = np.arange(h, dtype=np.float32)[:, None]
            sky_full = np.zeros_like(fpv)
            sky_full[: self.horizon_y, :] = sky
            sky_full[self.horizon_y :, :] = sky[-1:, :]
            mask = ys < horizon_curve[None, :]
            fpv[mask] = sky_full[mask]

        return self._apply_noise(fpv, yaw_rate_rps=yaw_rate_rps)
