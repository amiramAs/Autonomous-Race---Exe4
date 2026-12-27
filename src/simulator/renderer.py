"""Fast perspective FPV camera renderer with 3D world props, realistic indoor optics, and sensor noise."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.simulator.track import Track
from src.simulator.world_props import WorldScenery, generate_world_scenery, render_world_scenery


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
    """Realistic FPV camera optics, depth blur, glare, shadows, and RTSP sensor noise."""

    lens_blur_sigma: float = 0.45       # Base lens softness
    distance_blur_sigma: float = 1.65   # Progressive extra defocus/bitrate blur toward the horizon
    motion_blur_scale: float = 1.5      # Horizontal turn blur proportional to |yaw_rate|
    glare_intensity: float = 0.26       # Overhead fluorescent specular glare on floor + ceiling bloom
    shadow_intensity: float = 0.13      # Soft uneven indoor room shadows cast across the track
    vignette_strength: float = 0.20     # Wide-angle FPV lens corner darkening (real footage: 15-28%)
    barrel_distortion_k1: float = -0.10 # Subtle wide-angle fisheye barrel distortion
    chroma_compression: float = 0.35    # Subtle 4:2:0 RTSP chroma softness / color bleed
    brightness_jitter: float = 0.02     # Subtle +/-2% auto-exposure flicker
    gaussian_noise_std: float = 2.0     # Subtle CMOS/H.264 grain
    black_frame_prob: float = 0.0       # Probability of emitting a corrupted all-black frame
    roll_jitter_deg: float = 0.35       # Subtle mat ripple / chassis vibration roll jitter


class FpvRenderer:
    """Projects a 2D high-res Track mat + 3D randomized scenery into a realistic FPV camera frame."""

    def __init__(
        self,
        camera: CameraConfig | None = None,
        noise: NoiseConfig | None = None,
        seed: int | None = None,
        enable_world_props: bool = True,
    ) -> None:
        self.camera = camera or CameraConfig()
        self.noise = noise or NoiseConfig()
        self.enable_world_props = bool(enable_world_props)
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
        self._scenery_cache: dict[int, WorldScenery] = {}
        self._noise_pool: list[np.ndarray] = []
        if self.noise.gaussian_noise_std > 0.0:
            for _ in range(8):
                n = np.round(self._rng.normal(0.0, self.noise.gaussian_noise_std, size=(h, w, 3))).astype(np.int16)
                self._noise_pool.append(n)

        # Precompute radial vignette field (2D float32) and fuse it with depth-blur SIMD uint8 maps!
        vig_2d = np.ones((h, w), dtype=np.float32)
        self._has_vignette = self.noise.vignette_strength > 0.0
        if self._has_vignette:
            nx = (np.arange(w, dtype=np.float32) - self.cx) / max(1.0, self.cx)
            ny = (np.arange(h, dtype=np.float32) - self.cy) / max(1.0, self.cy)
            r2 = (nx[None, :] ** 2) + (ny[:, None] ** 2)
            vig_2d = np.clip(1.0 - float(self.noise.vignette_strength) * 0.5 * r2, 0.55, 1.0)

        self._depth_sharp_u8: np.ndarray | None = None
        self._depth_blur_u8: np.ndarray | None = None
        self._vignette_u8: np.ndarray | None = None
        if self.noise.distance_blur_sigma > 0.05:
            ys = np.arange(h, dtype=np.float32)
            near_y = h * 0.88
            far_y = float(self.horizon_y) + h * 0.04
            t = np.clip((near_y - ys) / max(1.0, near_y - far_y), 0.0, 1.0)
            w_curve = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
            w_curve[: self.horizon_y] = 0.85
            # Fuse vignette directly into depth-blur weights so BOTH run in one single SIMD pass!
            blur_u8 = np.round(w_curve[:, None] * vig_2d * 255.0).astype(np.uint8)
            sharp_u8 = np.round((1.0 - w_curve[:, None]) * vig_2d * 255.0).astype(np.uint8)
            self._depth_blur_u8 = cv2.cvtColor(blur_u8, cv2.COLOR_GRAY2BGR)
            self._depth_sharp_u8 = cv2.cvtColor(sharp_u8, cv2.COLOR_GRAY2BGR)
        elif self._has_vignette:
            vig_u8 = np.round(vig_2d * 255.0).astype(np.uint8)
            self._vignette_u8 = cv2.cvtColor(vig_u8, cv2.COLOR_GRAY2BGR)

        # Precompute fixed-point (CV_16SC2) wide-angle barrel distortion remap LUT (2x faster than float32!)
        self._barrel_map1: np.ndarray | None = None
        self._barrel_map2: np.ndarray | None = None
        k1 = float(self.noise.barrel_distortion_k1)
        if abs(k1) > 1e-4:
            xs = (np.arange(w, dtype=np.float32) - self.cx) / max(1.0, self.cx)
            ys = (np.arange(h, dtype=np.float32) - self.cy) / max(1.0, self.cy)
            gx, gy = np.meshgrid(xs, ys)
            r2 = gx * gx + gy * gy
            edge_scale = 1.0 / (1.0 + k1 * 1.15) if k1 < 0 else 1.0
            factor = (1.0 + k1 * r2) * edge_scale
            map_x = (gx * factor * self.cx + self.cx).astype(np.float32)
            map_y = (gy * factor * self.cy + self.cy).astype(np.float32)
            self._barrel_map1, self._barrel_map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    def get_scenery(self, track: Track) -> WorldScenery:
        """Return cached randomized 3D scenery for a Track, generating it lazily on first use."""
        key = id(track)
        scenery = self._scenery_cache.get(key)
        if scenery is None:
            scenery = generate_world_scenery(track, self._rng)
            self._scenery_cache[key] = scenery
        return scenery

    def randomize_scenery(self, track: Track) -> WorldScenery:
        """Generate and store a fresh random layout of 3D props, lights, and shadows around the track."""
        scenery = generate_world_scenery(track, self._rng)
        self._scenery_cache[id(track)] = scenery
        return scenery

    @staticmethod
    def _build_classroom_panorama(pano_w: int, pano_h: int) -> np.ndarray:
        """Create a realistic 360-degree indoor lab/lecture-hall backdrop above the horizon."""
        pano = np.full((pano_h, pano_w, 3), (168, 174, 178), dtype=np.uint8)  # Warm indoor off-white wall

        # Soft ceiling gradient at top
        ceil_h = max(10, int(pano_h * 0.30))
        for y in range(ceil_h):
            t = y / max(1, ceil_h)
            val = int(126 + 38 * t)
            pano[y, :] = (val - 6, val, val + 4)

        # Bright fluorescent ceiling light panels with soft bloom halo
        for x in range(45, pano_w, 165):
            cv2.rectangle(pano, (x - 8, 4), (x + 62, 26), (195, 202, 206), thickness=-1)
            cv2.rectangle(pano, (x, 8), (x + 54, 22), (242, 248, 252), thickness=-1)

        # Periodic wooden acoustic panels, framed wall posters, monitors, and a bright doorway
        panel_top = int(pano_h * 0.28)
        panel_bot = int(pano_h * 0.80)
        for i, x in enumerate(range(70, pano_w, 220)):
            if i % 4 == 1:
                # Bright lab doorway (like real classroom footage)
                cv2.rectangle(pano, (x, panel_top - 4), (x + 76, pano_h), (78, 92, 114), thickness=-1)
                cv2.rectangle(pano, (x + 6, panel_top + 2), (x + 70, pano_h), (235, 242, 248), thickness=-1)
            elif i % 4 == 2:
                # Wall-mounted dark lab monitor / whiteboard
                cv2.rectangle(pano, (x, panel_top + 10), (x + 92, panel_top + 62), (48, 52, 58), thickness=-1)
                cv2.rectangle(pano, (x + 3, panel_top + 13), (x + 89, panel_top + 59), (66, 72, 82), thickness=-1)
            elif i % 4 == 3:
                # Colorful wall poster + cabinet underneath
                cv2.rectangle(pano, (x + 8, panel_top + 6), (x + 64, panel_top + 58), (88, 112, 178), thickness=-1)
                cv2.rectangle(pano, (x + 14, panel_top + 14), (x + 42, panel_top + 48), (118, 186, 212), thickness=-1)
                cv2.rectangle(pano, (x + 8, panel_top + 6), (x + 64, panel_top + 58), (54, 62, 72), thickness=2)
            else:
                # Wooden acoustic wall panel
                cv2.rectangle(pano, (x, panel_top), (x + 52, panel_bot), (84, 112, 148), thickness=-1)
                cv2.rectangle(pano, (x, panel_top), (x + 52, panel_bot), (52, 64, 78), thickness=2)

        # Classroom baseboard strip right above the floor horizon
        rail_top = int(pano_h * 0.82)
        cv2.rectangle(pano, (0, rail_top), (pano_w, pano_h), (104, 114, 124), thickness=-1)
        cv2.line(pano, (0, rail_top), (pano_w, rail_top), (64, 72, 82), thickness=2)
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
        """Apply realistic FPV barrel distortion, depth blur, motion blur, chroma softness, vignette & noise."""
        if self.noise.black_frame_prob > 0.0 and self._rng.random() < self.noise.black_frame_prob:
            return np.zeros_like(img)

        out = img

        # 1. Wide-angle FPV barrel distortion (fixed-point CV_16SC2 LUT)
        if self._barrel_map1 is not None and self._barrel_map2 is not None:
            out = cv2.remap(
                out,
                self._barrel_map1,
                self._barrel_map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # 2. Compute auto-exposure flicker gain once
        gain = 1.0
        if self.noise.brightness_jitter > 0.0:
            gain += float(self._rng.uniform(-self.noise.brightness_jitter, self.noise.brightness_jitter))

        # 3. Fused progressive distance blur + lens vignette + brightness jitter (pure C++ SIMD!)
        if self._depth_blur_u8 is not None and self._depth_sharp_u8 is not None:
            k_far = max(3, int(round(self.noise.distance_blur_sigma * 4.0)) | 1)
            far_blur = cv2.GaussianBlur(
                out,
                (k_far, k_far),
                sigmaX=self.noise.distance_blur_sigma,
                sigmaY=self.noise.distance_blur_sigma,
            )
            scale_g = gain / 255.0
            sharp_part = cv2.multiply(out, self._depth_sharp_u8, scale=scale_g)
            blur_part = cv2.multiply(far_blur, self._depth_blur_u8, scale=scale_g)
            out = cv2.add(sharp_part, blur_part)
        elif self._vignette_u8 is not None:
            out = cv2.multiply(out, self._vignette_u8, scale=gain / 255.0)
        elif abs(gain - 1.0) > 1e-4:
            out = cv2.convertScaleAbs(out, alpha=gain, beta=0.0)

        # 4. Base lens softness
        if self.noise.lens_blur_sigma > 0.0:
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=self.noise.lens_blur_sigma, sigmaY=self.noise.lens_blur_sigma)

        # 5. Horizontal turn motion blur (O(1) separable box blur!)
        if self.noise.motion_blur_scale > 0.0:
            ksize = int(round(abs(yaw_rate_rps) * self.noise.motion_blur_scale))
            if ksize >= 3:
                if ksize % 2 == 0:
                    ksize += 1
                ksize = min(ksize, 31)
                out = cv2.blur(out, (ksize, 1))

        # 6. Native C++ SIMD 4:2:0 RTSP chroma subsampling (matches H.264 YUV420p)
        if self.noise.chroma_compression > 0.05 and (out.shape[0] % 2 == 0) and (out.shape[1] % 2 == 0):
            yuv = cv2.cvtColor(out, cv2.COLOR_BGR2YUV_I420)
            out = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

        # 7. CMOS / H.264 sensor grain
        if self._noise_pool:
            noise = self._noise_pool[int(self._rng.integers(0, len(self._noise_pool)))]
            out = cv2.add(out, noise, dtype=cv2.CV_8U)

        return out

    def render(
        self,
        track: Track,
        car_x: float,
        car_y: float,
        heading: float,
        yaw_rate_rps: float = 0.0,
    ) -> np.ndarray:
        """Render a single BGR FPV camera image of the track and 3D surroundings from the car's roof mount."""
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
            # Fast band-only tilted horizon mask (only touches rows near horizon_y)
            tan_r = math.tan(roll_rad)
            max_shift = int(math.ceil(abs(tan_r) * self.cx)) + 2
            y_lo = max(0, self.horizon_y - max_shift)
            y_hi = min(h, self.horizon_y + max_shift)
            if y_lo > 0:
                fpv[:y_lo, :] = sky[:y_lo, :]
            if y_hi > y_lo:
                xs = np.arange(w, dtype=np.float32) - self.cx
                horizon_curve = self.horizon_y + xs * tan_r
                ys = np.arange(y_lo, y_hi, dtype=np.float32)[:, None]
                band_mask = ys < horizon_curve[None, :]
                sky_band = np.empty((y_hi - y_lo, w, 3), dtype=np.uint8)
                split = min(y_hi, self.horizon_y) - y_lo
                if split > 0:
                    sky_band[:split, :] = sky[y_lo : y_lo + split, :]
                if split < (y_hi - y_lo):
                    sky_band[max(0, split) :, :] = sky[-1:, :]
                band = fpv[y_lo:y_hi, :]
                band[band_mask] = sky_band[band_mask]

        # Render randomized 3D roadside props, floor shadows, and overhead specular glare
        if self.enable_world_props or self.noise.glare_intensity > 0.0 or self.noise.shadow_intensity > 0.0:
            scenery = self.get_scenery(track)
            if not self.enable_world_props:
                scenery = WorldScenery(props=(), lights=scenery.lights, shadows=scenery.shadows)
            gloss_by_theme = {"white_board": 1.15, "pink_board": 0.95, "dark_mat": 0.65}
            render_world_scenery(
                fpv,
                scenery,
                car_x=car_x,
                car_y=car_y,
                heading=heading,
                cam_height_m=self.camera.cam_height_m,
                pitch_deg=self.camera.pitch_deg,
                roll_rad=roll_rad,
                fx=self.fx,
                fy=self.fy,
                cx=self.cx,
                cy=self.cy,
                horizon_y=self.horizon_y,
                glare_intensity=self.noise.glare_intensity,
                shadow_intensity=self.noise.shadow_intensity,
                surface_gloss=gloss_by_theme.get(track.theme, 0.85),
            )

        return self._apply_noise(fpv, yaw_rate_rps=yaw_rate_rps)
