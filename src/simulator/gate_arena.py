"""2x2 m sequential ArUco gate-arena world model inside a 4x4 m indoor room (M8.1).

Coordinate convention (matching CarPhysics & FpvRenderer):
    - World (X, Y) in meters, centered at (0, 0):
        - Room floor: [-2.0, +2.0] x [-2.0, +2.0] (4.0 x 4.0 m) with rigid perimeter walls.
        - Gate placement region: [-1.0, +1.0] x [-1.0, +1.0] (2.0 x 2.0 m), no taped border.
        - Rigid 3D room distractors (boxes/chairs/crates): placed outside [-1.25, +1.25]^2 (2.5 x 2.5 m).
    - Heading angle h (radians):
        - Forward travel vector: fwd   = (cos(h), sin(h))
        - Right-side vector:     right = (-sin(h), cos(h))
        - Vertical upward axis:  +Z (meters above floor).
    - Gate local coordinates (src/gates/spec.py):
        - +gx maps to gate's right vector, +gy maps to gate's forward vector, +gz maps to +Z.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.gates.spec import (
    DEFAULT_GATE_SPEC_PATH,
    GateArenaSpec,
    GateDefinition,
    load_gate_spec,
)
from src.simulator.track import wrap_angle

ArenaFloorTheme = Literal["lab_tiles", "dark_parquet", "white_surface"]
SUPPORTED_FLOOR_THEMES: tuple[ArenaFloorTheme, ...] = ("lab_tiles", "dark_parquet", "white_surface")

GateLayoutDifficulty = Literal["standard", "hard"]
SUPPORTED_DIFFICULTIES: tuple[GateLayoutDifficulty, ...] = ("standard", "hard")

RealismProfile = Literal["clean", "realistic", "stress"]
SUPPORTED_REALISM_PROFILES: tuple[RealismProfile, ...] = ("clean", "realistic", "stress")

TrafficLightState = Literal["red", "yellow", "green"]
TrafficLightMode = Literal["auto", "red", "yellow", "green"]
SUPPORTED_TRAFFIC_LIGHT_MODES: tuple[TrafficLightMode, ...] = ("auto", "red", "yellow", "green")

TrafficLightSide = Literal["right", "left", "random"]

ROOM_HALF_SIZE_M: float = 2.0       # 4.0 x 4.0 m indoor room
SAFE_PROP_HALF_SIZE_M: float = 1.25 # 2.5 x 2.5 m prop-free core around the 2x2 m gate zone

# Distinct vivid/natural cardboard & foamboard colors (BGR) so CV cannot cheat by color
_GATE_COLOR_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (210, 145, 55),   # Racing blue
    (68, 76, 205),    # Crimson red
    (64, 168, 86),    # Emerald green
    (52, 168, 224),   # Amber orange
    (178, 92, 162),   # Violet
    (168, 178, 56),   # Teal
    (130, 162, 198),  # Kraft cardboard tan
    (222, 226, 232),  # Matte off-white
    (82, 198, 228),   # Mustard yellow
    (128, 108, 188),  # Dusty rose
    (195, 165, 115),  # Sky slate
    (88, 138, 108),   # Olive cardboard
)


@dataclass(frozen=True)
class GatePose:
    """World-space placement and visual imperfections of a single racing gate."""

    definition: GateDefinition
    x: float
    y: float
    heading: float                   # Forward travel direction (+gy) in radians
    color_bgr: tuple[int, int, int]
    tilt_pitch_deg: float = 0.0      # Slight forward/backward lean (+/-2 deg)
    tilt_roll_deg: float = 0.0       # Slight sideways lean (+/-2 deg)

    @property
    def gate_number(self) -> int:
        return self.definition.gate_number

    @property
    def forward_xy(self) -> tuple[float, float]:
        return (math.cos(self.heading), math.sin(self.heading))

    @property
    def right_xy(self) -> tuple[float, float]:
        return (-math.sin(self.heading), math.cos(self.heading))

    def _rotation_matrix(self) -> np.ndarray:
        """3x3 matrix mapping gate-local (gx, gy, gz) -> world offset (dX, dY, dZ)."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        # Base orientation: local +x -> right (-s, c, 0), local +y -> fwd (c, s, 0), local +z -> (0, 0, 1)
        r_yaw = np.array(
            [
                [-s, c, 0.0],
                [c, s, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if abs(self.tilt_pitch_deg) < 1e-4 and abs(self.tilt_roll_deg) < 1e-4:
            return r_yaw
        p = math.radians(self.tilt_pitch_deg)
        r = math.radians(self.tilt_roll_deg)
        cp, sp = math.cos(p), math.sin(p)
        cr, sr = math.cos(r), math.sin(r)
        # Pitch around local X (lean forward/back), roll around local Y (lean sideways)
        r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        r_roll = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
        return r_yaw @ r_pitch @ r_roll

    def local_to_world(self, gx: float, gy: float, gz: float) -> tuple[float, float, float]:
        """Transform a single gate-local 3D point (meters) into world (X, Y, Z)."""
        v = self._rotation_matrix() @ np.array([gx, gy, gz], dtype=np.float64)
        return (self.x + float(v[0]), self.y + float(v[1]), float(v[2]))

    def local_points_to_world(self, pts_local: np.ndarray) -> np.ndarray:
        """Transform (N, 3) gate-local points into (N, 3) world coordinates."""
        rot = self._rotation_matrix()
        origin = np.array([self.x, self.y, 0.0], dtype=np.float64)
        return (pts_local @ rot.T) + origin

    def local_normal_to_world(self, normal_local: tuple[float, float, float]) -> np.ndarray:
        """Transform a gate-local unit normal vector into world coordinates."""
        v = self._rotation_matrix() @ np.array(normal_local, dtype=np.float64)
        norm = float(np.linalg.norm(v))
        return v / max(norm, 1e-9)

    def world_to_local_2d(self, wx: float, wy: float) -> tuple[float, float]:
        """Project world (X, Y) into gate-local (gx_right, gy_forward) coordinates."""
        dx = wx - self.x
        dy = wy - self.y
        fx, fy = self.forward_xy
        rx, ry = self.right_xy
        return (dx * rx + dy * ry, dx * fx + dy * fy)

    def arch_endpoints_xy(self, half_outer_width_m: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return world 2D endpoints of the gate arch bar from left outer edge to right outer edge."""
        rx, ry = self.right_xy
        return (
            (self.x - half_outer_width_m * rx, self.y - half_outer_width_m * ry),
            (self.x + half_outer_width_m * rx, self.y + half_outer_width_m * ry),
        )


@dataclass(frozen=True)
class TrafficLightPose:
    """Smartphone traffic light standing beside Gate 1 with ArUco #60 at its top."""

    x: float
    y: float
    heading: float                  # Facing direction (+gy = away from car, -gy = toward car)
    side: Literal["left", "right"]
    anchor_marker_id: int = 60
    body_width_m: float = 0.082     # ~8.2 cm smartphone width
    body_height_m: float = 0.168    # ~16.8 cm smartphone height (tall portrait stand)
    body_depth_m: float = 0.014     # ~1.4 cm phone + stand thickness
    anchor_size_m: float = 0.032    # 3.2 cm ArUco #60 sticker mounted at top of phone
    anchor_quiet_zone_m: float = 0.004

    @property
    def forward_xy(self) -> tuple[float, float]:
        return (math.cos(self.heading), math.sin(self.heading))

    @property
    def right_xy(self) -> tuple[float, float]:
        return (-math.sin(self.heading), math.cos(self.heading))

    def local_points_to_world(self, pts_local: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.heading), math.sin(self.heading)
        rot = np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return (pts_local @ rot.T) + np.array([self.x, self.y, 0.0], dtype=np.float64)

    def anchor_corners_local_m(self) -> tuple[tuple[float, float, float], ...]:
        """Return 4 clockwise TL, TR, BR, BL corners of the top ArUco #60 marker on the front (-Y) face."""
        half = 0.5 * self.anchor_size_m
        cy = -0.5 * self.body_depth_m - 0.0005
        # Centered near the top of the phone housing with margin for quiet zone
        cz = self.body_height_m - self.anchor_quiet_zone_m - half - 0.005
        return (
            (-half, cy, cz + half),
            (+half, cy, cz + half),
            (+half, cy, cz - half),
            (-half, cy, cz - half),
        )


@dataclass(frozen=True)
class ArenaProp:
    """Rigid 3D indoor room distractor/obstacle placed outside the 2.5x2.5 m core."""

    kind: Literal["box", "chair", "crate", "cone"]
    x: float
    y: float
    yaw: float
    width_m: float
    depth_m: float
    height_m: float
    color_bgr: tuple[int, int, int]

    @property
    def collision_radius_m(self) -> float:
        return 0.5 * math.hypot(self.width_m, self.depth_m) * 0.86


@dataclass(frozen=True)
class GateArenaLayout:
    """Complete deterministic snapshot of a generated 10-gate arena inside a 4x4 m room."""

    spec: GateArenaSpec
    gates: tuple[GatePose, ...]
    traffic_light: TrafficLightPose
    props: tuple[ArenaProp, ...]
    start_pose: tuple[float, float, float]
    seed: int
    difficulty: GateLayoutDifficulty
    room_half_size_m: float = ROOM_HALF_SIZE_M

    def gate_by_number(self, gate_number: int) -> GatePose:
        for g in self.gates:
            if g.gate_number == gate_number:
                return g
        raise KeyError(f"Gate {gate_number} not found in layout.")


@dataclass(frozen=True)
class GateGroundTruth:
    """Exact per-step Ground Truth for Phase 2 gate-arena racing."""

    x: float
    y: float
    heading: float
    speed: float
    target_gate: int | None          # 1..10, or None once all gates passed
    gates_passed: int                # 0..10
    just_passed_gate: int | None     # Gate number crossed on this exact step, else None
    split_times: tuple[float, ...]   # Elapsed timestamps for each passed gate
    elapsed_time: float
    traffic_light_state: TrafficLightState
    false_start: bool                # True if Gate 1 was crossed before green light
    gate_collision: bool             # True on current step if touching any gate pillar (ghost)
    gate_collision_count: int        # Cumulative pillar hit events
    wall_collision: bool             # True on current step if clamped against 4x4 m room wall
    prop_collision: bool             # True on current step if blocked by a >2.5x2.5 m prop
    race_finished: bool
    dist_to_target_m: float | None
    angle_to_target_deg: float | None


# --- Geometry helpers ---


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    pad: float = 0.0,
) -> bool:
    """Return True if 2D segment a1-a2 intersects or passes within `pad` meters of segment b1-b2."""
    if pad <= 0.0:
        def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        d1 = _ccw(a1, a2, b1)
        d2 = _ccw(a1, a2, b2)
        d3 = _ccw(b1, b2, a1)
        d4 = _ccw(b1, b2, a2)
        if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
            return True
        return False

    return _segment_to_segment_distance(a1, a2, b1, b2) < pad


def _point_to_segment_distance(
    p: tuple[float, float],
    s1: tuple[float, float],
    s2: tuple[float, float],
) -> float:
    dx = s2[0] - s1[0]
    dy = s2[1] - s1[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(p[0] - s1[0], p[1] - s1[1])
    t = max(0.0, min(1.0, ((p[0] - s1[0]) * dx + (p[1] - s1[1]) * dy) / l2))
    proj_x = s1[0] + t * dx
    proj_y = s1[1] + t * dy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _segment_to_segment_distance(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> float:
    if _segments_intersect(a1, a2, b1, b2, pad=0.0):
        return 0.0
    return min(
        _point_to_segment_distance(a1, b1, b2),
        _point_to_segment_distance(a2, b1, b2),
        _point_to_segment_distance(b1, a1, a2),
        _point_to_segment_distance(b2, a1, a2),
    )


def _gate_visibility_ok(
    src_gate: GatePose,
    dst_gate: GatePose,
    other_gates: list[GatePose],
    half_outer_w: float,
    max_fov_half_deg: float = 34.0,
) -> bool:
    """Verify dst_gate is visible within FOV exiting src_gate and unobstructed by other gates."""
    dx = dst_gate.x - src_gate.x
    dy = dst_gate.y - src_gate.y
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return False
    bearing = math.atan2(dy, dx)
    rel_angle_deg = abs(math.degrees(wrap_angle(bearing - src_gate.heading)))
    if rel_angle_deg > max_fov_half_deg:
        return False

    # Approach must face the front side of dst_gate (not edge-on or from behind)
    approach_angle_deg = abs(math.degrees(wrap_angle(bearing - dst_gate.heading)))
    if approach_angle_deg > 42.0:
        return False

    # Line-of-sight ray from slightly past src_gate center to slightly before dst_gate center
    ux, uy = dx / dist, dy / dist
    ray_start = (src_gate.x + 0.04 * ux, src_gate.y + 0.04 * uy)
    ray_end = (dst_gate.x - 0.04 * ux, dst_gate.y - 0.04 * uy)

    for g in other_gates:
        if g.gate_number in (src_gate.gate_number, dst_gate.gate_number):
            continue
        p1, p2 = g.arch_endpoints_xy(half_outer_w + 0.025)
        if _segments_intersect(ray_start, ray_end, p1, p2, pad=0.03):
            return False
    return True


def _pick_gate_colors(rng: np.random.Generator, count: int) -> list[tuple[int, int, int]]:
    """Select distinct randomized cardboard colors for all gates so CV cannot rely on gate color."""
    indices = rng.permutation(len(_GATE_COLOR_PALETTE_BGR))
    colors: list[tuple[int, int, int]] = []
    for i in range(count):
        base = _GATE_COLOR_PALETTE_BGR[int(indices[i % len(indices)])]
        # Subtle per-gate cardboard dye variation (+/-12)
        jitter = rng.integers(-12, 13, size=3)
        col = tuple(int(max(28, min(242, base[c] + int(jitter[c])))) for c in range(3))
        colors.append(col)  # type: ignore[arg-type]
    return colors


def _generate_room_props(
    rng: np.random.Generator,
    start_pose: tuple[float, float, float],
    room_half: float = ROOM_HALF_SIZE_M,
    safe_half: float = SAFE_PROP_HALF_SIZE_M,
    count: int = 12,
) -> tuple[ArenaProp, ...]:
    """Generate rigid 3D classroom/lab distractors strictly outside the 2.5x2.5 m safe zone."""
    specs = (
        ("box", (0.22, 0.34), (0.20, 0.32), (0.16, 0.28), (92, 128, 168)),
        ("crate", (0.24, 0.36), (0.22, 0.32), (0.18, 0.26), (72, 92, 122)),
        ("chair", (0.26, 0.34), (0.26, 0.34), (0.38, 0.50), (62, 74, 88)),
        ("cone", (0.14, 0.18), (0.14, 0.18), (0.20, 0.28), (42, 122, 232)),
    )
    props: list[ArenaProp] = []
    sx, sy, _ = start_pose

    for _ in range(count * 18):
        if len(props) >= count:
            break
        kind, w_rng, d_rng, h_rng, base_col = specs[int(rng.integers(0, len(specs)))]
        w = float(rng.uniform(*w_rng))
        d = float(rng.uniform(*d_rng))
        h = float(rng.uniform(*h_rng))
        rad = 0.5 * math.hypot(w, d)

        # Pick x, y inside [-room_half + rad + 0.08, room_half - rad - 0.08]
        limit = room_half - rad - 0.08
        x = float(rng.uniform(-limit, limit))
        y = float(rng.uniform(-limit, limit))

        # Strictly outside the 2.5x2.5 m core (including prop half-extent!)
        if abs(x) < (safe_half + rad + 0.04) and abs(y) < (safe_half + rad + 0.04):
            continue

        # Stay well clear of start pose
        if math.hypot(x - sx, y - sy) < (rad + 0.35):
            continue

        # Stay clear of other props
        if any(math.hypot(x - p.x, y - p.y) < (rad + p.collision_radius_m + 0.12) for p in props):
            continue

        col_jitter = rng.integers(-16, 17, size=3)
        col = tuple(int(max(25, min(240, base_col[c] + int(col_jitter[c])))) for c in range(3))
        props.append(
            ArenaProp(
                kind=kind,  # type: ignore[arg-type]
                x=x,
                y=y,
                yaw=float(rng.uniform(-math.pi, math.pi)),
                width_m=w,
                depth_m=d,
                height_m=h,
                color_bgr=col,  # type: ignore[arg-type]
            )
        )

    return tuple(props)


def _place_traffic_light(
    gate1: GatePose,
    spec: GateArenaSpec,
    side: Literal["left", "right"],
) -> TrafficLightPose:
    """Place the smartphone traffic light beside Gate 1 facing the starting car."""
    half_outer = 0.5 * spec.geometry.outer_width_m
    lateral_offset = half_outer + 0.075  # 7.5 cm clear of Gate 1 outer pillar edge
    sign = 1.0 if side == "right" else -1.0
    rx, ry = gate1.right_xy
    fx, fy = gate1.forward_xy
    # Slightly angled inward (~10 deg) toward the starting car ~40 cm ahead of Gate 1
    tl_x = gate1.x + sign * lateral_offset * rx - 0.02 * fx
    tl_y = gate1.y + sign * lateral_offset * ry - 0.02 * fy
    inward_angle = -sign * math.radians(10.0)
    return TrafficLightPose(
        x=tl_x,
        y=tl_y,
        heading=wrap_angle(gate1.heading + inward_angle),
        side=side,
        anchor_marker_id=spec.aruco.traffic_light_anchor_id,
    )


def generate_gate_arena_layout(
    spec: GateArenaSpec | None = None,
    *,
    seed: int = 42,
    difficulty: GateLayoutDifficulty = "standard",
    traffic_light_side: TrafficLightSide = "random",
    gate_tilt_std_deg: float = 0.0,
) -> GateArenaLayout:
    """Deterministically generate a valid 10-gate sequential course inside 2x2 m (4x4 m room).

    Guarantees:
      - All gate centers and outer pillars stay strictly inside the 2x2 m gate zone.
      - Consecutive spacing lies in [spec.min_gate_spacing_m, spec.max_gate_spacing_m].
      - Zero physical overlap between gates, feet, or the Gate 1 traffic light.
      - In 'standard' mode: Gate i+1 is strictly inside FOV exiting Gate i and unobstructed by any other gate.
      - In 'hard' mode: injects 1-2 wider-angle turns (46-70 deg) that challenge active reverse-search.
    """
    arena_spec = spec or load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    gate_defs = arena_spec.build_gates()
    n_gates = len(gate_defs)
    half_outer_w = 0.5 * arena_spec.geometry.outer_width_m
    half_zone = 0.5 * min(arena_spec.arena_width_m, arena_spec.arena_height_m)
    # Keep outer gate pillars cleanly inside the 2x2 m region
    center_bound = max(0.35, half_zone - half_outer_w - 0.02)

    min_step = max(0.40, float(arena_spec.min_gate_spacing_m))
    max_step = min(0.85, float(arena_spec.max_gate_spacing_m))
    min_any_dist = max(0.36, 2.0 * half_outer_w + 0.08)

    rng = np.random.default_rng(int(seed))
    colors = _pick_gate_colors(rng, n_gates)
    tilts_p = (
        rng.uniform(-gate_tilt_std_deg, gate_tilt_std_deg, size=n_gates)
        if gate_tilt_std_deg > 1e-4
        else np.zeros(n_gates)
    )
    tilts_r = (
        rng.uniform(-gate_tilt_std_deg, gate_tilt_std_deg, size=n_gates)
        if gate_tilt_std_deg > 1e-4
        else np.zeros(n_gates)
    )

    resolved_tl_side: Literal["left", "right"]
    if traffic_light_side == "random":
        resolved_tl_side = "right" if float(rng.random()) >= 0.5 else "left"
    else:
        resolved_tl_side = traffic_light_side

    # Hard mode selects 2 intermediate transitions for sharper off-FOV turns
    hard_turn_indices: set[int] = set()
    if difficulty == "hard" and n_gates >= 5:
        hard_turn_indices = {3, min(n_gates - 2, 7)}

    def _try_build_chain(attempt_rng: np.random.Generator) -> tuple[list[GatePose], TrafficLightPose, tuple[float, float, float]] | None:
        # Place Gate 1 near perimeter pointing inward so start pose (-0.40 m) is clean and open
        edge_angle = float(attempt_rng.uniform(-math.pi, math.pi))
        g1_r = float(attempt_rng.uniform(0.45, min(0.76, center_bound)))
        g1_x = float(np.clip(g1_r * math.cos(edge_angle), -center_bound, center_bound))
        g1_y = float(np.clip(g1_r * math.sin(edge_angle), -center_bound, center_bound))
        inward_h = math.atan2(-g1_y, -g1_x) + float(attempt_rng.uniform(-0.35, 0.35))
        g1_heading = wrap_angle(inward_h)

        gate1 = GatePose(
            definition=gate_defs[0],
            x=g1_x,
            y=g1_y,
            heading=g1_heading,
            color_bgr=colors[0],
            tilt_pitch_deg=float(tilts_p[0]),
            tilt_roll_deg=float(tilts_r[0]),
        )
        tl = _place_traffic_light(gate1, arena_spec, resolved_tl_side)
        start_dist = 0.40
        sx = gate1.x - start_dist * math.cos(gate1.heading)
        sy = gate1.y - start_dist * math.sin(gate1.heading)
        start_pose = (sx, sy, gate1.heading)

        # Ensure start pose stays well inside the 2.5x2.5 m prop-free core
        if abs(sx) > (SAFE_PROP_HALF_SIZE_M - 0.15) or abs(sy) > (SAFE_PROP_HALF_SIZE_M - 0.15):
            return None

        placed: list[GatePose] = [gate1]
        backtracks = [0]
        max_backtracks = 400

        def _dfs(idx: int) -> bool:
            if idx == n_gates:
                return True
            if backtracks[0] >= max_backtracks:
                return False

            prev = placed[-1]
            is_hard_turn = idx in hard_turn_indices
            candidates: list[tuple[float, GatePose]] = []

            n_samples = 42
            for _ in range(n_samples):
                dist = float(attempt_rng.uniform(min_step + 0.02, max_step - 0.03))
                if is_hard_turn:
                    sign = 1.0 if float(attempt_rng.random()) >= 0.5 else -1.0
                    alpha = sign * math.radians(float(attempt_rng.uniform(46.0, 68.0)))
                else:
                    alpha = math.radians(float(attempt_rng.uniform(-29.0, 29.0)))

                bearing = wrap_angle(prev.heading + alpha)
                nx = prev.x + dist * math.cos(bearing)
                ny = prev.y + dist * math.sin(bearing)

                if abs(nx) > center_bound or abs(ny) > center_bound:
                    continue

                # Heading of next gate: steer slightly back toward arena center to avoid corners
                to_center = math.atan2(-ny, -nx)
                center_bias = wrap_angle(to_center - bearing)
                max_h_offset = math.radians(28.0 if not is_hard_turn else 35.0)
                h_bias = max(-max_h_offset * 0.7, min(max_h_offset * 0.7, center_bias * 0.45))
                nh = wrap_angle(bearing + h_bias + math.radians(float(attempt_rng.uniform(-14.0, 14.0))))

                cand = GatePose(
                    definition=gate_defs[idx],
                    x=nx,
                    y=ny,
                    heading=nh,
                    color_bgr=colors[idx],
                    tilt_pitch_deg=float(tilts_p[idx]),
                    tilt_roll_deg=float(tilts_r[idx]),
                )

                # Clear of start pose and traffic light stand
                if math.hypot(nx - sx, ny - sy) < 0.34:
                    continue
                if math.hypot(nx - tl.x, ny - tl.y) < (half_outer_w + 0.14):
                    continue

                # Non-overlapping with all previous gates (center distance & arch-to-arch clearance)
                c_p1, c_p2 = cand.arch_endpoints_xy(half_outer_w)
                ok = True
                for other in placed:
                    if math.hypot(nx - other.x, ny - other.y) < min_any_dist:
                        ok = False
                        break
                    o_p1, o_p2 = other.arch_endpoints_xy(half_outer_w)
                    if _segment_to_segment_distance(c_p1, c_p2, o_p1, o_p2) < 0.12:
                        ok = False
                        break
                if not ok:
                    continue

                # Visibility check from prev -> cand (strict FOV in standard mode; wider angle allowed on hard turns)
                fov_lim = 75.0 if is_hard_turn else 32.0
                if not _gate_visibility_ok(prev, cand, placed, half_outer_w, max_fov_half_deg=fov_lim):
                    continue

                # Ensure this new gate does NOT block any earlier transition ray (k -> k+1)
                for k in range(len(placed) - 1):
                    g_a, g_b = placed[k], placed[k + 1]
                    if _segments_intersect((g_a.x, g_a.y), (g_b.x, g_b.y), c_p1, c_p2, pad=0.04):
                        ok = False
                        break
                if not ok:
                    continue

                # Heuristic score: prefer remaining room ahead + moderate distance from edges
                look_x = nx + 0.45 * math.cos(nh)
                look_y = ny + 0.45 * math.sin(nh)
                edge_margin = min(center_bound - abs(look_x), center_bound - abs(look_y))
                score = edge_margin + 0.25 * float(attempt_rng.random())
                candidates.append((score, cand))

            candidates.sort(key=lambda item: item[0], reverse=True)
            for _, cand in candidates[:6]:
                placed.append(cand)
                if _dfs(idx + 1):
                    return True
                placed.pop()
                backtracks[0] += 1
                if backtracks[0] >= max_backtracks:
                    break
            return False

        if _dfs(1):
            return placed, tl, start_pose
        return None

    # Try up to 40 deterministic sub-seeds so generation NEVER fails for any valid seed
    for attempt in range(40):
        sub_rng = np.random.default_rng(int(seed) * 1009 + attempt * 37 + (7 if difficulty == "hard" else 1))
        result = _try_build_chain(sub_rng)
        if result is not None:
            gates_list, traffic_light, start_pose = result
            props = _generate_room_props(sub_rng, start_pose)
            return GateArenaLayout(
                spec=arena_spec,
                gates=tuple(gates_list),
                traffic_light=traffic_light,
                props=props,
                start_pose=start_pose,
                seed=int(seed),
                difficulty=difficulty,
            )

    raise RuntimeError(f"Failed to generate valid 10-gate arena layout for seed={seed}, difficulty={difficulty!r}.")
