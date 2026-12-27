# Sample FPV Video Analysis (M0.3)

Measured from the 3 sample RC car FPV recordings in `data/` (`2026110811243200.mp4`, `2026110811251900.mp4`, `2026110811270800.mp4`).

## 1. Stream Specifications
| Sample Set | Resolution | Frame Rate | Clip Length | Track Style |
| --- | --- | --- | --- | --- |
| `20261108*.mp4` (3 clips) | `1920 x 1080` (16:9), H.264 | `24.8 – 25.0 FPS` | `28.5 – 35.7 s` | Dark printed race mat (`dark_mat`) |
| `raw.mp4` (1 clip) | `640 x 360` (16:9), FMP4 | `25.0 FPS` | `51.0 s` | Drawn pink poster board (`pink_board`) |

- **Resolution takeaway**: Both sets share exact **16:9** aspect ratio and **25 FPS**. Using `640 x 360` as the native simulator and internal CV processing resolution matches `raw.mp4` 1:1 and runs fast on CPU.

## 2. Visual & Track Characteristics
- **Track Medium**: Printed indoor race mat (occasional slight fabric ripples/waves) placed on a classroom floor.
- **Road Surface**: Dark blue-charcoal asphalt, median BGR ≈ `(46, 37, 33)`.
- **Centerline**: Dashed off-white line down road center, median BGR ≈ `(161, 160, 156)` (not pure 255).
- **Road Borders & Decor**: Solid white outer border lines, red-and-white corner curbs, green grass / tan sand / blue runoff margins, dark-gray corner chevron arrows, and yellow rumble/crosswalk strips in specific zones.
- **Background / Horizon**:
  - Camera is mounted **very low** (~4–6 cm off track), wide horizontal FOV (~100–115°), pitched nearly level.
  - Horizon sits at **~50–55% of image height** (`y ≈ 540–600` in 1080p).
  - Upper ~50% is cluttered indoor lecture hall (beige walls, ceiling lights, people) — **must be cropped out** via ROI in perception.
  - Compact hairpin layout means **adjacent track segments** (including their dashed lines) are frequently visible in the upper-left/upper-right of the road ROI.

## 3. Image Quality & Motion Artifacts
- **Black Frames**: `0` all-black frames in the 3 offline clips (min mean brightness `55.8`), though live RTSP links can still drop/corrupt frames.
- **Motion Blur**: Frequent strong horizontal motion blur during fast turns (~23–25% of sampled frames have Laplacian variance `< 30`, minimum `2.1`).
  - **Key finding**: Even at very low Laplacian variance (`2–20`), the dashed centerline remains visibly trackable as horizontal white streaks on dark asphalt.
  - **Design takeaway**: The Frame Quality Gate must NOT aggressively reject normal turning motion blur; only reject truly unusable frames (all-black/corrupted frames or frames where no lane can be detected).

## 4. Drawn Light-Board Track (`raw.mp4`)
- **Track Medium**: Matte/semi-gloss pink poster board taped/placed on the classroom floor (white poster board / whiteboard is an equally common variant in practice).
- **Inverted Contrast vs. Dark Mat**:
  - **Surface**: Bright pink board (`BGR ≈ (115–135, 65–85, 145–170)` under indoor lighting with mild specular sheen near the horizon) — or bright white (`BGR ≈ (235, 235, 235)` for a white board).
  - **Centerline**: Thin **black** dashed marker line (`BGR ≈ (25, 20, 30)`).
  - **Borders**: Thin **black** solid marker lines.
- **Camera & Sharpness**: Same low ~4–6 cm wide-FOV mount with horizon at **~52–58% height** and identical lecture-hall background; much sharper (`median Laplacian = 890`, only `1/160` sampled frames `< 30`), with brief blur only during very rapid yaw/tilt (`f296`, `lap = 22.4`).

## 5. Direct Inputs for Simulator (M1) & Perception (M3)
To minimize the Sim-to-Real gap across **both** real track families, the simulator shall support selectable visual surface themes:
1. **`dark_mat`**: Dark charcoal road (`BGR ~(46, 37, 33)`), dashed off-white centerline (`BGR ~(161, 160, 156)`), solid white borders, red-white curbs, green/tan/blue runoff, yellow rumble strips.
2. **`pink_board`**: Light pink board (`BGR ~(130, 75, 160)` with subtle sheen), thin black solid borders, black dashed centerline (matching `raw.mp4`).
3. **`white_board`**: Light white board (`BGR ~(232, 232, 232)`), thin black solid borders, black dashed centerline (accessible real-world test board).
4. **Shared Camera & Realism**: `640 x 360` (16:9), `25 FPS`, horizon at `~50–55%` height, wide FOV (initially estimated `~105°`; later refined from physical 90° turn measurements to `88°` HFOV, `3.0 cm` lens height, `-0.8°` pitch, and `12 cm` physical road width), indoor classroom wall backdrop + 3D roadside props, compact multi-turn geometry showing adjacent loops, and realistic optical blur/glare/vignette/barrel distortion.
