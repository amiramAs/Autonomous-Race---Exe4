# FPV Simulator Technical Review (M1.1)

A concise evaluation of simulation options for **Ex4: The Amazing Race** and **Phase 2 Extensions**, evaluated against our measured sample FPV footage ([docs/video-analysis.md](video-analysis.md)) and the lecturer's criteria (visual similarity to real FPV car videos, accurate control behavior, fast iteration/testing, and KISS setup for non-CS students).

---

## 1. Evaluation Criteria
1. **Visual Fidelity to Real FPV Footage**: Must replicate the printed indoor race mat (dark charcoal road `BGR ~(46,37,33)`, dashed off-white centerline `BGR ~(161,160,156)`, solid white borders, red-white curbs, green/tan/blue runoff, yellow rumble strips, adjacent track loops visible in background, classroom wall horizon at ~50–55% height, low ~5 cm wide-FOV camera, and horizontal turn motion blur).
2. **RC Control & Physics Alignment**: Supports normalized `wheel` (`0..100%`) and `speed` (`0..100%`), steering inertia, command/WiFi latency, and easily swappable track layouts.
3. **Speed & Automation**: Supports real-time interactive runs AND fast headless runs (> 200 FPS) for parameter tuning, RL experiments, and automated `pytest` regression tests.
4. **KISS Setup**: Easy installation for any student laptop (Windows/macOS/Linux) with no heavyweight external binaries or GPU requirements.
5. **Phase 2 Readiness**: Straightforward to add overhead camera view (`F1`), traffic lights/signs/crosswalks (`F2`), and obstacles/NPC cars (`F3`).

---

## 2. Candidate Comparison

| Candidate | Visual Match to Race Mat | Physics & Control Fit | Headless Speed / `pytest` | Setup Simplicity (KISS) | Phase 2 Extensibility |
| --- | --- | --- | --- | --- | --- |
| **1. Custom Python + OpenCV Perspective Mat Simulator** | **High** — renders a high-res procedural race mat projected via exact camera homography + indoor wall horizon + realistic turn blur | **High** — custom RC bicycle model with configurable latency, grip & YAML track configs | **Very High** (>300 FPS CPU, pure Python/NumPy, native `pytest`) | **Best** — zero extra installs beyond `opencv-python` + `numpy` | **High** — overhead view (`F1`) is native; billboards/boxes handle `F2`/`F3` |
| **2. DonkeyCar Gym (`gym-donkeycar`)** | **Medium** — built-in outdoor/warehouse tracks differ from our indoor printed mat; custom mat requires Unity Editor | **High** — designed for mini RC cars | **Medium** — requires separate Unity server process over TCP sockets | **Low** — large Unity binary download, OS/firewall/port issues for non-CS students | **Low** — modifying scenes requires Unity C# rebuilds |
| **3. Webots** | **Medium-High** — realistic 3D rendering, custom floor textures possible | **High** — full ODE 3D rigid-body physics | **Low-Medium** — external simulator process, slower headless stepping | **Low** — ~1 GB installer + external controller bridge | **Medium** — powerful but steep learning curve for students |
| **4. Gazebo / CARLA** | **Low** — built for full-scale outdoor roads, overkill for a tabletop indoor mat | **Medium** — heavy full-car models | **Low** — GPU-heavy (CARLA) or Linux/ROS-centric (Gazebo) | **Very Low** — poor Windows support, multi-GB install | **Medium** — high maintenance overhead |

---

## 3. Decision & Rationale

**Selected Option: #1 — Custom Lightweight Python + OpenCV/NumPy Perspective Mat Simulator (`src/simulator/`).**

### Why This Is Optimal for This Project
1. **Exact Physical Structure Match**: The real track is literally a flat 2D printed fabric mat on an indoor floor. Rendering a high-resolution top-down mat texture (with exact measured road/line colors, curbs, grass, yellow strips, and compact multi-turn loops) and projecting it onto the FPV camera plane via exact 3D camera geometry (`cv2.warpPerspective` / ground-plane homography) reproduces the real FPV view with remarkably low Sim-to-Real gap — including neighboring track segments visible across hairpin turns.
2. **Real-Time & Accelerated Performance**: Ground-plane perspective warping runs in `< 2 ms` per `640x360` frame on any laptop CPU, enabling both smooth 25–30 FPS live demos and fast headless tuning/testing inside `pytest`.
3. **Zero Setup Friction (KISS)**: Runs out-of-the-box with `pip install -r requirements.txt` on Windows, macOS, and Linux — no Unity, Webots, ROS, or GPU required.
4. **Native Ground Truth & Perturbations**: Exact lateral offset, heading error, speed, off-track detection, and lap counting come directly from the track spline, alongside configurable motion blur (proportional to yaw rate), lighting shifts, and black-frame injection.
5. **Effortless Phase 2 Support**:
   - **F1 (Overhead Camera)**: Directly renders the top-down mat + car marker with optional overhead camera homography.
   - **F2 (Traffic Lights/Signs/Crosswalks)**: Crosswalks paint onto the mat; lights and signs project onto the FPV frame at their 3D world positions.
   - **F3 (Obstacles & Other Cars)**: Added as tracked 2D entities with collision bounds and 3D perspective projections.

### Known Trade-Offs (Accepted)
- Does not simulate complex 3D suspension dynamics or mat fabric wrinkles (minor camera roll/pitch jitter approximates mat bumps sufficiently for lane control).
- 3D objects above the floor (walls, and later Phase 2 traffic lights/cars) are rendered via simplified panoramic backdrop / billboard projection rather than a full PBR 3D engine — an intentional KISS trade-off that keeps code clean and fast.
