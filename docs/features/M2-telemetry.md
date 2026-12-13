# M2: Real-Time Overlay, Synchronized Race Recorder & Passive Video Runner

## 1. Plan
- **Goal**: Build Component 3 (`src/telemetry/`) to render real-time lane & control overlays (yellow centerline, `Wheel %`, `Speed %`, FPS, validity badge), record synchronized race triplets (`original.mp4`, `overlay.mp4`, `commands.csv`), and run open-loop passive evaluation over real FPV video files.
- **Contracts**:
  - `OverlayRenderer.render(frame: Frame, state: LaneState, command: ControlCommand, ...) -> np.ndarray` (non-mutating BGR output matching input resolution, scaling cleanly across `640x360` and `1920x1080`).
  - `RaceRecorder` writes `original.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`) at the source FPS (1 CSV row per frame).
  - `VideoFileSource` implements `VideoSource` over MP4/AVI files.
  - `PassiveRunner.run(...) -> PassiveSummary` runs any `(Perception, Controller)` open-loop on a `VideoSource`, optionally displaying live preview and/or saving recordings.
- **Files**:
  - `src/telemetry/overlay.py`
  - `src/telemetry/recorder.py`
  - `src/telemetry/video_source.py`
  - `src/telemetry/passive.py`
  - `src/telemetry/__init__.py`
  - `tests/test_telemetry.py`
- **Subtasks**:
  - [x] Implement resolution-adaptive `OverlayRenderer` (outlined yellow centerline, wheel steering gauge with `50%` center marker, speed bar, FPS & validity badge).
  - [x] Implement `RaceRecorder` writing `original.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`) with context-manager safety.
  - [x] Implement `VideoFileSource` and `PassiveRunner` (plus CLI runner `py -m src.telemetry.passive` with a simple no-op/straight baseline when no algorithm is passed).
  - [x] Add unit & integration tests (non-mutation, 1080p + 360p rendering, valid vs. rejected frame badges, CSV schema & frame-count alignment, end-to-end passive run on synthetic video + smoke check on real `raw.mp4`).
- **Done Criteria & Edge Cases**:
  - All tests pass in `pytest -v`.
  - Recorded `original.mp4`, `overlay.mp4`, and `commands.csv` have identical frame counts and exact header `time,frame,wheel,speed`.
  - Overlay visually verified on both `dark_mat` and `pink_board` frames (centerline clearly visible on light and dark backgrounds).

## 2. Result & Verification
- **Built**:
  - `src/telemetry/overlay.py` (`OverlayRenderer` with unified top HUD placed over the ceiling/horizon so 100% of the lower road stays unobstructed, outlined bright-yellow centerline visible on dark/pink/white tracks, `Wheel %` gauge with 50% center marker, `Speed %` bar, FPS & frame status badge).
  - `src/telemetry/recorder.py` (`RaceRecorder` context manager writing synchronized `original.mp4`, `overlay.mp4`, and `commands.csv` with exact header `time,frame,wheel,speed`).
  - `src/telemetry/video_source.py` (`VideoFileSource` implementing `VideoSource` over MP4/AVI files with optional `max_frames` and `resize`).
  - `src/telemetry/passive.py` (`PassiveRunner`, `PassiveSummary`, High-DPI 1:1 preview option, and CLI `py -m src.telemetry.passive`).
- **Tests**: `pytest -v` -> `29 passed in 3.88s` (10 core + 13 simulator + 6 telemetry tests).
- **Smoke Test**: Ran `py -m src.telemetry.passive` on real `data/sample_videos/raw.mp4` (`50` frames) -> `122.7 FPS` end-to-end including dual MP4 + CSV recording.
- **Notes / Limits**: Current passive CLI uses `PassthroughBaselinePerception` / `PassthroughBaselineController` placeholders until M3 plugs in the real autonomous perception and control algorithm.
