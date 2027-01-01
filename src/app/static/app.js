/* Autonomous Race — Unified Web Control Center Client (zero external dependencies) */

(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    options: { tracks: [], themes: [], videos: [], car_presets: [], calibration: {} },
    status: null,
    manual: { forward: false, reverse: false, brake: false, left: false, right: false },
    manualTimer: null,
    calDraft: { testByte: 128, center: 128, min: 64, max: 192, invert: false },
    overheadPreviewCollapsed: false,
    overheadStreamActive: false,
    scannedCameras: null,
    overheadScanNote: "",
    statusEpoch: 0,
  };

  // --- API Helpers ---

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`${url} failed (${res.status})`);
    return res.json();
  }

  async function apiPost(url, body = null) {
    const opts = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    };
    if (body !== null) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        if (err.detail) detail = err.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function showError(msg) {
    const banner = $("errorBanner");
    if (!msg) {
      banner.classList.add("hidden");
      banner.textContent = "";
    } else {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
  }

  // --- Render Options ---

  function renderOptions(opts) {
    state.options = opts;

    // Tracks
    const trackGrid = $("trackGrid");
    trackGrid.innerHTML = "";
    for (const track of opts.tracks || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "track-btn";
      btn.dataset.trackPath = track.path;
      btn.innerHTML = `<span>${track.name}</span><span class="track-file">${track.id}.yaml</span>`;
      btn.addEventListener("click", () => applySettings({ track_path: track.path }));
      trackGrid.appendChild(btn);
    }

    // Videos
    const videoSelect = $("videoSelect");
    const prevVal = videoSelect.value;
    videoSelect.innerHTML = "";
    if (!opts.videos || opts.videos.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No videos found in data/sample_videos or recordings/";
      videoSelect.appendChild(opt);
    } else {
      for (const vid of opts.videos) {
        const opt = document.createElement("option");
        opt.value = vid.path;
        opt.textContent = vid.label;
        videoSelect.appendChild(opt);
      }
      if (prevVal) videoSelect.value = prevVal;
    }

    // Real Car Presets & Calibration info
    const presetSelect = $("carPresetSelect");
    const activeCalPath = opts.calibration?.path || state.status?.config?.car_config_path || "configs/car_calibration.yaml";
    presetSelect.innerHTML = "";
    for (const preset of opts.car_presets || []) {
      const opt = document.createElement("option");
      opt.value = preset.path;
      opt.textContent = preset.name;
      presetSelect.appendChild(opt);
    }
    if ([...presetSelect.options].some((o) => o.value === activeCalPath)) {
      presetSelect.value = activeCalPath;
    }

    syncCalibrationDraft(opts.calibration || {});
  }

  function syncCalibrationDraft(cal) {
    const center = Number(cal.steering_center ?? 128);
    const minVal = Number(cal.steering_min ?? 64);
    const maxVal = Number(cal.steering_max ?? 192);
    const invert = Boolean(cal.invert_steering);
    const tStop = Number(cal.throttle_stop ?? 128);
    const tMin = Number(cal.throttle_min_forward ?? 134);
    const tMax = Number(cal.throttle_max_forward ?? 160);
    const tMinRev = Number(cal.throttle_min_reverse ?? 122);
    const tMaxRev = Number(cal.throttle_max_reverse ?? 92);
    const tInvert = Boolean(cal.invert_throttle);
    const scalePct = Math.round(Number(cal.speed_scale ?? 1.0) * 100);
    const weakInTurns = Boolean(cal.weak_in_turns);
    const wifiSsid = String(cal.wifi_ssid ?? "").trim();
    state.calDraft = {
      testByte: center,
      center,
      min: minVal,
      max: maxVal,
      invert,
      tStop,
      tTestByte: tMin,
      tMin,
      tMax,
      tMinRev,
      tMaxRev,
      tInvert,
      scalePct,
      weakInTurns,
      wifiSsid,
    };
    renderCalibrationDraft(cal);
  }

  function renderCalibrationDraft(calOverride = null) {
    const cal = calOverride || state.options.calibration || {};
    const d = state.calDraft;
    const hex = d.testByte.toString(16).toUpperCase().padStart(2, "0");
    $("calSteerRange").value = String(d.testByte);
    $("calTestVal").textContent = `${d.testByte} (0x${hex})`;
    $("calMinVal").textContent = String(d.min);
    $("calCenterVal").textContent = String(d.center);
    $("calMaxVal").textContent = String(d.max);
    $("calInvertSteer").checked = Boolean(d.invert);

    const tHex = d.tTestByte.toString(16).toUpperCase().padStart(2, "0");
    $("calThrottleRange").value = String(d.tTestByte);
    $("calThrottleVal").textContent = `${d.tTestByte} (0x${tHex})`;
    $("calThrotMinVal").textContent = String(d.tMin);
    $("calThrotMaxVal").textContent = String(d.tMax);
    $("calThrotMinRevVal").textContent = String(d.tMinRev);
    $("calThrotMaxRevVal").textContent = String(d.tMaxRev);
    $("calInvertThrottle").checked = Boolean(d.tInvert);
    $("calSpeedScaleRange").value = String(d.scalePct);
    $("calSpeedScaleVal").textContent = `${d.scalePct}%`;
    $("calWeakInTurns").checked = Boolean(d.weakInTurns);
    if (document.activeElement !== $("calWifiSsid")) {
      $("calWifiSsid").value = d.wifiSsid || "";
    }

    const st = state.status || {};
    const transport = st.config?.car_transport || cal.transport || "wifi";
    const isUsb = transport === "usb_relay";
    const liveSsid = st.wifi_ssid;
    let wifiLine = `WiFi   : ${d.wifiSsid || "(not set)"}`;
    if (isUsb) {
      wifiLine = "Link   : USB RELAY (PC WiFi ignored)";
    } else if (liveSsid) {
      const matchTag = st.car_auto_matched ? "AUTO-MATCHED" : "MANUAL / DEFAULT";
      wifiLine = `WiFi   : ${liveSsid} (${matchTag})`;
    }

    $("carCalInfo").innerHTML = [
      `Config : ${cal.path || "configs/car_calibration.yaml"}`,
      wifiLine,
      `Car IP : ${cal.car_ip || "172.16.11.1"}:${cal.control_port || 23458}${isUsb ? " (USB)" : ""}`,
      `Steer  : L=${d.min} | C=${d.center} | R=${d.max}${d.invert ? " (INV)" : ""}`,
      `Speed  : fwd=${d.tMin}..${d.tMax} | rev=${d.tMinRev}..${d.tMaxRev} | scale=${d.scalePct}%${d.weakInTurns ? " | TURN-BOOST" : ""}${d.tInvert ? " (INV)" : ""}`,
    ].join("<br>");
  }

  async function sendThrottlePulse(byteVal, durationS = 0.25) {
    const d = state.calDraft;
    const clamped = Math.max(0, Math.min(255, Math.round(Number(byteVal))));
    const wireByte = d.tInvert && clamped !== d.tStop
      ? Math.max(0, Math.min(255, 2 * d.tStop - clamped))
      : clamped;
    try {
      await apiPost("/api/car/calibration/test-throttle", {
        throttle_byte: wireByte,
        duration_s: durationS,
      });
      showError(null);
    } catch (err) {
      showError(err.message);
    }
  }

  async function sendSteerTestByte(byteVal) {
    const clamped = Math.max(32, Math.min(224, Math.round(Number(byteVal))));
    state.calDraft.testByte = clamped;
    renderCalibrationDraft();
    try {
      await apiPost("/api/car/calibration/test", { steer_byte: clamped });
      showError(null);
    } catch (err) {
      showError(err.message);
    }
  }

  // --- Render Status & Telemetry ---

  function steerLabel(wheel) {
    if (Math.abs(wheel - 50.0) < 1.5) return "CENTER";
    return wheel > 50.0 ? "RIGHT" : "LEFT";
  }

  function renderStatus(st) {
    state.status = st;
    const cfg = st.config || {};
    const tel = st.telemetry || {};

    // Top badges & indicator dot
    const dot = $("stateDot");
    dot.className = `brand-dot ${st.state || "idle"}`;

    const badge = $("statusBadge");
    badge.textContent = (st.state || "idle").toUpperCase();
    badge.className = "badge " + (
      st.state === "running"
        ? "badge-running"
        : st.state === "estopped" || st.state === "error"
          ? "badge-danger"
          : "badge-neutral"
    );

    // Recording indicator
    const oh = st.overhead || {};
    const isRecActive = Boolean(st.recording_dir);
    $("recBadge").classList.toggle("hidden", !isRecActive);
    $("recBadgeText").textContent = oh.recording ? "REC + OH" : "REC";
    const recBox = $("recPathBox");
    if (isRecActive) {
      recBox.textContent = oh.recording
        ? `Recording (+ overhead.mp4) to: ${st.recording_dir}`
        : `Recording to: ${st.recording_dir}`;
      recBox.classList.remove("hidden");
    } else {
      recBox.classList.add("hidden");
    }
    $("recordHint").textContent = oh.enabled
      ? "Save original.mp4, overlay.mp4, commands.csv + overhead.mp4"
      : "Save original.mp4, overlay.mp4 & commands.csv";

    renderOverheadStatus(oh);

    // Start / Stop buttons
    $("btnStart").disabled = Boolean(st.running);
    $("btnStop").disabled = !st.running;

    // Top Arena Mode Switcher (Track Part 1 vs Gate Arena Part 2)
    const isGateArena = cfg.arena_mode === "gates";
    document.querySelectorAll("#arenaModeGroup .arena-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.arena === (cfg.arena_mode || "track"));
    });

    // Source Mode buttons (Simulator, Real Car, Recording all available in both Track & Gate Arena modes)
    document.querySelectorAll("#sourceModeGroup .seg-btn").forEach((btn) => {
      btn.classList.remove("hidden");
      btn.classList.toggle("active", btn.dataset.source === cfg.source_mode);
    });

    // Drive Mode buttons (Autonomous & Manual enabled in both Track and Gate Arena modes; manual disabled in recording)
    const isRecording = cfg.source_mode === "recording";
    document.querySelectorAll("#driveModeGroup .seg-btn").forEach((btn) => {
      const isManualBtn = btn.dataset.drive === "manual";
      const isAutoBtn = btn.dataset.drive === "autonomous";
      btn.classList.remove("hidden");
      btn.disabled = isRecording && isManualBtn;
      btn.classList.toggle(
        "active",
        isRecording ? isAutoBtn : btn.dataset.drive === cfg.drive_mode
      );
    });
    $("recordingDriveNote").classList.toggle("hidden", !isRecording);

    // Panels visibility (strict separation: Track panels never show in Gate Arena & vice versa)
    $("panelSim").classList.toggle("hidden", isGateArena || cfg.source_mode !== "sim");
    $("panelGates").classList.toggle("hidden", !isGateArena || cfg.source_mode !== "sim");
    $("panelReal").classList.toggle("hidden", cfg.source_mode !== "real");
    $("realGateRaceBox").classList.toggle("hidden", !isGateArena || cfg.source_mode !== "real");
    $("panelRecording").classList.toggle("hidden", cfg.source_mode !== "recording");

    // Sync Physical Car Connection Transport (PC WiFi vs USB Relay)
    const carTransport = cfg.car_transport || "wifi";
    const isUsbRelay = carTransport === "usb_relay";
    document.querySelectorAll("#carTransportGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.transport === carTransport);
    });
    $("usbTransportNote").classList.toggle("hidden", !isUsbRelay);
    $("btnRefreshCarPresets").disabled = isUsbRelay;
    $("carPresetLabel").textContent = isUsbRelay
      ? "Car Calibration Preset (used over USB Relay)"
      : "Car Calibration Preset (auto-selected by WiFi)";

    // Sync Real-Car Gate Traffic Light & 2-Car Competition Mode controls
    $("toggleGateWaitTrafficLight").checked = cfg.gate_wait_for_traffic_light !== false;
    $("toggleGateRaceMode").checked = Boolean(cfg.gate_race_mode);
    document.querySelectorAll("#gateCarIdGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.carId) === Number(cfg.gate_car_id || 1));
    });

    // Manual pad & Autonomous speed box visibility
    const showManual = cfg.drive_mode === "manual" && !isRecording;
    $("manualCard").classList.toggle("hidden", !showManual);
    $("autoSpeedBox").classList.toggle("hidden", showManual);

    // Sync Gate Arena panel controls
    document.querySelectorAll("#gateFloorGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.floor === (cfg.gate_floor_theme || "lab_tiles"));
    });
    document.querySelectorAll("#gateDiffGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.diff === (cfg.gate_difficulty || "standard"));
    });
    document.querySelectorAll("#gateRealismGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.realism === (cfg.gate_realism_profile || "realistic"));
    });
    document.querySelectorAll("#gateLightGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.light === (cfg.gate_traffic_light_mode || "auto"));
    });
    if (document.activeElement !== $("gateSeedInput") && cfg.gate_seed != null) {
      $("gateSeedInput").value = String(cfg.gate_seed);
    }
    const gateDelay = Math.round(cfg.sim_delay_ms ?? 240);
    if (document.activeElement !== $("gateDelayRange")) {
      $("gateDelayRange").value = String(gateDelay);
      $("gateDelayVal").textContent = `${gateDelay} ms`;
    }

    // Sync Autonomous speed slider & presets
    const autoSpd = Math.round(cfg.auto_speed_pct ?? 100);
    if (document.activeElement !== $("autoSpeedRange")) {
      $("autoSpeedRange").value = String(autoSpd);
      $("autoSpeedVal").textContent = `${autoSpd}%`;
    }
    document.querySelectorAll("#autoSpeedPresets .preset-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.speed) === autoSpd);
    });

    // Track buttons active state
    document.querySelectorAll("#trackGrid .track-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.trackPath === cfg.track_path);
    });

    // Theme buttons active state
    document.querySelectorAll("#themeGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.theme === cfg.theme);
    });

    // Sync Simulator Delay slider & presets (100-1000 ms)
    const simDelay = Math.round(cfg.sim_delay_ms ?? 400);
    if (document.activeElement !== $("simDelayRange")) {
      $("simDelayRange").value = String(simDelay);
      $("simDelayVal").textContent = `${simDelay} ms`;
    }
    document.querySelectorAll("#simDelayPresets .preset-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.delay) === simDelay);
    });

    // Sync checkboxes & inputs (avoid clobbering while user types)
    $("toggleOverlay").checked = Boolean(cfg.overlay_enabled);
    $("toggleDryRun").checked = Boolean(cfg.car_dry_run);
    $("toggleAutoDelay").checked = cfg.auto_delay_calibration !== false;
    $("toggleLoopVideo").checked = Boolean(cfg.loop_video);
    $("toggleRecord").checked = Boolean(cfg.record_enabled);
    if (tel.measured_delay_ms != null) {
      const fTxt = tel.delay_frames != null ? ` (${tel.delay_frames} frames)` : "";
      $("autoDelayStatus").textContent = `Measured: ${Math.round(tel.measured_delay_ms)} ms${fTxt}`;
    } else {
      $("autoDelayStatus").textContent = "1 short wheel pulse sets delay buffer automatically";
    }
    const presetSel = $("carPresetSelect");
    if (document.activeElement !== presetSel && cfg.car_config_path) {
      if ([...presetSel.options].some((o) => o.value === cfg.car_config_path)) {
        presetSel.value = cfg.car_config_path;
      }
    }
    if (cfg.source_mode === "real") {
      const optCal = state.options?.calibration;
      if (
        (cfg.car_config_path && optCal?.path && cfg.car_config_path !== optCal.path) ||
        (optCal?.transport && optCal.transport !== carTransport)
      ) {
        apiGet("/api/options").then((opts) => renderOptions(opts)).catch(() => {});
      } else {
        renderCalibrationDraft();
      }
    }
    if (document.activeElement !== $("manualSpeedRange")) {
      const spd = Math.round(cfg.manual_target_speed ?? 60);
      $("manualSpeedRange").value = String(spd);
      $("manualSpeedVal").textContent = `${spd}%`;
    }
    if (document.activeElement !== $("videoSelect") && cfg.video_path) {
      const sel = $("videoSelect");
      if ([...sel.options].some((o) => o.value === cfg.video_path)) {
        sel.value = cfg.video_path;
      }
    }

    // Video overlay pills (hide redundant pills when recorded overlay HUD is active)
    const overlayOn = Boolean(cfg.overlay_enabled);
    const modeShort = (cfg.source_mode || "sim").toUpperCase();
    const driveShort = isRecording ? "OPEN-LOOP" : (cfg.drive_mode || "auto").toUpperCase();
    $("pillMode").textContent = `${modeShort} • ${driveShort}`;
    $("pillOverlay").textContent = overlayOn ? "OVERLAY ON" : "OVERLAY OFF";
    $("pillFps").textContent = `${(tel.fps ?? 0).toFixed(1)} FPS`;
    $("videoPills").classList.toggle("hidden", overlayOn && Boolean(st.running));
    $("offTrackBanner").classList.toggle("hidden", !tel.is_off_track);

    // Deduplicate telemetry below viewport when the recorded overlay already displays those gauges/metrics
    $("telemetryCard").classList.toggle("compact", overlayOn);

    // Gauges (visible when overlay is OFF)
    const wheel = Number(tel.wheel ?? 50);
    const speed = Number(tel.speed ?? 0);
    $("telWheelText").textContent = `${wheel.toFixed(1)}% (${steerLabel(wheel)})`;
    $("telWheelKnob").style.left = `${wheel}%`;
    const fillLeft = Math.min(50, wheel);
    const fillWidth = Math.abs(wheel - 50);
    $("telWheelFill").style.left = `${fillLeft}%`;
    $("telWheelFill").style.width = `${fillWidth}%`;

    const revTag = speed < -0.5 ? " REV" : "";
    $("telSpeedText").textContent = tel.speed_mps != null
      ? `${speed.toFixed(1)}%${revTag} (${tel.speed_mps.toFixed(2)} m/s)`
      : `${speed.toFixed(1)}%${revTag}`;
    $("telSpeedFill").style.width = `${Math.min(100, Math.abs(speed))}%`;
    $("telSpeedFill").classList.toggle("reverse", speed < -0.5);

    // Telemetry metrics
    const fStatus = $("telFrameStatus");
    if (tel.frame_valid === false) {
      fStatus.textContent = `REJ (${tel.rejection_reason || "bad"})`;
      fStatus.className = "metric-val bad";
    } else {
      fStatus.textContent = "OK";
      fStatus.className = "metric-val ok";
    }

    $("telTrackName").textContent = st.track_name || "—";
    $("metricLapLabel").textContent = isGateArena ? "Gates Passed" : "Lap";
    $("telLap").textContent = tel.lap != null ? String(tel.lap) : "—";
    $("telTime").textContent = `${(tel.elapsed_time ?? 0).toFixed(1)}s`;
    $("telLat").textContent = tel.lateral_offset != null
      ? `${tel.lateral_offset >= 0 ? "+" : ""}${tel.lateral_offset.toFixed(2)}`
      : "—";
    $("telFps").textContent = (tel.fps ?? 0).toFixed(1);

    // Gate Arena telemetry metrics
    const showGateMetrics = isGateArena;
    $("metricTargetGate").classList.toggle("hidden", !showGateMetrics);
    $("metricTrafficLight").classList.toggle("hidden", !showGateMetrics);
    $("metricGateHits").classList.toggle("hidden", !showGateMetrics || cfg.source_mode !== "sim");
    $("metricMappedGates").classList.toggle("hidden", !showGateMetrics);
    if (showGateMetrics) {
      const totalG = tel.gate_count ?? 10;
      $("telTargetGate").textContent = tel.race_finished
        ? "DONE!"
        : `${tel.target_gate ?? 1} / ${totalG}`;
      const tlState = (tel.traffic_light_state || "red").toUpperCase();
      $("telTrafficLight").textContent = tel.false_start ? `${tlState} (FALSE)` : tlState;
      $("telTrafficLight").className = "metric-val " + (tlState === "GREEN" && !tel.false_start ? "ok" : "bad");
      $("telGateHits").textContent = String(tel.gate_collision_count ?? 0);
      $("telMappedGates").textContent = `${tel.mapped_gates_count ?? 0} / ${totalG}`;
      $("offTrackBanner").textContent = tel.false_start ? "FALSE START" : "WALL / PROP HIT";
    } else {
      $("offTrackBanner").textContent = "OFF TRACK";
    }

    const hasSpeedMps = tel.speed_mps != null;
    $("metricSpeedMps").classList.toggle("hidden", !hasSpeedMps);
    if (hasSpeedMps) {
      $("telSpeedMps").textContent = `${tel.speed_mps.toFixed(2)} m/s`;
    }

    const hasDelay = cfg.source_mode === "real" && tel.measured_delay_ms != null;
    $("metricDelay").classList.toggle("hidden", !hasDelay);
    if (hasDelay) {
      const fTxt = tel.delay_frames != null ? ` (${tel.delay_frames}f)` : "";
      $("telDelay").textContent = `${Math.round(tel.measured_delay_ms)} ms${fTxt}`;
    }

    showError(st.last_error || null);
  }

  function renderOverheadStatus(oh) {
    const enabled = Boolean(oh.enabled);
    const mode = oh.mode || "off";
    const active = Boolean(oh.active);
    const camIdx = Number(oh.camera_index ?? 0);
    const resKey = `${Number(oh.width ?? 640)}x${Number(oh.height ?? 480)}`;

    $("toggleOverhead").checked = enabled;

    const camSel = $("overheadCameraSelect");
    if (document.activeElement !== camSel) {
      if (![...camSel.options].some((o) => Number(o.value) === camIdx)) {
        const opt = document.createElement("option");
        opt.value = String(camIdx);
        opt.textContent = `Camera ${camIdx}`;
        camSel.appendChild(opt);
      }
      camSel.value = String(camIdx);
    }

    const resSel = $("overheadResolutionSelect");
    if (document.activeElement !== resSel) {
      if ([...resSel.options].some((o) => o.value === resKey)) {
        resSel.value = resKey;
      }
    }

    // Sidebar info box
    const infoLines = [];
    if (mode === "webcam" && active) {
      infoLines.push(`Status : LIVE (Camera ${camIdx})`);
      infoLines.push(`Stream : ${oh.resolution || resKey} @ ${(oh.fps ?? 0).toFixed(1)} FPS`);
      infoLines.push(`Record : ${oh.recording ? "SAVING overhead.mp4" : "Ready (follows Record Session)"}`);
    } else if (mode === "connecting") {
      infoLines.push(`Status : CONNECTING (Camera ${camIdx})...`);
      infoLines.push("Stream : Opening USB webcam, please wait");
    } else if (mode === "replay" && active) {
      infoLines.push("Status : REPLAY (overhead.mp4)");
      infoLines.push(`Stream : ${oh.resolution || "—"} @ ${(oh.fps ?? 0).toFixed(1)} FPS`);
    } else if (mode === "error" || oh.error) {
      infoLines.push(`Status : ERROR (Camera ${camIdx})`);
      infoLines.push(`Detail : ${oh.error || "Failed to open webcam"}`);
    } else {
      infoLines.push("Status : OFF (turn switch ON to preview & record)");
    }
    if (state.overheadScanNote) {
      infoLines.push(`Scan   : ${state.overheadScanNote}`);
    }
    const infoBox = $("overheadInfoBox");
    infoBox.style.whiteSpace = "pre-line";
    infoBox.textContent = infoLines.join("\n");

    // Side-by-side overhead pane visibility (sits right of main camera like the simulator minimap)
    const hasOverhead = enabled || mode === "replay" || mode === "connecting" || Boolean(oh.error);
    const showPane = hasOverhead && !state.overheadPreviewCollapsed;
    $("overheadCard").classList.toggle("hidden", !showPane);
    $("btnShowOverhead").classList.toggle("hidden", !(hasOverhead && state.overheadPreviewCollapsed));
    $("overheadCardTitle").textContent =
      mode === "replay" ? "Overhead" : `Cam ${camIdx}`;

    const pill = $("overheadStatusPill");
    if (mode === "webcam" && active) {
      pill.textContent = `LIVE • ${(oh.fps ?? 0).toFixed(0)} FPS`;
    } else if (mode === "connecting") {
      pill.textContent = "CONNECTING";
    } else if (mode === "replay" && active) {
      pill.textContent = "REPLAY";
    } else if (mode === "error") {
      pill.textContent = "ERROR";
    } else {
      pill.textContent = "OFF";
    }

    $("overheadRecBadge").classList.toggle("hidden", !oh.recording);

    const errBanner = $("overheadErrorBanner");
    if (oh.error) {
      errBanner.textContent = oh.error;
      errBanner.classList.remove("hidden");
    } else {
      errBanner.textContent = "";
      errBanner.classList.add("hidden");
    }

    // Preview image stream lifecycle (disconnect MJPEG when hidden/off to save resources)
    const wrap = $("overheadStreamWrap");
    const img = $("overheadStream");
    const shouldStream =
      showPane && (mode === "webcam" || mode === "replay" || mode === "connecting");
    wrap.classList.toggle("hidden", !shouldStream);
    $("btnToggleOverheadPreview").textContent = "Hide";

    if (shouldStream && !state.overheadStreamActive) {
      state.overheadStreamActive = true;
      img.src = `/overhead.mjpg?t=${Date.now()}`;
    } else if (!shouldStream && state.overheadStreamActive) {
      state.overheadStreamActive = false;
      img.removeAttribute("src");
    }
  }

  async function scanOverheadCameras(silent = false) {
    const btn = $("btnScanCameras");
    const prevText = btn.textContent;
    if (!silent) {
      btn.disabled = true;
      btn.textContent = "Scanning...";
    }
    try {
      const data = await apiGet("/api/overhead/cameras");
      const cams = data.cameras || [];
      state.scannedCameras = cams;
      const sel = $("overheadCameraSelect");
      const activeIdx = String(state.status?.overhead?.camera_index ?? sel.value ?? "0");
      sel.innerHTML = "";
      if (cams.length === 0) {
        state.overheadScanNote = "No webcams detected";
        for (let i = 0; i < 4; i++) {
          const opt = document.createElement("option");
          opt.value = String(i);
          opt.textContent = `Camera ${i} (not detected)`;
          sel.appendChild(opt);
        }
      } else {
        state.overheadScanNote = `Found ${cams.length} camera${cams.length === 1 ? "" : "s"}`;
        for (const c of cams) {
          const opt = document.createElement("option");
          opt.value = String(c.index);
          opt.textContent = c.label;
          sel.appendChild(opt);
        }
      }
      if (![...sel.options].some((o) => o.value === activeIdx)) {
        const opt = document.createElement("option");
        opt.value = activeIdx;
        opt.textContent = `Camera ${activeIdx}`;
        sel.appendChild(opt);
      }
      sel.value = activeIdx;
      if (state.status?.overhead) {
        renderOverheadStatus(state.status.overhead);
      }
      if (!silent) showError(null);
    } catch (err) {
      if (!silent) showError(`Camera scan failed: ${err.message}`);
    } finally {
      if (!silent) {
        btn.disabled = false;
        btn.textContent = prevText;
      }
    }
  }

  // --- Actions ---

  async function applySettings(updates) {
    const epoch = ++state.statusEpoch;
    try {
      const st = await apiPost("/api/settings", updates);
      if (epoch === state.statusEpoch) {
        renderStatus(st);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  async function startSession() {
    try {
      const customVideo = $("videoPathCustom").value.trim();
      const selectedVideo = $("videoSelect").value;
      const payload = {
        record_name: $("recordNameInput").value.trim(),
      };
      if (state.status?.config?.source_mode === "recording") {
        payload.video_path = customVideo || selectedVideo;
      }
      const st = await apiPost("/api/start", payload);
      renderStatus(st);
    } catch (err) {
      showError(err.message);
    }
  }

  async function stopSession() {
    releaseAllManualKeys();
    try {
      const st = await apiPost("/api/stop");
      renderStatus(st);
    } catch (err) {
      showError(err.message);
    }
  }

  async function triggerEstop() {
    releaseAllManualKeys();
    try {
      const st = await apiPost("/api/estop");
      renderStatus(st);
    } catch (err) {
      showError(err.message);
    }
  }

  async function resetSession() {
    try {
      const st = await apiPost("/api/reset");
      renderStatus(st);
    } catch (err) {
      showError(err.message);
    }
  }

  // --- Manual Driving (Keyboard + Pointer Touch Hold + 10Hz Keepalive) ---

  function isManualActive() {
    const cfg = state.status?.config;
    return Boolean(state.status?.running && cfg && cfg.drive_mode === "manual" && cfg.source_mode !== "recording");
  }

  function anyManualPressed() {
    const m = state.manual;
    return m.forward || m.reverse || m.brake || m.left || m.right;
  }

  function syncDpadVisuals() {
    document.querySelectorAll(".dpad-btn").forEach((btn) => {
      const key = btn.dataset.key;
      btn.classList.toggle("pressed", Boolean(state.manual[key]));
    });
  }

  function sendManualNow() {
    fetch("/api/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.manual),
    }).catch(() => {});
  }

  function ensureManualHeartbeat() {
    if (anyManualPressed() && !state.manualTimer) {
      state.manualTimer = setInterval(() => {
        if (anyManualPressed()) {
          sendManualNow();
        } else {
          clearInterval(state.manualTimer);
          state.manualTimer = null;
        }
      }, 100);
    } else if (!anyManualPressed() && state.manualTimer) {
      clearInterval(state.manualTimer);
      state.manualTimer = null;
    }
  }

  function setManualKey(name, pressed) {
    if (state.manual[name] === pressed) return;
    state.manual[name] = pressed;
    syncDpadVisuals();
    sendManualNow();
    ensureManualHeartbeat();
  }

  function releaseAllManualKeys() {
    const hadAny = anyManualPressed();
    state.manual = { forward: false, reverse: false, brake: false, left: false, right: false };
    syncDpadVisuals();
    ensureManualHeartbeat();
    if (hadAny) sendManualNow();
  }

  const KEY_MAP = {
    KeyW: "forward",
    ArrowUp: "forward",
    KeyS: "reverse",
    ArrowDown: "reverse",
    Space: "brake",
    KeyA: "left",
    ArrowLeft: "left",
    KeyD: "right",
    ArrowRight: "right",
  };

  function isTypingInInput(el) {
    if (!el) return false;
    const tag = el.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }

  window.addEventListener("keydown", (e) => {
    if (e.code === "Escape") {
      e.preventDefault();
      triggerEstop();
      return;
    }
    if (isTypingInInput(document.activeElement)) return;

    if (e.code === "KeyO" && !e.repeat) {
      const next = !$("toggleOverlay").checked;
      applySettings({ overlay_enabled: next });
      return;
    }
    if (e.code === "KeyR" && !e.repeat) {
      resetSession();
      return;
    }

    const mapped = KEY_MAP[e.code];
    if (mapped && isManualActive()) {
      e.preventDefault();
      setManualKey(mapped, true);
    }
  });

  window.addEventListener("keyup", (e) => {
    const mapped = KEY_MAP[e.code];
    if (mapped) {
      setManualKey(mapped, false);
    }
  });

  window.addEventListener("blur", () => releaseAllManualKeys());

  // --- Wire UI Events ---

  function bindEvents() {
    $("btnStart").addEventListener("click", startSession);
    $("btnStop").addEventListener("click", stopSession);
    $("btnReset").addEventListener("click", resetSession);
    $("btnEstopTop").addEventListener("click", triggerEstop);
    $("btnEstopPanel").addEventListener("click", triggerEstop);

    document.querySelectorAll("#arenaModeGroup .arena-tab").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ arena_mode: btn.dataset.arena }));
    });

    document.querySelectorAll("#gateFloorGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ gate_floor_theme: btn.dataset.floor }));
    });

    document.querySelectorAll("#gateDiffGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ gate_difficulty: btn.dataset.diff }));
    });

    document.querySelectorAll("#gateRealismGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ gate_realism_profile: btn.dataset.realism }));
    });

    document.querySelectorAll("#gateLightGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ gate_traffic_light_mode: btn.dataset.light }));
    });

    $("gateSeedInput").addEventListener("change", (e) => {
      const v = Math.max(0, Math.min(999999, Math.round(Number(e.target.value) || 0)));
      applySettings({ gate_seed: v });
    });

    $("btnRandomGateSeed").addEventListener("click", () => {
      const nextSeed = Math.floor(Math.random() * 90000) + 1;
      $("gateSeedInput").value = String(nextSeed);
      applySettings({ gate_seed: nextSeed });
    });

    $("gateDelayRange").addEventListener("input", (e) => {
      $("gateDelayVal").textContent = `${e.target.value} ms`;
    });

    $("gateDelayRange").addEventListener("change", (e) => {
      applySettings({ sim_delay_ms: Number(e.target.value) });
    });

    $("toggleGateWaitTrafficLight").addEventListener("change", (e) => {
      applySettings({ gate_wait_for_traffic_light: e.target.checked });
    });

    $("toggleGateRaceMode").addEventListener("change", (e) => {
      applySettings({ gate_race_mode: e.target.checked });
    });

    document.querySelectorAll("#gateCarIdGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ gate_car_id: Number(btn.dataset.carId) }));
    });

    document.querySelectorAll("#sourceModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await applySettings({ source_mode: btn.dataset.source });
        if (btn.dataset.source === "real") {
          try {
            renderOptions(await apiGet("/api/options"));
          } catch (_) {}
        }
      });
    });

    document.querySelectorAll("#driveModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ drive_mode: btn.dataset.drive }));
    });

    document.querySelectorAll("#themeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ theme: btn.dataset.theme }));
    });

    $("toggleOverlay").addEventListener("change", (e) => {
      applySettings({ overlay_enabled: e.target.checked });
    });

    $("toggleDryRun").addEventListener("change", (e) => {
      applySettings({ car_dry_run: e.target.checked });
    });

    $("toggleAutoDelay").addEventListener("change", (e) => {
      applySettings({ auto_delay_calibration: e.target.checked });
    });

    document.querySelectorAll("#carTransportGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await applySettings({ car_transport: btn.dataset.transport });
        try {
          renderOptions(await apiGet("/api/options"));
        } catch (err) {
          showError(err.message);
        }
      });
    });

    $("carPresetSelect").addEventListener("change", async (e) => {
      await applySettings({ car_config_path: e.target.value });
      try {
        renderOptions(await apiGet("/api/options"));
      } catch (err) {
        showError(err.message);
      }
    });

    $("btnRefreshCarPresets").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/car/detect-wifi");
        if (res.status) renderStatus(res.status);
        if (res.options) renderOptions(res.options);
        showError(null);
      } catch (err) {
        showError(err.message);
      }
    });

    $("calWifiSsid").addEventListener("input", (e) => {
      state.calDraft.wifiSsid = e.target.value.trim();
    });

    $("btnUseCurrentWifi").addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/car/detect-wifi");
        const liveSsid = res.wifi_ssid || "";
        if (liveSsid) {
          state.calDraft.wifiSsid = liveSsid;
          $("calWifiSsid").value = liveSsid;
        }
        if (res.status) renderStatus(res.status);
        showError(null);
      } catch (err) {
        showError(err.message);
      }
    });

    $("calSteerRange").addEventListener("input", (e) => {
      sendSteerTestByte(Number(e.target.value));
    });

    document.querySelectorAll("#steerNudgeRow [data-nudge]").forEach((btn) => {
      btn.addEventListener("click", () => {
        sendSteerTestByte(state.calDraft.testByte + Number(btn.dataset.nudge));
      });
    });

    $("btnCalTestCenter").addEventListener("click", () => {
      sendSteerTestByte(state.calDraft.center);
    });

    $("btnSetLeft").addEventListener("click", () => {
      state.calDraft.min = state.calDraft.testByte;
      renderCalibrationDraft();
    });

    $("btnSetCenter").addEventListener("click", () => {
      state.calDraft.center = state.calDraft.testByte;
      renderCalibrationDraft();
    });

    $("btnSetRight").addEventListener("click", () => {
      state.calDraft.max = state.calDraft.testByte;
      renderCalibrationDraft();
    });

    $("calInvertSteer").addEventListener("change", (e) => {
      state.calDraft.invert = e.target.checked;
      renderCalibrationDraft();
    });

    $("calThrottleRange").addEventListener("input", (e) => {
      state.calDraft.tTestByte = Math.max(56, Math.min(200, Number(e.target.value)));
      renderCalibrationDraft();
    });

    document.querySelectorAll("#throttleNudgeRow [data-nudge]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.calDraft.tTestByte = Math.max(56, Math.min(200, state.calDraft.tTestByte + Number(btn.dataset.nudge)));
        renderCalibrationDraft();
      });
    });

    $("btnCalTestThrottle").addEventListener("click", () => {
      sendThrottlePulse(state.calDraft.tTestByte, 0.25);
    });

    $("btnCalStopThrottle").addEventListener("click", () => {
      sendThrottlePulse(state.calDraft.tStop, 0.05);
    });

    $("btnCalResetStop").addEventListener("click", () => {
      state.calDraft.tTestByte = state.calDraft.tStop;
      renderCalibrationDraft();
    });

    $("btnSetThrotMin").addEventListener("click", () => {
      state.calDraft.tMin = state.calDraft.tTestByte;
      renderCalibrationDraft();
    });

    $("btnSetThrotMax").addEventListener("click", () => {
      state.calDraft.tMax = state.calDraft.tTestByte;
      renderCalibrationDraft();
    });

    $("btnSetThrotMinRev").addEventListener("click", () => {
      state.calDraft.tMinRev = state.calDraft.tTestByte;
      renderCalibrationDraft();
    });

    $("btnSetThrotMaxRev").addEventListener("click", () => {
      state.calDraft.tMaxRev = state.calDraft.tTestByte;
      renderCalibrationDraft();
    });

    $("calSpeedScaleRange").addEventListener("input", (e) => {
      state.calDraft.scalePct = Math.max(50, Math.min(100, Number(e.target.value)));
      renderCalibrationDraft();
    });

    $("calInvertThrottle").addEventListener("change", (e) => {
      state.calDraft.tInvert = e.target.checked;
      renderCalibrationDraft();
    });

    $("calWeakInTurns").addEventListener("change", (e) => {
      state.calDraft.weakInTurns = e.target.checked;
      renderCalibrationDraft();
    });

    $("btnSaveCarPreset").addEventListener("click", async () => {
      const msgEl = $("calSaveMsg");
      try {
        const res = await apiPost("/api/car/calibration/save", {
          preset_name: $("calPresetName").value.trim() || null,
          steering_center: state.calDraft.center,
          steering_min: state.calDraft.min,
          steering_max: state.calDraft.max,
          invert_steering: state.calDraft.invert,
          throttle_min_forward: state.calDraft.tMin,
          throttle_max_forward: state.calDraft.tMax,
          throttle_min_reverse: state.calDraft.tMinRev,
          throttle_max_reverse: state.calDraft.tMaxRev,
          invert_throttle: state.calDraft.tInvert,
          speed_scale: state.calDraft.scalePct / 100.0,
          weak_in_turns: state.calDraft.weakInTurns,
          wifi_ssid: $("calWifiSsid").value.trim(),
        });
        if (res.options) renderOptions(res.options);
        if (res.status) renderStatus(res.status);
        $("calPresetName").value = "";
        msgEl.textContent = `Saved preset -> ${res.path}`;
        msgEl.classList.remove("hidden");
        showError(null);
      } catch (err) {
        msgEl.classList.add("hidden");
        showError(err.message);
      }
    });

    $("toggleLoopVideo").addEventListener("change", (e) => {
      applySettings({ loop_video: e.target.checked });
    });

    $("toggleRecord").addEventListener("change", (e) => {
      applySettings({
        record_enabled: e.target.checked,
        record_name: $("recordNameInput").value.trim(),
      });
    });

    $("toggleOverhead").addEventListener("change", (e) => {
      const resParts = $("overheadResolutionSelect").value.split("x");
      applySettings({
        overhead_enabled: e.target.checked,
        overhead_camera_index: Number($("overheadCameraSelect").value || 0),
        overhead_width: Number(resParts[0] || 640),
        overhead_height: Number(resParts[1] || 480),
      });
    });

    $("overheadCameraSelect").addEventListener("change", (e) => {
      applySettings({ overhead_camera_index: Number(e.target.value) });
    });

    $("overheadResolutionSelect").addEventListener("change", (e) => {
      const parts = e.target.value.split("x");
      if (parts.length === 2) {
        applySettings({
          overhead_width: Number(parts[0]),
          overhead_height: Number(parts[1]),
        });
      }
    });

    $("btnScanCameras").addEventListener("click", () => scanOverheadCameras(false));

    $("btnToggleOverheadPreview").addEventListener("click", () => {
      state.overheadPreviewCollapsed = true;
      if (state.status?.overhead) {
        renderOverheadStatus(state.status.overhead);
      }
    });

    $("btnShowOverhead").addEventListener("click", () => {
      state.overheadPreviewCollapsed = false;
      if (state.status?.overhead) {
        renderOverheadStatus(state.status.overhead);
      }
    });

    $("videoSelect").addEventListener("change", (e) => {
      $("videoPathCustom").value = "";
      applySettings({ video_path: e.target.value });
    });

    $("videoPathCustom").addEventListener("change", (e) => {
      const val = e.target.value.trim();
      if (val) applySettings({ video_path: val });
    });

    $("btnRefreshVideos").addEventListener("click", async () => {
      try {
        renderOptions(await apiGet("/api/options"));
      } catch (err) {
        showError(err.message);
      }
    });

    $("autoSpeedRange").addEventListener("input", (e) => {
      $("autoSpeedVal").textContent = `${e.target.value}%`;
    });

    $("autoSpeedRange").addEventListener("change", (e) => {
      applySettings({ auto_speed_pct: Number(e.target.value) });
    });

    document.querySelectorAll("#autoSpeedPresets .preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.speed);
        $("autoSpeedRange").value = String(val);
        $("autoSpeedVal").textContent = `${val}%`;
        applySettings({ auto_speed_pct: val });
      });
    });

    $("manualSpeedRange").addEventListener("input", (e) => {
      $("manualSpeedVal").textContent = `${e.target.value}%`;
    });

    $("manualSpeedRange").addEventListener("change", (e) => {
      applySettings({ manual_target_speed: Number(e.target.value) });
    });

    $("simDelayRange").addEventListener("input", (e) => {
      $("simDelayVal").textContent = `${e.target.value} ms`;
    });

    $("simDelayRange").addEventListener("change", (e) => {
      applySettings({ sim_delay_ms: Number(e.target.value) });
    });

    document.querySelectorAll("#simDelayPresets .preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.delay);
        $("simDelayRange").value = String(val);
        $("simDelayVal").textContent = `${val} ms`;
        applySettings({ sim_delay_ms: val });
      });
    });

    // Pointer hold events for touch/mouse D-pad (supports multi-touch on smartphones!)
    document.querySelectorAll(".dpad-btn").forEach((btn) => {
      const key = btn.dataset.key;
      const press = (ev) => {
        ev.preventDefault();
        btn.setPointerCapture?.(ev.pointerId);
        setManualKey(key, true);
      };
      const release = (ev) => {
        ev.preventDefault();
        setManualKey(key, false);
      };
      btn.addEventListener("pointerdown", press);
      btn.addEventListener("pointerup", release);
      btn.addEventListener("pointercancel", release);
      btn.addEventListener("lostpointercapture", release);
    });

    const raceLink = $("linkRaceSpectator");
    if (raceLink) {
      const host = window.location.hostname || "127.0.0.1";
      raceLink.href = `${window.location.protocol}//${host}:8090/race`;
    }

    // Reconnect MJPEG streams cleanly if dropped
    const img = $("videoStream");
    img.addEventListener("error", () => {
      setTimeout(() => {
        img.src = `/stream.mjpg?t=${Date.now()}`;
      }, 1000);
    });

    const ohImg = $("overheadStream");
    ohImg.addEventListener("error", () => {
      if (!state.overheadStreamActive) return;
      setTimeout(() => {
        if (state.overheadStreamActive) {
          ohImg.src = `/overhead.mjpg?t=${Date.now()}`;
        }
      }, 1000);
    });
  }

  // --- Bootstrap & Polling ---

  async function init() {
    bindEvents();
    try {
      const [opts, st] = await Promise.all([apiGet("/api/options"), apiGet("/api/status")]);
      renderOptions(opts);
      renderStatus(st);
      scanOverheadCameras(true);
    } catch (err) {
      showError(`Failed to connect to server: ${err.message}`);
    }

    setInterval(async () => {
      const epoch = state.statusEpoch;
      try {
        const st = await apiGet("/api/status");
        if (epoch === state.statusEpoch) {
          renderStatus(st);
        }
      } catch (_) {}
    }, 200);
  }

  init();
})();

