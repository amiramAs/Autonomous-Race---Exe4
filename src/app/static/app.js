/* Autonomous Race — Unified Web Control Center Client (zero external dependencies) */

(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    options: { tracks: [], themes: [], videos: [], calibration: {} },
    status: null,
    manual: { forward: false, brake: false, left: false, right: false },
    manualTimer: null,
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

    // Real Car Calibration info
    const cal = opts.calibration || {};
    $("carCalInfo").innerHTML = [
      `Config : ${cal.path || "configs/car_calibration.yaml"}`,
      `Car IP : ${cal.car_ip || "172.16.11.1"}:${cal.control_port || 23458}`,
      `RTSP   : ${cal.rtsp_url || "rtsp://172.16.11.1/live/ch00_1"}`,
      `Scale  : ${Math.round((cal.speed_scale ?? 0.7) * 100)}% max throttle`,
    ].join("<br>");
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
    const isRecActive = Boolean(st.recording_dir);
    $("recBadge").classList.toggle("hidden", !isRecActive);
    const recBox = $("recPathBox");
    if (isRecActive) {
      recBox.textContent = `Recording to: ${st.recording_dir}`;
      recBox.classList.remove("hidden");
    } else {
      recBox.classList.add("hidden");
    }

    // Start / Stop buttons
    $("btnStart").disabled = Boolean(st.running);
    $("btnStop").disabled = !st.running;

    // Source Mode buttons
    document.querySelectorAll("#sourceModeGroup .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.source === cfg.source_mode);
    });

    // Drive Mode buttons (manual disabled in recording mode)
    const isRecording = cfg.source_mode === "recording";
    document.querySelectorAll("#driveModeGroup .seg-btn").forEach((btn) => {
      const isManualBtn = btn.dataset.drive === "manual";
      btn.disabled = isRecording && isManualBtn;
      btn.classList.toggle(
        "active",
        isRecording ? btn.dataset.drive === "autonomous" : btn.dataset.drive === cfg.drive_mode
      );
    });
    $("recordingDriveNote").classList.toggle("hidden", !isRecording);

    // Panels visibility
    $("panelSim").classList.toggle("hidden", cfg.source_mode !== "sim");
    $("panelReal").classList.toggle("hidden", cfg.source_mode !== "real");
    $("panelRecording").classList.toggle("hidden", cfg.source_mode !== "recording");

    // Manual pad & Autonomous speed box visibility
    const showManual = cfg.drive_mode === "manual" && !isRecording;
    $("manualCard").classList.toggle("hidden", !showManual);
    $("autoSpeedBox").classList.toggle("hidden", showManual);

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
    $("toggleLoopVideo").checked = Boolean(cfg.loop_video);
    $("toggleRecord").checked = Boolean(cfg.record_enabled);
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

    // Video overlay pills
    const modeShort = (cfg.source_mode || "sim").toUpperCase();
    const driveShort = isRecording ? "OPEN-LOOP" : (cfg.drive_mode || "auto").toUpperCase();
    $("pillMode").textContent = `${modeShort} • ${driveShort}`;
    $("pillOverlay").textContent = cfg.overlay_enabled ? "OVERLAY ON" : "OVERLAY OFF";
    $("pillFps").textContent = `${(tel.fps ?? 0).toFixed(1)} FPS`;
    $("offTrackBanner").classList.toggle("hidden", !tel.is_off_track);

    // Gauges
    const wheel = Number(tel.wheel ?? 50);
    const speed = Number(tel.speed ?? 0);
    $("telWheelText").textContent = `${wheel.toFixed(1)}% (${steerLabel(wheel)})`;
    $("telWheelKnob").style.left = `${wheel}%`;
    const fillLeft = Math.min(50, wheel);
    const fillWidth = Math.abs(wheel - 50);
    $("telWheelFill").style.left = `${fillLeft}%`;
    $("telWheelFill").style.width = `${fillWidth}%`;

    $("telSpeedText").textContent = tel.speed_mps != null
      ? `${speed.toFixed(1)}% (${tel.speed_mps.toFixed(2)} m/s)`
      : `${speed.toFixed(1)}%`;
    $("telSpeedFill").style.width = `${speed}%`;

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
    $("telLap").textContent = tel.lap != null ? String(tel.lap) : "—";
    $("telTime").textContent = `${(tel.elapsed_time ?? 0).toFixed(1)}s`;
    $("telLat").textContent = tel.lateral_offset != null
      ? `${tel.lateral_offset >= 0 ? "+" : ""}${tel.lateral_offset.toFixed(2)}`
      : "—";
    $("telFps").textContent = (tel.fps ?? 0).toFixed(1);

    showError(st.last_error || null);
  }

  // --- Actions ---

  async function applySettings(updates) {
    try {
      const st = await apiPost("/api/settings", updates);
      renderStatus(st);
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
    return m.forward || m.brake || m.left || m.right;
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
    state.manual = { forward: false, brake: false, left: false, right: false };
    syncDpadVisuals();
    ensureManualHeartbeat();
    if (hadAny) sendManualNow();
  }

  const KEY_MAP = {
    KeyW: "forward",
    ArrowUp: "forward",
    KeyS: "brake",
    ArrowDown: "brake",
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

    document.querySelectorAll("#sourceModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySettings({ source_mode: btn.dataset.source }));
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

    $("toggleLoopVideo").addEventListener("change", (e) => {
      applySettings({ loop_video: e.target.checked });
    });

    $("toggleRecord").addEventListener("change", (e) => {
      applySettings({
        record_enabled: e.target.checked,
        record_name: $("recordNameInput").value.trim(),
      });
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

    // Reconnect MJPEG stream cleanly if dropped
    const img = $("videoStream");
    img.addEventListener("error", () => {
      setTimeout(() => {
        img.src = `/stream.mjpg?t=${Date.now()}`;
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
    } catch (err) {
      showError(`Failed to connect to server: ${err.message}`);
    }

    setInterval(async () => {
      try {
        const st = await apiGet("/api/status");
        renderStatus(st);
      } catch (_) {}
    }, 200);
  }

  init();
})();

