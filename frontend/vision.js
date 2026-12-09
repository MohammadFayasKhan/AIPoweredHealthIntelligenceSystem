/* ============================================================================
   HEALTH VISION & WELLNESS AGENT FRONTEND CONTROLLER (ISOLATED MODULE)
   Live Browser Webcam + Upload Image + Live Face/Eye Landmark Overlay Canvas
   + 6-Agent Trace UI + Strict Consent & Retention Controls.
   Zero mock predictions, zero fabricated charts, zero static sample images.
   ============================================================================ */
(function () {
  "use strict";

  const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
  const ALLOWED_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

  const VisionState = {
    initialized: false,
    sourceMode: "webcam", // "webcam" | "upload" | "esp32"
    status: null,
    observations: [],
    recommendations: [],
    webcamStream: null,
    webcamTimer: null,
    webcamStarting: false,
    esp32Timer: null,
    esp32PollTimer: null,
    analyzing: false,
    selectedFile: null,
    selectedPreviewUrl: null,
    trendChart: null,
    trendPointIds: new Set(),
    lastWorkflowRunId: null,
    activeTimerId: null,
    activeTimerSeconds: 0,
    activeWorkflowRunId: null,
    activeActionType: null,
    inferencePaused: false,
    frameSeqCounter: 0,
    lastRenderedSeqId: 0,
    latestObservation: null,
    activeAnalysisId: null,
    activeBreakdown: null,
    activeGradcam: null,
    activeGradcamImg: null,
    gradcamAlpha: 0.45,
    multimodalSummary: null,
    overlayPrefs: {
      box: true,
      eyes: true,
      expr: true,
      conf: true,
      gradcam: false,
      mirror: false,
    },
    telemetry: {
      capTimes: [],
      infTimes: [],
      dropped: 0,
      lastLatencyMs: null,
      trackId: null,
    },
  };

  function el(id) {
    return typeof document !== "undefined" ? document.getElementById(id) : null;
  }

  function esc(str) {
    if (typeof escapeHTML === "function") return escapeHTML(str);
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function formatDurationHuman(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return "";
    const s = Math.max(0, Math.round(Number(sec)));
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
    return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
  }

  function formatClockTime(isoStr) {
    if (!isoStr) return "--";
    try {
      return new Date(isoStr).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    } catch (_) {
      return "--";
    }
  }

  async function visionApi(path, opts = {}) {
    const res = await fetch(`/api/v1/vision${path}`, opts);
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        msg = body.detail || msg;
      } catch (_) { }
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return res.json();
  }

  function setFeedback(msg, isErr = false) {
    const box = el("vision-feedback-msg");
    if (box) {
      box.textContent = msg || "";
      box.classList.toggle("is-error", Boolean(isErr));
    }
    if (isErr && typeof showToast === "function") {
      showToast(msg, "error");
    }
  }

  function clearOverlayCanvas() {
    const canvas = el("vision-overlay-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawOverlay(obs) {
    const canvas = el("vision-overlay-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const ov = obs && obs.overlay;
    if (!ov || !ov.face_box || !ov.frame_width || !ov.frame_height) return;

    const srcW = ov.frame_width;
    const srcH = ov.frame_height;
    const scale = Math.max(rect.width / srcW, rect.height / srcH);
    const offsetX = (rect.width - srcW * scale) / 2;
    const offsetY = (rect.height - srcH * scale) / 2;
    const mirrored = Boolean(VisionState.overlayPrefs.mirror);

    const mapX = (x) => {
      const px = x * scale + offsetX;
      return mirrored ? rect.width - px : px;
    };
    const mapY = (y) => y * scale + offsetY;

    const box = ov.face_box;
    const bw = box.w * scale;
    const bh = box.h * scale;
    const bx = mirrored ? mapX(box.x + box.w) : mapX(box.x);
    const by = mapY(box.y);

    const isWarn =
      obs.predicted_expression === "uncertain" ||
      obs.drowsiness_state === "early_drowsiness" ||
      obs.drowsiness_state === "sustained_drowsiness";
    const strokeColor = isWarn ? "#f59e0b" : "#10b981";

    // Optional live Grad-CAM heatmap aligned inside face bounding box
    if (VisionState.overlayPrefs.gradcam && VisionState.activeGradcamImg && VisionState.activeGradcamImg.complete) {
      ctx.save();
      ctx.globalAlpha = VisionState.gradcamAlpha;
      if (mirrored) {
        ctx.translate(bx + bw, by);
        ctx.scale(-1, 1);
        ctx.drawImage(VisionState.activeGradcamImg, 0, 0, bw, bh);
      } else {
        ctx.drawImage(VisionState.activeGradcamImg, bx, by, bw, bh);
      }
      ctx.restore();
    }

    // 1. Face detection bounding box (distinct from classification label)
    if (VisionState.overlayPrefs.box) {
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(bx, by, bw, bh);

      // Subtle bottom detection metadata tag (detector + session track ID)
      const detShort = ov.detector === "mediapipe_face_landmarker" ? "MediaPipe" : (ov.detector || "Detector");
      const detConf = ov.detection_confidence != null ? ` ${(ov.detection_confidence * 100).toFixed(0)}%` : "";
      const trk = ov.track_id || obs.track_id ? ` · ${ov.track_id || obs.track_id}` : "";
      const detText = `${detShort}${detConf}${trk}`;
      ctx.font = "500 10px Inter, system-ui, sans-serif";
      const detW = ctx.measureText(detText).width + 10;
      const detY = Math.min(rect.height - 18, by + bh + 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
      ctx.fillRect(Math.max(4, bx), detY, detW, 16);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(detText, Math.max(4, bx) + 5, detY + 11);
    }

    // 2. 6-point eye landmark contours (MediaPipe) or eye-box regions (OpenCV Haar fallback)
    if (VisionState.overlayPrefs.eyes) {
      const drawEyeContour = (pts) => {
        if (!pts || pts.length < 4) return;
        ctx.strokeStyle = "#38bdf8";
        ctx.fillStyle = "#38bdf8";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const px = mapX(pt[0]);
          const py = mapY(pt[1]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.stroke();
        pts.forEach((pt) => {
          ctx.beginPath();
          ctx.arc(mapX(pt[0]), mapY(pt[1]), 2.4, 0, Math.PI * 2);
          ctx.fill();
        });
      };
      const hasLandmarks =
        Array.isArray(ov.left_eye_points) &&
        ov.left_eye_points.length >= 4 &&
        Array.isArray(ov.right_eye_points) &&
        ov.right_eye_points.length >= 4;
      if (hasLandmarks) {
        drawEyeContour(ov.left_eye_points);
        drawEyeContour(ov.right_eye_points);
      } else if (Array.isArray(ov.eye_boxes) && ov.eye_boxes.length > 0) {
        ctx.strokeStyle = "#38bdf8";
        ctx.fillStyle = "#38bdf8";
        ctx.lineWidth = 1.5;
        ov.eye_boxes.forEach((eb) => {
          if (!Array.isArray(eb) || eb.length < 4) return;
          const [ex, ey, ew, eh] = eb;
          const ebw = ew * scale;
          const ebh = eh * scale;
          const ebx = mirrored ? mapX(ex + ew) : mapX(ex);
          const eby = mapY(ey);
          ctx.strokeRect(ebx, eby, ebw, ebh);
          ctx.beginPath();
          ctx.arc(ebx + ebw / 2, eby + ebh / 2, 2.5, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    }

    // 3. Expression / confidence HUD pill above face box
    if (VisionState.overlayPrefs.expr || VisionState.overlayPrefs.conf) {
      const parts = [];
      if (VisionState.overlayPrefs.expr) {
        parts.push(obs.predicted_expression ? obs.predicted_expression.toUpperCase() : "FACE");
      }
      if (VisionState.overlayPrefs.conf && obs.confidence != null) {
        parts.push(`${(obs.confidence * 100).toFixed(0)}%`);
      }
      if (obs.ear_value != null) {
        parts.push(`EAR ${obs.ear_value.toFixed(2)}`);
      }
      const hudText = parts.join(" · ");
      if (hudText) {
        ctx.font = "600 12px Inter, system-ui, sans-serif";
        const textW = ctx.measureText(hudText).width;
        const pillW = textW + 14;
        const pillH = 22;
        const pillX = Math.max(4, Math.min(rect.width - pillW - 4, bx));
        const pillY = Math.max(4, by - pillH - 4);

        ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
        ctx.fillRect(pillX, pillY, pillW, pillH);
        ctx.fillStyle = strokeColor;
        ctx.fillRect(pillX, pillY, 3, pillH);
        ctx.fillStyle = "#f8fafc";
        ctx.fillText(hudText, pillX + 8, pillY + 15);
      }
    }
  }

  function renderTelemetryBar() {
    const t = VisionState.telemetry;
    const now = performance.now();
    t.capTimes = t.capTimes.filter((ts) => now - ts <= 10000);
    t.infTimes = t.infTimes.filter((ts) => now - ts <= 10000);
    const calcFps = (arr) => {
      if (arr.length < 2) return arr.length === 1 ? "0.5" : "--";
      const span = Math.max(0.5, (arr[arr.length - 1] - arr[0]) / 1000);
      return ((arr.length - 1) / span).toFixed(1);
    };
    const capEl = el("v-tel-cap-fps");
    const infEl = el("v-tel-inf-fps");
    const latEl = el("v-tel-latency");
    const dropEl = el("v-tel-dropped");
    const trkEl = el("v-tel-track");
    if (capEl) capEl.textContent = calcFps(t.capTimes);
    if (infEl) infEl.textContent = calcFps(t.infTimes);
    if (latEl) latEl.textContent = t.lastLatencyMs != null ? `${Math.round(t.lastLatencyMs)} ms` : "-- ms";
    if (dropEl) dropEl.textContent = String(t.dropped);
    if (trkEl) trkEl.textContent = t.trackId || "--";
  }

  function renderProcessingStages(stages, timings) {
    const list = el("vision-stages-list");
    const pill = el("v-stages-total-pill");
    if (!list) return;
    if (!stages || !stages.length) {
      list.innerHTML = '<p class="muted-sm">Run a webcam frame or upload an image to inspect every CV stage, duration, and skip/abstention reason.</p>';
      if (pill) {
        pill.className = "pill pill-neutral";
        pill.textContent = "Idle";
      }
      return;
    }
    const totalMs = timings && timings.total_ms != null ? `${Number(timings.total_ms).toFixed(1)} ms total` : `${stages.length} stages`;
    if (pill) {
      pill.className = "pill pill-ok";
      pill.textContent = totalMs;
    }
    list.innerHTML = stages
      .map((s) => {
        const cls =
          s.status === "completed"
            ? "pill-ok"
            : s.status === "rejected" || s.status === "failed"
              ? "pill-caution"
              : "pill-neutral";
        const detailsJson = esc(JSON.stringify(s.details || {}, null, 2));
        return `<details class="vision-stage-item">
          <summary class="vision-stage-summary">
            <div>
              <strong>${esc(s.label || s.stage)}</strong>
              <span class="muted-sm" style="margin-left:6px;">${esc(s.summary || "")}</span>
            </div>
            <div class="vision-stage-meta">
              <span class="muted-sm">${Number(s.duration_ms || 0).toFixed(1)} ms</span>
              <span class="pill ${cls}">${esc(s.status)}</span>
            </div>
          </summary>
          <pre class="vision-stage-pre">${detailsJson}</pre>
        </details>`;
      })
      .join("");
  }

  function renderGradcamVisuals(gc) {
    const hmEl = el("v-art-heatmap");
    const blEl = el("v-art-blended");
    const metaEl = el("v-gradcam-meta");
    if (!gc) {
      if (hmEl) hmEl.innerHTML = '<span class="muted-sm">Click Compute Grad-CAM</span>';
      if (blEl) blEl.innerHTML = '<span class="muted-sm">Model attention only</span>';
      return;
    }
    VisionState.activeGradcam = gc;
    if (gc.available && gc.heatmap_data_uri && gc.blended_data_uri) {
      if (hmEl) hmEl.innerHTML = `<img src="${gc.heatmap_data_uri}" alt="Grad-CAM saliency heatmap for ${esc(gc.target_class)}" />`;
      if (blEl) blEl.innerHTML = `<img src="${gc.blended_data_uri}" alt="Blended Grad-CAM attribution for ${esc(gc.target_class)}" />`;
      if (metaEl) {
        metaEl.textContent = `Layer ${gc.target_layer} (${(gc.feature_map_shape || []).join("x")}) · Class: ${gc.target_class} (${((gc.target_probability || 0) * 100).toFixed(1)}%) · ${gc.latency_ms || 0} ms`;
      }
      const img = new Image();
      img.onload = () => {
        VisionState.activeGradcamImg = img;
        if (VisionState.latestObservation) drawOverlay(VisionState.latestObservation);
      };
      img.src = gc.heatmap_data_uri;
    } else {
      VisionState.activeGradcamImg = null;
      const reason = esc(gc.message || gc.status || "Grad-CAM unavailable");
      if (hmEl) hmEl.innerHTML = `<span class="muted-sm">${reason}</span>`;
      if (blEl) blEl.innerHTML = `<span class="muted-sm">${reason}</span>`;
      if (metaEl) metaEl.textContent = gc.message || "Grad-CAM not available for this selection.";
    }
  }

  function renderAnalysisBreakdown(bd) {
    if (!bd) return;
    VisionState.activeBreakdown = bd;
    VisionState.activeAnalysisId = bd.analysis_id;
    const cropEl = el("v-art-crop");
    const normEl = el("v-art-norm");
    const eyeWrap = el("vision-eye-inspector");
    const eyeThumb = el("v-art-eye");
    const eyeFormula = el("v-eye-formula-box");
    const btnGc = el("btn-vision-compute-gradcam");
    const clsSelect = el("v-gradcam-class-select");

    const arts = bd.artifacts || {};
    if (cropEl) {
      cropEl.innerHTML = arts.original_crop_data_uri
        ? `<img src="${arts.original_crop_data_uri}" alt="Extracted face crop" />`
        : '<span class="muted-sm">No face crop</span>';
    }
    if (normEl) {
      normEl.innerHTML = arts.normalized_input_data_uri
        ? `<img src="${arts.normalized_input_data_uri}" alt="Normalized 128x128 RGB model input" />`
        : '<span class="muted-sm">No model input</span>';
    }
    if (btnGc) btnGc.disabled = !arts.normalized_input_data_uri;

    const classes = bd.calibration?.classes || [];
    if (clsSelect && classes.length) {
      const prev = clsSelect.value;
      clsSelect.innerHTML =
        `<option value="">Predicted (${esc(bd.observation?.predicted_expression || "top")})</option>` +
        classes.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
      if (prev && classes.includes(prev)) clsSelect.value = prev;
    }

    if (eyeWrap && eyeThumb && eyeFormula) {
      const ed = bd.ear_details || {};
      if (arts.eye_crop_data_uri || ed.combined_ear != null) {
        eyeWrap.classList.remove("hidden");
        eyeThumb.innerHTML = arts.eye_crop_data_uri
          ? `<img src="${arts.eye_crop_data_uri}" alt="Magnified eye region crop" />`
          : '<span class="muted-sm">No eye crop</span>';
        eyeFormula.innerHTML = `
          <div><strong>Eye Aspect Ratio (EAR) Inspector</strong> (${esc(ed.landmarks_method || "unavailable")})</div>
          <div>Formula: <code>${esc(ed.formula || "EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)")}</code></div>
          <div>Left EAR: <strong>${ed.left_ear != null ? Number(ed.left_ear).toFixed(3) : "--"}</strong> | Right EAR: <strong>${ed.right_ear != null ? Number(ed.right_ear).toFixed(3) : "--"}</strong> | Combined: <strong>${ed.combined_ear != null ? Number(ed.combined_ear).toFixed(3) : "--"}</strong> (Threshold ${ed.threshold || 0.21})</div>
          <div>State: <strong>${esc(ed.drowsiness_state || "unavailable")}</strong> | Consecutive low frames: ${ed.consecutive_low_frames ?? 0} | Points: L=${ed.left_eye_point_count ?? 0}, R=${ed.right_eye_point_count ?? 0}</div>
        `;
      } else {
        eyeWrap.classList.add("hidden");
      }
    }

    if (bd.processing_stages) {
      renderProcessingStages(bd.processing_stages, bd.stage_timings_ms);
    }
    if (bd.latest_gradcam) {
      renderGradcamVisuals(bd.latest_gradcam);
    } else if (!VisionState.webcamStream) {
      renderGradcamVisuals(null);
    }
  }

  async function refreshRecentAnalyses(selectId) {
    const sel = el("v-analysis-select");
    if (!sel) return;
    try {
      const list = await visionApi("/analyses/recent?limit=10");
      if (!list.length) {
        sel.innerHTML = '<option value="">No active session analyses</option>';
        return;
      }
      sel.innerHTML = list
        .map(
          (item) =>
            `<option value="${esc(item.analysis_id)}">${esc(formatClockTime(item.observed_at))} · ${esc(item.predicted_expression || "no_face")} (${item.total_ms || 0}ms)</option>`
        )
        .join("");
      if (selectId && list.some((i) => i.analysis_id === selectId)) {
        sel.value = selectId;
      }
    } catch (_) { }
  }

  async function loadAnalysisBreakdown(analysisId) {
    if (!analysisId) return;
    try {
      const bd = await visionApi(`/analyses/${encodeURIComponent(analysisId)}?include_images=true`);
      renderAnalysisBreakdown(bd);
    } catch (_) { }
  }

  async function requestGradCAM(analysisId, targetClass) {
    if (!analysisId) return;
    const metaEl = el("v-gradcam-meta");
    if (metaEl) metaEl.textContent = "Computing genuine PyTorch Grad-CAM gradients...";
    try {
      const gc = await visionApi(`/analyses/${encodeURIComponent(analysisId)}/gradcam`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_class: targetClass || null,
          alpha: VisionState.gradcamAlpha,
        }),
      });
      renderGradcamVisuals(gc);
      if (VisionState.activeBreakdown) {
        VisionState.activeBreakdown.latest_gradcam = gc;
      }
    } catch (err) {
      if (metaEl) metaEl.textContent = `Grad-CAM error: ${err.message}`;
    }
  }

  function renderMultimodalHub(mm) {
    if (!mm) return;
    VisionState.multimodalSummary = mm;
    const briefEl = el("v-mm-briefing");
    const alertCountEl = el("v-mm-alert-count");
    const alertsList = el("v-mm-alerts-list");
    const suggList = el("v-mm-suggestions-list");
    const ragCountEl = el("v-mm-rag-count");
    const nlpTagsEl = el("v-mm-nlp-tags");
    const ragList = el("v-mm-rag-list");

    if (briefEl) {
      briefEl.textContent = mm.plain_briefing || "Multimodal monitoring ready.";
    }

    const cautions = (mm.vision_cautions || []).filter(
      (c) => !String(c.title || "").toLowerCase().includes("sensor sync")
    );
    if (alertCountEl) {
      const hasWarn = cautions.some((c) => c.severity === "WARNING" || c.severity === "CRITICAL");
      alertCountEl.className = hasWarn ? "pill pill-caution" : "pill pill-ok";
      alertCountEl.textContent = cautions.length
        ? `${cautions.length} wellness alert${cautions.length === 1 ? "" : "s"}`
        : "All clear";
    }

    if (alertsList) {
      if (!cautions.length) {
        alertsList.innerHTML = '<div class="vision-mm-item"><span class="muted-sm">No active wellness or eye-fatigue alerts. (Hardware sensor alerts are managed on the Dashboard.)</span></div>';
      } else {
        alertsList.innerHTML = cautions
          .map((c) => {
            const sevCls = c.severity === "CRITICAL" ? "pill-danger" : c.severity === "WARNING" ? "pill-caution" : "pill-neutral";
            return `<div class="vision-mm-item">
              <div class="vision-mm-item-head">
                <strong>${esc(c.title)}</strong>
                <span class="pill ${sevCls}">${esc(c.severity)}</span>
              </div>
              <div class="muted-sm">${esc(c.why)}</div>
            </div>`;
          })
          .join("");
      }
    }

    if (suggList) {
      const suggs = mm.suggestions || [];
      suggList.innerHTML = suggs
        .map(
          (s) => `<div class="vision-mm-item">
            <div class="vision-mm-item-head">
              <strong>${esc(s.title)}</strong>
              <span class="pill pill-neutral">${esc(s.category)}</span>
            </div>
            <div class="muted-sm">${esc(s.detail)}</div>
          </div>`
        )
        .join("");
    }

    const entities = mm.nlp?.entities || [];
    if (nlpTagsEl) {
      nlpTagsEl.innerHTML = entities.length
        ? entities
          .slice(0, 6)
          .map((e) => `<span class="vision-nlp-chip">${esc(e.label || e.type || "NLP")}: ${esc(e.text || e.entity || "")}</span>`)
          .join("")
        : '<span class="muted-sm">Clinical NLP pipeline connected (BM25 + FAISS active)</span>';
    }

    const passages = mm.rag_passages || [];
    if (ragCountEl) {
      ragCountEl.className = passages.length ? "pill pill-ok" : "pill pill-neutral";
      ragCountEl.textContent = `${passages.length} citation${passages.length === 1 ? "" : "s"}`;
    }
    if (ragList) {
      if (!passages.length) {
        ragList.innerHTML = '<div class="vision-mm-item"><span class="muted-sm">No matching passages indexed yet. Upload clinical docs in the RAG tab.</span></div>';
      } else {
        ragList.innerHTML = passages
          .map(
            (p) => `<div class="vision-mm-item">
              <div class="vision-mm-item-head">
                <strong>[${esc(p.marker)}] ${esc(p.title)}</strong>
                <span class="pill pill-neutral">${esc(p.evidence_category)}</span>
              </div>
              <div class="muted-sm">${esc(p.excerpt)}...</div>
              <div class="muted-sm" style="font-size:0.69rem;">Source: ${esc(p.publisher)} · Score ${Number(p.score || 0).toFixed(2)}</div>
            </div>`
          )
          .join("");
      }
    }
  }

  async function refreshMultimodalHub() {
    try {
      const mm = await visionApi("/multimodal-summary?top_k=3");
      renderMultimodalHub(mm);
    } catch (_) { }
  }

  function updateActionButtonsState() {
    const consent = VisionState.status?.consent || {};
    const camConsented = Boolean(consent.camera_enabled);
    const facialConsented = Boolean(consent.facial_analysis_consent);
    const paused = Boolean(consent.paused);
    const webcamActive = Boolean(VisionState.webcamStream);
    const espOnline = Boolean(VisionState.status?.esp32_cam?.online);

    const btnStart = el("btn-vision-start-webcam");
    const btnStop = el("btn-vision-stop-webcam");
    const btnPauseInf = el("btn-vision-pause-infer");
    const btnCap = el("btn-vision-capture-frame");
    const lblChoose = el("lbl-vision-choose-file");
    const btnAnalyzeUp = el("btn-vision-analyze-upload");
    const btnEspCap = el("btn-vision-esp32-capture");
    const camPill = el("vision-cam-live-pill");
    const btnWf = el("btn-vision-run-workflow");

    if (camPill) {
      if (webcamActive) {
        camPill.className = "pill pill-ok vision-fixed-pill";
        camPill.textContent = VisionState.inferencePaused ? "Paused" : "Live";
      } else {
        camPill.className = "pill pill-neutral vision-fixed-pill";
        camPill.textContent = "Idle";
      }
    }

    // Source-specific visibility
    const isWeb = VisionState.sourceMode === "webcam";
    const isUp = VisionState.sourceMode === "upload";
    const isEsp = VisionState.sourceMode === "esp32";

    if (btnStart) {
      btnStart.classList.toggle("hidden", !isWeb || webcamActive);
      btnStart.disabled = paused;
    }
    if (btnStop) btnStop.classList.toggle("hidden", !isWeb || !webcamActive);
    if (btnPauseInf) {
      btnPauseInf.classList.toggle("hidden", !(isWeb && webcamActive) && !(isEsp && espOnline));
      btnPauseInf.textContent = VisionState.inferencePaused ? "Resume Inference" : "Pause Inference";
      btnPauseInf.dataset.inferPaused = VisionState.inferencePaused ? "true" : "false";
    }
    if (btnCap) {
      btnCap.classList.toggle("hidden", !isWeb);
      btnCap.disabled = !webcamActive || VisionState.analyzing || paused || !facialConsented;
    }
    if (lblChoose) lblChoose.classList.toggle("hidden", !isUp);
    if (btnAnalyzeUp) {
      btnAnalyzeUp.classList.toggle("hidden", !isUp);
      btnAnalyzeUp.disabled = !VisionState.selectedFile || VisionState.analyzing || paused;
    }
    if (btnEspCap) {
      btnEspCap.classList.toggle("hidden", !isEsp);
      btnEspCap.disabled = !espOnline || VisionState.analyzing || paused || !camConsented || !facialConsented;
      btnEspCap.title = espOnline
        ? "Capture high-resolution frame from connected ESP32-CAM"
        : "Disabled: No physical ESP32-CAM device connected";
    }

    if (btnWf) {
      const hasValidObs = (VisionState.observations || []).some((o) => o.face_detected);
      const canRunWf = camConsented && facialConsented && !paused && hasValidObs;
      btnWf.disabled = !canRunWf;
      btnWf.title = canRunWf
        ? "Evaluate consented visual cues and synced vitals across all 6 wellness agents"
        : "Requires enabled consent and at least one analyzed face observation";
    }
  }

  function renderConsentControls(consent) {
    if (!consent) return;
    const bindings = {
      "v-consent-camera": consent.camera_enabled,
      "v-consent-facial": consent.facial_analysis_consent,
      "v-consent-temporal": consent.temporal_analysis_consent,
      "v-consent-posture": consent.posture_analysis_consent,
      "v-consent-drowsy": consent.drowsiness_alerts_consent,
      "v-consent-audio": consent.audio_alerts_consent,
    };
    Object.entries(bindings).forEach(([id, val]) => {
      const input = el(id);
      if (input) input.checked = Boolean(val);
    });

    const pill = el("vision-global-pill");
    const btnPause = el("btn-vision-pause");
    if (pill) {
      if (consent.paused) {
        pill.className = "pill pill-caution";
        pill.textContent = "Paused";
      } else if (consent.camera_enabled && consent.facial_analysis_consent) {
        pill.className = "pill pill-ok";
        pill.textContent = "Consented Active";
      } else {
        pill.className = "pill pill-neutral";
        pill.textContent = "Consent Required";
      }
    }
    if (btnPause) {
      btnPause.textContent = consent.paused ? "Resume Vision" : "Pause Vision";
      btnPause.dataset.paused = consent.paused ? "true" : "false";
    }
    updateActionButtonsState();
  }

  function humanDrowsinessLabel(state, earConsent) {
    if (!earConsent) return "Inactive (enable consent)";
    switch (state) {
      case "alert":
        return "Monitoring (Alert)";
      case "blink":
        return "Blink detected";
      case "early_drowsiness":
        return "Possible prolonged eye closure";
      case "sustained_drowsiness":
        return "Sustained eye closure alert";
      case "occluded_or_missing":
        return "Waiting for eye landmarks";
      default:
        return "Waiting for face";
    }
  }

  function renderObservationCards(obs) {
    const consent = VisionState.status?.consent || {};
    const kpiExpr = el("v-kpi-expression");
    const kpiExprSub = el("v-kpi-expression-sub");
    const kpiEar = el("v-kpi-ear");
    const kpiEarSub = el("v-kpi-ear-sub");
    const kpiTemp = el("v-kpi-temporal");
    const kpiTempSub = el("v-kpi-temporal-sub");
    const kpiCorr = el("v-kpi-correlated");
    const kpiCorrSub = el("v-kpi-correlated-sub");
    const probsWrap = el("v-probs-grid");
    const statusNote = el("v-status-explanation");

    if (!obs) {
      if (kpiExpr) kpiExpr.textContent = "--";
      if (kpiExprSub) kpiExprSub.textContent = "No consented frame analyzed yet";
      if (kpiEar) kpiEar.textContent = "--";
      if (kpiEarSub) kpiEarSub.textContent = humanDrowsinessLabel("unavailable", consent.drowsiness_alerts_consent);
      if (kpiTemp) kpiTemp.textContent = "--";
      if (kpiTempSub) {
        kpiTempSub.textContent = consent.temporal_analysis_consent
          ? "Waiting for sequential webcam frames (0/4)"
          : "Inactive (enable Temporal consent)";
      }
      if (kpiCorr) kpiCorr.textContent = "--";
      if (kpiCorrSub) kpiCorrSub.textContent = "No recent sensor reading";
      if (probsWrap) {
        probsWrap.innerHTML =
          '<p class="muted-note">Enable consent and capture from Browser Webcam or Upload Image to inspect real model outputs.</p>';
      }
      return;
    }

    // 1. Expression Cue Card
    if (kpiExpr) {
      if (!obs.face_detected) kpiExpr.textContent = "NO FACE";
      else if (obs.predicted_expression === "uncertain") kpiExpr.textContent = "UNCERTAIN";
      else if (obs.predicted_expression) kpiExpr.textContent = obs.predicted_expression.toUpperCase();
      else kpiExpr.textContent = "UNAVAILABLE";
    }
    if (kpiExprSub) {
      const ts = formatClockTime(obs.observed_at);
      if (obs.confidence != null) {
        const det = obs.overlay?.detector || obs.model_versions?.fer || "FER";
        kpiExprSub.textContent = `${(obs.confidence * 100).toFixed(1)}% · ${obs.model_versions?.fer || det} · ${ts}`;
      } else {
        kpiExprSub.textContent = `${obs.message || obs.inference_status} · ${ts}`;
      }
    }

    // 2. EAR Drowsiness Card
    if (kpiEar) {
      kpiEar.textContent = obs.ear_value != null ? obs.ear_value.toFixed(3) : "--";
    }
    if (kpiEarSub) {
      const lbl = humanDrowsinessLabel(obs.drowsiness_state, consent.drowsiness_alerts_consent);
      const dur = obs.drowsiness_duration_s > 0 ? ` (${obs.drowsiness_duration_s}s)` : "";
      kpiEarSub.textContent = `${lbl}${dur}`;
    }

    // 3. Temporal Sequence Card
    if (kpiTemp) {
      if (obs.temporal_expression) kpiTemp.textContent = obs.temporal_expression.toUpperCase();
      else if (obs.temporal_model_used === "single_image_not_sequential") kpiTemp.textContent = "SINGLE PHOTO";
      else kpiTemp.textContent = `${obs.temporal_window_size || 0}/4`;
    }
    if (kpiTempSub) {
      if (!consent.temporal_analysis_consent) {
        kpiTempSub.textContent = "Inactive (enable Temporal consent)";
      } else if (obs.temporal_model_used === "single_image_not_sequential") {
        kpiTempSub.textContent = "Requires live webcam frame sequence";
      } else if (obs.temporal_expression && obs.temporal_confidence != null) {
        kpiTempSub.textContent = `${(obs.temporal_confidence * 100).toFixed(1)}% · ${obs.temporal_window_size} frames (${obs.temporal_model_used})`;
      } else {
        kpiTempSub.textContent = `Buffering ${obs.temporal_window_size || 0}/4 valid frames`;
      }
    }

    // 4. Synced IoT Vitals Card (Read-Only + Freshness Honesty)
    const hasSynced = obs.correlated_hr_bpm != null || obs.correlated_skin_temp_c != null;
    if (kpiCorr) {
      if (hasSynced) {
        const hrText = obs.correlated_hr_bpm != null ? `${Math.round(obs.correlated_hr_bpm)} BPM` : "-- BPM";
        const tempText = obs.correlated_skin_temp_c != null ? `${obs.correlated_skin_temp_c.toFixed(1)} C` : "-- C";
        kpiCorr.textContent = `${hrText} / ${tempText}`;
      } else {
        kpiCorr.textContent = "No sync";
      }
    }
    if (kpiCorrSub) {
      if (hasSynced && obs.sensor_sync_delta_s != null) {
        kpiCorrSub.textContent = `Synced (${formatDurationHuman(obs.sensor_sync_delta_s)} delta · separate provenance)`;
      } else if (obs.sensor_sync_delta_s != null) {
        kpiCorrSub.textContent = `Stale (${formatDurationHuman(obs.sensor_sync_delta_s)} old; >120s window)`;
      } else {
        kpiCorrSub.textContent = "No recent sensor reading";
      }
    }

    if (statusNote) {
      statusNote.textContent = `${obs.disclaimer} Source: ${obs.source_type} (${obs.processing_provenance}).`;
    }

    if (probsWrap) {
      const entries = Object.entries(obs.expression_probs || {});
      if (!entries.length) {
        probsWrap.innerHTML = `<p class="muted-note">${esc(obs.message || "No face expression probabilities returned.")}</p>`;
      } else {
        entries.sort((a, b) => b[1] - a[1]);
        probsWrap.innerHTML = entries
          .map(([label, val]) => {
            const pct = Math.max(0, Math.min(100, val * 100));
            return `
              <div class="vision-prob-item">
                <div class="vision-prob-head">
                  <span>${esc(label)}</span>
                  <span>${pct.toFixed(1)}%</span>
                </div>
                <div class="vision-prob-track">
                  <div class="vision-prob-fill" style="width:${pct.toFixed(1)}%"></div>
                </div>
              </div>`;
          })
          .join("");
      }
    }
  }

  function renderTrendChart(observations) {
    const canvas = el("vision-trend-chart");
    const emptyEl = el("vision-chart-empty");
    if (!canvas || typeof Chart === "undefined") return;

    const MAX_POINTS = 40;
    const valid = (observations || [])
      .filter((o) => o.confidence != null || o.ear_value != null)
      .slice(0, MAX_POINTS)
      .reverse();

    if (!valid.length) {
      if (emptyEl) emptyEl.classList.remove("hidden");
      if (VisionState.trendChart) {
        VisionState.trendChart.destroy();
        VisionState.trendChart = null;
      }
      VisionState.trendPointIds.clear();
      return;
    }
    if (emptyEl) emptyEl.classList.add("hidden");

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const confColor = isDark ? "#f4f4f5" : "#111111";
    const earColor = isDark ? "#a1a1aa" : "#71717a";

    // Incremental smooth streaming: reuse existing Chart instance without destroying/flashing
    if (VisionState.trendChart) {
      const ch = VisionState.trendChart;
      let added = false;
      valid.forEach((o) => {
        const key = o.id != null ? `id:${o.id}` : `ts:${o.observed_at}`;
        if (VisionState.trendPointIds.has(key)) return;
        VisionState.trendPointIds.add(key);
        ch.data.labels.push(formatClockTime(o.observed_at));
        ch.data.datasets[0].data.push(o.confidence != null ? Number((o.confidence * 100).toFixed(1)) : null);
        ch.data.datasets[1].data.push(o.ear_value != null ? Number((o.ear_value * 100).toFixed(1)) : null);
        added = true;
      });
      while (ch.data.labels.length > MAX_POINTS) {
        ch.data.labels.shift();
        ch.data.datasets[0].data.shift();
        ch.data.datasets[1].data.shift();
      }
      ch.data.datasets[0].borderColor = confColor;
      ch.data.datasets[1].borderColor = earColor;
      if (added) {
        ch.update("none");
      }
      return;
    }

    VisionState.trendPointIds.clear();
    const labels = [];
    const confData = [];
    const earData = [];
    valid.forEach((o) => {
      const key = o.id != null ? `id:${o.id}` : `ts:${o.observed_at}`;
      VisionState.trendPointIds.add(key);
      labels.push(formatClockTime(o.observed_at));
      confData.push(o.confidence != null ? Number((o.confidence * 100).toFixed(1)) : null);
      earData.push(o.ear_value != null ? Number((o.ear_value * 100).toFixed(1)) : null);
    });

    VisionState.trendChart = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Expression Confidence (%)",
            data: confData,
            borderColor: confColor,
            backgroundColor: "transparent",
            borderWidth: 2,
            pointRadius: 2.5,
            tension: 0.25,
            spanGaps: true,
          },
          {
            label: "EAR x 100",
            data: earData,
            borderColor: earColor,
            backgroundColor: "transparent",
            borderWidth: 2,
            borderDash: [4, 3],
            pointRadius: 2.5,
            tension: 0.25,
            spanGaps: true,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: { y: { min: 0, max: 100 } },
      },
    });
  }

  async function refreshWorkflowStatus() {
    const pill = el("v-wf-auto-pill");
    try {
      const st = await visionApi("/workflow/status");
      if (pill) {
        const labelMap = {
          waiting_for_observations: "Auto: Waiting",
          collecting_evidence: `Auto: Collecting (${st.valid_observations_in_window}/${st.required_observations})`,
          evaluating: "Auto: Evaluating...",
          awaiting_user_approval: "Auto: Suggestion Ready",
          deferred_focus_mode: "Auto: Focus Deferred",
          cooldown_active: `Auto: Active (${Math.ceil(st.cooldown_remaining_s || 0)}s)`,
          completed: "Auto: Complete",
          skipped_consent_or_paused: "Auto: Paused",
        };
        pill.textContent = labelMap[st.state] || `Auto: ${st.state}`;
        pill.title = st.detail || "";
        pill.className =
          st.state === "awaiting_user_approval" || st.state === "completed" || st.state === "cooldown_active"
            ? "pill pill-ok"
            : st.state === "deferred_focus_mode"
              ? "pill pill-caution"
              : "pill pill-neutral";
      }
      if (st.last_workflow_run_id && st.last_workflow_run_id !== VisionState.lastWorkflowRunId) {
        VisionState.lastWorkflowRunId = st.last_workflow_run_id;
        const recs = await visionApi("/workflow/recommendations?limit=10");
        VisionState.recommendations = recs;
        renderRecommendations(recs);
        if (recs && recs[0] && window.OneeCompanion && typeof window.OneeCompanion.onProactiveRecommendation === "function") {
          window.OneeCompanion.onProactiveRecommendation(recs[0]);
        }
      }
    } catch (_) { }
  }

  function renderModelsGrid(models) {
    const wrap = el("vision-models-grid");
    if (!wrap) return;
    if (!models || !models.length) {
      wrap.innerHTML = '<p class="muted-note">No vision model metadata available.</p>';
      return;
    }
    wrap.innerHTML = models
      .map((m) => {
        const pillCls =
          m.status === "ready" ? "pill-ok" : m.status === "weights_missing" ? "pill-caution" : "pill-crit";
        return `
          <div class="vision-model-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <strong>${esc(m.architecture)}</strong>
              <span class="pill ${pillCls}">${esc(m.status)}</span>
            </div>
            <div>${esc(m.role)}</div>
            <div class="muted-note">File: <code>${esc(m.weight_file)}</code> (${esc(m.input_size)}) · T=${Number(m.temperature || 1).toFixed(2)}</div>
          </div>`;
      })
      .join("");
  }

  function renderRecommendations(recs) {
    const wrap = el("vision-recs-list");
    if (!wrap) return;
    if (!recs || !recs.length) {
      wrap.innerHTML =
        '<p class="muted-note">Automatic 6-agent orchestration will trigger once 3 valid face observations are collected.</p>';
      return;
    }

    const latest = recs[0];
    const older = recs.slice(1, 6);
    const allowPill = latest.interruption_allowed ? "pill-ok" : "pill-caution";

    const agentPillsHtml = (latest.events || []).length
      ? `<div class="vision-agent-pills">${latest.events
          .map((ev) => {
            const name = ev.node_name.replace("Agent", "");
            const ok = ev.status === "completed" || ev.status === "allowed";
            return `<span class="vision-agent-pill-item"><strong>${esc(name)}</strong><span class="muted-sm">${esc(ev.status.replace(/_/g, " "))}</span></span>`;
          })
          .join("")}</div>`
      : "";

    const cards = (latest.recommendations || [])
      .map(
        (item) => `
        <div style="padding:9px 11px;border-radius:9px;background:var(--surface,#fff);border:1px solid var(--border,rgba(0,0,0,0.11));">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong>${esc(item.title)}</strong>
            <span class="pill pill-neutral">${esc(item.duration_minutes)} min</span>
          </div>
          <div style="font-size:0.78rem;margin-top:3px;color:var(--text-secondary);">${esc(item.description)}</div>
          <div class="vision-rec-actions" style="margin-top:7px;">
            <button type="button" class="btn btn-xs btn-primary v-btn-approve"
              data-run-id="${esc(latest.workflow_run_id)}"
              data-action-type="${esc(item.action_type)}"
              data-minutes="${esc(item.duration_minutes)}">
              Approve &amp; Start
            </button>
            <button type="button" class="btn btn-xs btn-surface v-btn-reject"
              data-run-id="${esc(latest.workflow_run_id)}"
              data-action-type="${esc(item.action_type)}">
              Skip
            </button>
          </div>
        </div>`
      )
      .join("");

    const prevHtml = older.length
      ? `<details class="vision-prev-runs">
          <summary>Previous Auto-Orchestration Runs (${older.length})</summary>
          <div class="vision-prev-runs-list">
            ${older
              .map(
                (r) => `<div class="vision-prev-run-row">
                  <span><strong>${formatClockTime(r.created_at)}</strong> · ${esc(r.aggregated_expression || "cue")} (${esc(r.approved_action_status.replace(/_/g, " "))})</span>
                  <span class="pill ${r.interruption_allowed ? "pill-ok" : "pill-neutral"}">${r.interruption_allowed ? "Suggested" : "Deferred"}</span>
                </div>`
              )
              .join("")}
          </div>
        </details>`
      : "";

    wrap.innerHTML = `
      <div class="vision-rec-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong>Latest Cycle · ${formatClockTime(latest.created_at)}</strong>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="pill ${allowPill}">${latest.interruption_allowed ? "Suggestion Ready" : "Quiet / Deferred"}</span>
            <span class="pill pill-neutral">${esc(latest.approved_action_status.replace(/_/g, " "))}</span>
          </div>
        </div>
        <div style="font-size:0.8rem;">${esc(latest.reasoning_summary)}</div>
        ${cards}
        <details style="margin-top:2px;">
          <summary class="muted-sm" style="cursor:pointer;font-weight:600;">Inspect 6-Agent Status (${(latest.events || []).length} agents)</summary>
          ${agentPillsHtml}
        </details>
        <div class="vision-rec-actions" style="margin-top:2px;">
          <button type="button" class="btn btn-xs btn-surface v-btn-feedback" data-run-id="${esc(latest.workflow_run_id)}" data-fb="helpful">Helpful</button>
          <button type="button" class="btn btn-xs btn-surface v-btn-feedback" data-run-id="${esc(latest.workflow_run_id)}" data-fb="inaccurate_expression">Expression Wrong</button>
          <button type="button" class="btn btn-xs btn-surface v-btn-ask-chat" data-summary="${esc(latest.reasoning_summary)}">Ask Chatbot</button>
        </div>
      </div>
      ${prevHtml}`;
  }

  function startWellnessTimer(workflowRunId, actionType, minutes) {
    if (VisionState.activeTimerId) clearInterval(VisionState.activeTimerId);
    VisionState.activeWorkflowRunId = workflowRunId;
    VisionState.activeActionType = actionType;
    VisionState.activeTimerSeconds = Math.max(10, Number(minutes || 2) * 60);

    const banner = el("vision-active-timer");
    const label = el("vision-timer-label");
    if (banner) banner.classList.remove("hidden");

    const tick = () => {
      if (VisionState.activeTimerSeconds <= 0) {
        clearInterval(VisionState.activeTimerId);
        VisionState.activeTimerId = null;
        if (label) label.textContent = `Completed ${actionType}`;
        visionApi(
          `/workflow/recommendations/${encodeURIComponent(workflowRunId)}/complete?action_type=${encodeURIComponent(actionType)}`,
          { method: "POST" }
        )
          .then(refreshVisionWorkspace)
          .catch(() => { });
        return;
      }
      const m = Math.floor(VisionState.activeTimerSeconds / 60);
      const s = VisionState.activeTimerSeconds % 60;
      if (label) label.textContent = `Active (${actionType}): ${m}:${String(s).padStart(2, "0")} remaining`;
      VisionState.activeTimerSeconds -= 1;
    };
    tick();
    VisionState.activeTimerId = setInterval(tick, 1000);
  }

  async function stopWebcamStream(resetSession = true) {
    if (VisionState.webcamTimer) {
      clearInterval(VisionState.webcamTimer);
      VisionState.webcamTimer = null;
    }
    if (VisionState.webcamStream) {
      VisionState.webcamStream.getTracks().forEach((t) => t.stop());
      VisionState.webcamStream = null;
    }
    const vid = el("vision-webcam-video");
    if (vid) {
      vid.srcObject = null;
      vid.classList.add("hidden");
    }
    clearOverlayCanvas();
    const ph = el("vision-viewport-ph");
    if (ph && VisionState.sourceMode === "webcam") {
      ph.textContent = "Webcam stopped. Click Start Webcam when ready to resume live monitoring.";
      ph.classList.remove("hidden");
    }
    updateActionButtonsState();
    if (resetSession) {
      try {
        await visionApi("/session/reset", { method: "POST" });
      } catch (_) { }
    }
  }

  function setSourceMode(mode) {
    VisionState.sourceMode = mode;
    document.querySelectorAll(".vision-source-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.source === mode);
    });
    const espImg = el("vision-esp32-img");
    const upImg = el("vision-upload-preview");
    const vid = el("vision-webcam-video");
    const ph = el("vision-viewport-ph");
    const espOnline = Boolean(VisionState.status?.esp32_cam?.online);

    if (mode !== "webcam" && VisionState.webcamStream) {
      stopWebcamStream(true);
    }
    if (mode !== "esp32") {
      stopEsp32LiveLoop();
    }
    clearOverlayCanvas();

    if (mode === "webcam") {
      if (espImg) espImg.classList.add("hidden");
      if (upImg) upImg.classList.add("hidden");
      if (VisionState.webcamStream && vid) {
        vid.classList.remove("hidden");
        if (ph) ph.classList.add("hidden");
      } else {
        if (vid) vid.classList.add("hidden");
        if (ph) {
          ph.textContent =
            "Enable Camera Access and Facial Expression Cues below, then click Start Webcam for live analysis.";
          ph.classList.remove("hidden");
        }
      }
    } else if (mode === "upload") {
      if (espImg) espImg.classList.add("hidden");
      if (vid) vid.classList.add("hidden");
      if (VisionState.selectedPreviewUrl && upImg) {
        upImg.classList.remove("hidden");
        if (ph) ph.classList.add("hidden");
      } else {
        if (upImg) upImg.classList.add("hidden");
        if (ph) {
          ph.textContent = "Click Select Photo to preview a JPEG, PNG, or WebP image, then click Analyze Photo.";
          ph.classList.remove("hidden");
        }
      }
    } else {
      if (vid) vid.classList.add("hidden");
      if (upImg) upImg.classList.add("hidden");
      if (espOnline && espImg) {
        espImg.src = `/api/v1/vision/esp32-cam/preview.mjpg?ts=${Date.now()}`;
        espImg.classList.remove("hidden");
        if (ph) ph.classList.add("hidden");
        startEsp32LiveLoop();
      } else {
        stopEsp32LiveLoop();
        if (espImg) espImg.classList.add("hidden");
        if (ph) {
          ph.textContent =
            "ESP32-CAM offline. Power on your flashed ESP32-CAM module or switch to Browser Webcam / Upload Image.";
          ph.classList.remove("hidden");
        }
      }
    }
    updateActionButtonsState();
  }

  async function captureAndAnalyzeWebcamFrame() {
    const consent = VisionState.status?.consent || {};
    if (!VisionState.webcamStream || VisionState.analyzing) return;
    if (consent.paused) {
      setFeedback("Vision monitoring is paused.", false);
      return;
    }
    if (!consent.camera_enabled || !consent.facial_analysis_consent) {
      setFeedback("Enable Camera Access and Facial Expression Cues consent to run live analysis.", true);
      return;
    }
    if (VisionState.analyzing || VisionState.inferencePaused) {
      if (VisionState.analyzing) {
        VisionState.telemetry.dropped += 1;
        renderTelemetryBar();
      }
      return;
    }
    const vid = el("vision-webcam-video");
    if (!vid || vid.readyState < 2 || !vid.videoWidth) return;

    const seqId = ++VisionState.frameSeqCounter;
    const t0 = performance.now();
    VisionState.telemetry.capTimes.push(t0);
    renderTelemetryBar();

    VisionState.analyzing = true;
    updateActionButtonsState();
    try {
      const capCanvas = document.createElement("canvas");
      capCanvas.width = Math.min(640, vid.videoWidth);
      capCanvas.height = Math.round((capCanvas.width / vid.videoWidth) * vid.videoHeight);
      capCanvas.getContext("2d").drawImage(vid, 0, 0, capCanvas.width, capCanvas.height);

      const blob = await new Promise((resolve) => capCanvas.toBlob(resolve, "image/jpeg", 0.88));
      if (!blob) return;

      const wantGradcam = Boolean(
        VisionState.overlayPrefs.gradcam || !VisionState.activeGradcam || seqId % 3 === 1
      );
      const fd = new FormData();
      fd.append("file", blob, "webcam.jpg");
      fd.append("source_type", "browser_webcam");
      fd.append("frame_seq_id", String(seqId));
      fd.append("include_gradcam", wantGradcam ? "true" : "false");
      const obs = await visionApi("/analyze-frame", { method: "POST", body: fd });

      // Stale-frame & source-switch guard: never draw over another input tab
      if (seqId < VisionState.lastRenderedSeqId || VisionState.sourceMode !== "webcam") return;
      handleLiveObservation(obs, seqId, t0);
    } catch (err) {
      setFeedback(`Analysis error: ${err.message}`, true);
    } finally {
      VisionState.analyzing = false;
      updateActionButtonsState();
    }
  }

  function handleLiveObservation(obs, seqId, t0) {
    VisionState.lastRenderedSeqId = seqId;
    VisionState.latestObservation = obs;

    const t1 = performance.now();
    VisionState.telemetry.infTimes.push(t1);
    VisionState.telemetry.lastLatencyMs = obs.stage_timings_ms?.total_ms ?? (t1 - t0);
    VisionState.telemetry.trackId = obs.track_id || null;
    renderTelemetryBar();

    renderObservationCards(obs);
    if (obs.face_detected) {
      drawOverlay(obs);
    } else {
      clearOverlayCanvas();
    }
    if (obs.processing_stages) {
      renderProcessingStages(obs.processing_stages, obs.stage_timings_ms);
    }
    if (obs.gradcam) {
      renderGradcamVisuals(obs.gradcam);
    }
    if (obs.analysis_id) {
      VisionState.activeAnalysisId = obs.analysis_id;
      loadAnalysisBreakdown(obs.analysis_id);
      refreshRecentAnalyses(obs.analysis_id);
    }
    if (seqId === 1 || seqId % 4 === 0) {
      refreshMultimodalHub();
    }
    setFeedback(
      obs.face_detected
        ? `Frame #${seqId} analyzed at ${formatClockTime(obs.observed_at)} (${obs.overlay?.detector || "face"} · ${obs.model_versions?.fer || "FER"} · ${obs.stage_timings_ms?.total_ms || 0} ms)`
        : `No face detected in frame #${seqId} at ${formatClockTime(obs.observed_at)}.`,
      false
    );
    // Incrementally stream the new observation directly into the chart (zero flash/reload)
    renderTrendChart([obs]);
    VisionState.observations = [obs].concat(VisionState.observations || []).slice(0, 40);
    refreshWorkflowStatus();
  }

  function stopEsp32LiveLoop() {
    if (VisionState.esp32Timer) {
      clearInterval(VisionState.esp32Timer);
      VisionState.esp32Timer = null;
    }
  }

  function startEsp32LiveLoop() {
    if (VisionState.esp32Timer) return;
    setTimeout(() => {
      if (VisionState.sourceMode === "esp32") captureAndAnalyzeEsp32PreviewFrame();
    }, 400);
    VisionState.esp32Timer = setInterval(() => {
      if (VisionState.sourceMode === "esp32") captureAndAnalyzeEsp32PreviewFrame();
    }, 1250);
  }

  async function captureAndAnalyzeEsp32PreviewFrame() {
    const consent = VisionState.status?.consent || {};
    const espOnline = Boolean(VisionState.status?.esp32_cam?.online);
    if (!espOnline || VisionState.sourceMode !== "esp32" || consent.paused) return;
    if (!consent.camera_enabled || !consent.facial_analysis_consent) return;
    if (VisionState.analyzing || VisionState.inferencePaused) return;

    const seqId = ++VisionState.frameSeqCounter;
    const t0 = performance.now();
    VisionState.telemetry.capTimes.push(t0);
    renderTelemetryBar();

    VisionState.analyzing = true;
    updateActionButtonsState();
    try {
      const wantGradcam = Boolean(
        VisionState.overlayPrefs.gradcam || !VisionState.activeGradcam || seqId % 3 === 1
      );
      const obs = await visionApi(
        `/esp32-cam/analyze-preview?frame_seq_id=${seqId}&include_gradcam=${wantGradcam ? "true" : "false"}`,
        { method: "POST" }
      );
      if (seqId >= VisionState.lastRenderedSeqId && VisionState.sourceMode === "esp32") {
        handleLiveObservation(obs, seqId, t0);
      }
    } catch (_) {
      // Wait quietly for next fresh preview frame
    } finally {
      VisionState.analyzing = false;
      updateActionButtonsState();
    }
  }

  function startEsp32StatusPoller() {
    if (VisionState.esp32PollTimer) return;
    VisionState.esp32PollTimer = setInterval(async () => {
      const panel = el("view-vision");
      if (panel && panel.hidden) return;
      try {
        const esp = await visionApi("/esp32-cam/status");
        const prevOnline = Boolean(VisionState.status?.esp32_cam?.online);
        const nowOnline = Boolean(esp?.online);
        if (!VisionState.status) VisionState.status = {};
        VisionState.status.esp32_cam = esp;
        const espPill = el("vision-esp32-pill");
        if (espPill) {
          espPill.className = nowOnline ? "pill pill-ok" : "pill pill-neutral";
          espPill.textContent = nowOnline ? "ESP32 Live" : "ESP32 Off";
          const first = esp?.devices?.[0];
          espPill.title = first
            ? `${first.board_model} (${first.device_id}) · RSSI ${first.rssi ?? "--"} dBm · ${first.preview_fps ?? "--"} FPS`
            : "No physical ESP32-CAM connected";
        }
        if (prevOnline !== nowOnline) {
          updateActionButtonsState();
          if (VisionState.sourceMode === "esp32") {
            setSourceMode("esp32");
          }
        }
      } catch (_) { }
    }, 4000);
  }

  function saveWebcamWanted(wanted) {
    try {
      localStorage.setItem("health_vision_webcam_wanted", wanted ? "1" : "0");
    } catch (_) { }
  }

  function isWebcamWanted() {
    try {
      return localStorage.getItem("health_vision_webcam_wanted") === "1";
    } catch (_) {
      return false;
    }
  }

  function saveCameraPermGranted(granted) {
    try {
      localStorage.setItem("health_vision_camera_perm", granted ? "1" : "0");
    } catch (_) { }
  }

  async function startWebcamStream({ autoResume = false } = {}) {
    if (VisionState.webcamStream || VisionState.webcamStarting) return true;
    VisionState.webcamStarting = true;
    try {
      setSourceMode("webcam");
      let consent = VisionState.status?.consent || {};
      if (consent.paused) {
        if (!autoResume) setFeedback("Resume Vision before starting the webcam.", true);
        return false;
      }
      if (!consent.camera_enabled || !consent.facial_analysis_consent) {
        if (autoResume) return false;
        setFeedback("Enabling camera and facial analysis consent...");
        const synced = await pushConsentPatch({
          camera_enabled: true,
          facial_analysis_consent: true,
          temporal_analysis_consent: true,
          drowsiness_alerts_consent: true,
          paused: false,
        });
        if (!synced) return false;
        consent = synced;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (!autoResume) {
          setFeedback("Browser camera API (getUserMedia) is unavailable in this browser or context.", true);
        }
        return false;
      }

      if (!autoResume) {
        saveWebcamWanted(true);
        setFeedback("Requesting browser camera permission...");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });

      saveCameraPermGranted(true);
      saveWebcamWanted(true);
      VisionState.webcamStream = stream;
      const vid = el("vision-webcam-video");
      const ph = el("vision-viewport-ph");
      if (vid) {
        vid.srcObject = stream;
        vid.classList.remove("hidden");
      }
      if (ph) ph.classList.add("hidden");

      const track = stream.getVideoTracks()[0];
      if (track) {
        track.addEventListener("ended", () => {
          stopWebcamStream(true);
          setFeedback("Webcam disconnected.", true);
        });
      }

      updateActionButtonsState();
      setFeedback(
        autoResume
          ? "Webcam resumed automatically with saved camera permission."
          : consent.facial_analysis_consent
            ? "Webcam active. Running live facial expression and EAR analysis..."
            : "Webcam active. Enable 'Facial Expression Cues' consent to begin inference."
      );

      setTimeout(() => {
        const c = VisionState.status?.consent || {};
        if (VisionState.webcamStream && c.camera_enabled && c.facial_analysis_consent && !c.paused) {
          captureAndAnalyzeWebcamFrame();
        }
      }, 350);

      if (VisionState.webcamTimer) clearInterval(VisionState.webcamTimer);
      VisionState.webcamTimer = setInterval(() => {
        const c = VisionState.status?.consent || {};
        if (VisionState.webcamStream && c.camera_enabled && c.facial_analysis_consent && !c.paused) {
          captureAndAnalyzeWebcamFrame();
        }
      }, 1200);
      return true;
    } catch (err) {
      if (err?.name === "NotAllowedError") {
        saveCameraPermGranted(false);
        if (!autoResume) saveWebcamWanted(false);
        setFeedback(
          autoResume
            ? "Saved webcam did not auto-start (click Start Webcam to grant browser access)."
            : "Camera permission denied by browser. Allow camera access in browser settings and retry.",
          !autoResume
        );
      } else if (err?.name === "NotFoundError") {
        if (!autoResume) setFeedback("No webcam device found on this computer.", true);
      } else if (!autoResume) {
        setFeedback(`Webcam error: ${err.message}`, true);
      }
      return false;
    } finally {
      VisionState.webcamStarting = false;
    }
  }

  async function maybeAutoResumeWebcam(consent) {
    if (VisionState.sourceMode !== "webcam" || VisionState.webcamStream || VisionState.webcamStarting) return;
    if (!consent?.camera_enabled || !consent?.facial_analysis_consent || consent?.paused) return;
    if (!isWebcamWanted()) return;

    const visionPanel = el("view-vision");
    if (visionPanel && visionPanel.hidden) return;

    let permGranted = false;
    try {
      if (navigator.permissions && typeof navigator.permissions.query === "function") {
        const st = await navigator.permissions.query({ name: "camera" });
        if (st.state === "denied") {
          saveCameraPermGranted(false);
          return;
        }
        if (st.state === "granted") {
          permGranted = true;
          saveCameraPermGranted(true);
        }
      }
    } catch (_) { }

    let cachedPerm = false;
    try {
      cachedPerm = localStorage.getItem("health_vision_camera_perm") === "1";
    } catch (_) { }

    if (permGranted || cachedPerm) {
      await startWebcamStream({ autoResume: true });
    }
  }

  async function refreshVisionWorkspace() {
    try {
      const [status, obs, recs] = await Promise.all([
        visionApi("/status"),
        visionApi("/observations?limit=30"),
        visionApi("/workflow/recommendations?limit=10"),
      ]);
      VisionState.status = status;
      VisionState.observations = obs;
      VisionState.recommendations = recs;
      renderConsentControls(status.consent);
      renderModelsGrid(status.models);
      renderObservationCards(obs[0] || status.latest_observation || null);
      renderTrendChart(obs);
      renderRecommendations(recs);
      refreshMultimodalHub();
      refreshWorkflowStatus();
      const espPill = el("vision-esp32-pill");
      if (espPill) {
        espPill.className = status.esp32_cam?.online ? "pill pill-ok" : "pill pill-neutral";
        espPill.textContent = status.esp32_cam?.online ? "ESP32 Live" : "ESP32 Off";
      }
      updateActionButtonsState();
      await maybeAutoResumeWebcam(status.consent);
    } catch (err) {
      if (err.status === 503) {
        const note = el("v-status-explanation");
        if (note) note.textContent = "Health Vision subsystem is disabled on the backend (VISION_ENABLED=false).";
      } else {
        setFeedback(`Failed to load Health Vision status: ${err.message}`, true);
      }
    }
  }

  async function pushConsentPatch(patch) {
    try {
      const updated = await visionApi("/consent", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!VisionState.status) VisionState.status = {};
      VisionState.status.consent = updated;
      renderConsentControls(updated);
      if (!updated.camera_enabled) {
        saveWebcamWanted(false);
      }
      // Immediately stop webcam if user revoked camera access
      if (!updated.camera_enabled && VisionState.webcamStream) {
        await stopWebcamStream(true);
        setFeedback("Camera access revoked. Webcam stream stopped immediately.", false);
      } else {
        setFeedback("Privacy consent preferences updated.", false);
      }
      return updated;
    } catch (err) {
      setFeedback(err.message, true);
      return null;
    }
  }

  function wireEvents() {
    document.querySelectorAll(".vision-source-tab").forEach((btn) => {
      btn.addEventListener("click", () => setSourceMode(btn.dataset.source));
    });

    const consentMap = [
      ["v-consent-camera", "camera_enabled"],
      ["v-consent-facial", "facial_analysis_consent"],
      ["v-consent-temporal", "temporal_analysis_consent"],
      ["v-consent-posture", "posture_analysis_consent"],
      ["v-consent-drowsy", "drowsiness_alerts_consent"],
      ["v-consent-audio", "audio_alerts_consent"],
    ];
    consentMap.forEach(([id, field]) => {
      const cb = el(id);
      if (cb) {
        cb.addEventListener("change", () => pushConsentPatch({ [field]: cb.checked }));
      }
    });

    const btnPause = el("btn-vision-pause");
    if (btnPause) {
      btnPause.addEventListener("click", async () => {
        const isPaused = btnPause.dataset.paused === "true";
        try {
          const state = await visionApi(isPaused ? "/resume" : "/pause", { method: "POST" });
          if (VisionState.status) VisionState.status.consent = state;
          renderConsentControls(state);
          if (state.paused && VisionState.webcamStream) {
            await stopWebcamStream(false);
          } else if (!state.paused && isWebcamWanted() && VisionState.sourceMode === "webcam") {
            await maybeAutoResumeWebcam(state);
          }
          setFeedback(state.paused ? "Vision monitoring paused and webcam stopped." : "Vision monitoring resumed.");
        } catch (err) {
          setFeedback(err.message, true);
        }
      });
    }

    const btnWipe = el("btn-vision-wipe");
    if (btnWipe) {
      btnWipe.addEventListener("click", async () => {
        try {
          await visionApi("/privacy/wipe", { method: "DELETE" });
          clearOverlayCanvas();
          setFeedback("All stored 24h vision observations and recommendations deleted.");
          await refreshVisionWorkspace();
        } catch (err) {
          setFeedback(`Wipe failed: ${err.message}`, true);
        }
      });
    }

    const btnStartWebcam = el("btn-vision-start-webcam");
    if (btnStartWebcam) {
      btnStartWebcam.addEventListener("click", () => {
        startWebcamStream({ autoResume: false });
      });
    }

    const btnStopWebcam = el("btn-vision-stop-webcam");
    if (btnStopWebcam) {
      btnStopWebcam.addEventListener("click", () => {
        saveWebcamWanted(false);
        stopWebcamStream(true);
        setFeedback("Webcam stopped and temporal sequence buffer reset.");
      });
    }

    const btnCapFrame = el("btn-vision-capture-frame");
    if (btnCapFrame) {
      btnCapFrame.addEventListener("click", () => captureAndAnalyzeWebcamFrame());
    }

    const uploadInput = el("v-frame-upload");
    if (uploadInput) {
      uploadInput.addEventListener("change", () => {
        const f = uploadInput.files?.[0];
        if (!f) return;
        if (!ALLOWED_IMAGE_TYPES.has(f.type)) {
          setFeedback("Unsupported file type. Select a JPEG, PNG, or WebP image.", true);
          uploadInput.value = "";
          return;
        }
        if (f.size > MAX_UPLOAD_BYTES) {
          setFeedback("Image exceeds 10 MB size limit.", true);
          uploadInput.value = "";
          return;
        }
        VisionState.selectedFile = f;
        if (VisionState.selectedPreviewUrl) URL.revokeObjectURL(VisionState.selectedPreviewUrl);
        VisionState.selectedPreviewUrl = URL.createObjectURL(f);
        const upImg = el("vision-upload-preview");
        const ph = el("vision-viewport-ph");
        if (upImg) {
          upImg.src = VisionState.selectedPreviewUrl;
          upImg.classList.remove("hidden");
        }
        if (ph) ph.classList.add("hidden");
        clearOverlayCanvas();
        setFeedback(`Selected ${f.name} (${Math.round(f.size / 1024)} KB). Click Analyze Photo to run inference.`);
        updateActionButtonsState();
      });
    }

    const btnAnalyzeUpload = el("btn-vision-analyze-upload");
    if (btnAnalyzeUpload) {
      btnAnalyzeUpload.addEventListener("click", async () => {
        if (!VisionState.selectedFile || VisionState.analyzing) return;
        const consent = VisionState.status?.consent || {};
        if (!consent.camera_enabled || !consent.facial_analysis_consent) {
          setFeedback("Enable Camera Access and Facial Expression Cues consent before analyzing a photo.", true);
          return;
        }
        VisionState.analyzing = true;
        updateActionButtonsState();
        setFeedback("Analyzing uploaded photo with trained FER model...");
        try {
          const fd = new FormData();
          fd.append("file", VisionState.selectedFile);
          fd.append("source_type", "image_upload");
          fd.append("frame_seq_id", String(++VisionState.frameSeqCounter));
          fd.append("include_gradcam", "true");
          const obs = await visionApi("/analyze-frame", { method: "POST", body: fd });
          VisionState.latestObservation = obs;
          VisionState.telemetry.lastLatencyMs = obs.stage_timings_ms?.total_ms ?? null;
          VisionState.telemetry.trackId = obs.track_id || null;
          renderTelemetryBar();
          renderObservationCards(obs);
          if (obs.face_detected) {
            drawOverlay(obs);
          } else {
            clearOverlayCanvas();
          }
          if (obs.processing_stages) {
            renderProcessingStages(obs.processing_stages, obs.stage_timings_ms);
          }
          if (obs.gradcam) {
            renderGradcamVisuals(obs.gradcam);
          }
          if (obs.analysis_id) {
            VisionState.activeAnalysisId = obs.analysis_id;
            await loadAnalysisBreakdown(obs.analysis_id);
            await refreshRecentAnalyses(obs.analysis_id);
          }
          setFeedback(
            obs.face_detected
              ? `Photo analyzed (${obs.predicted_expression || obs.inference_status} · ${obs.stage_timings_ms?.total_ms || 0} ms).`
              : "No clear face detected in uploaded photo.",
            false
          );
          await refreshVisionWorkspace();
        } catch (err) {
          setFeedback(`Photo analysis failed: ${err.message}`, true);
        } finally {
          VisionState.analyzing = false;
          updateActionButtonsState();
        }
      });
    }

    const btnEspCap = el("btn-vision-esp32-capture");
    if (btnEspCap) {
      btnEspCap.addEventListener("click", async () => {
        if (!VisionState.status?.esp32_cam?.online) {
          setFeedback("ESP32-CAM is offline. Connect a physical device first.", true);
          return;
        }
        try {
          const obs = await visionApi("/esp32-cam/capture", { method: "POST" });
          renderObservationCards(obs);
          drawOverlay(obs);
          await refreshVisionWorkspace();
        } catch (err) {
          setFeedback(err.message, true);
        }
      });
    }

    const busySwitch = el("v-user-busy");
    if (busySwitch) {
      busySwitch.addEventListener("change", async () => {
        try {
          await visionApi("/workflow/preferences", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_busy: busySwitch.checked }),
          });
          refreshWorkflowStatus();
          setFeedback(busySwitch.checked ? "Focus / Busy Mode enabled: auto-interruptions deferred." : "Focus / Busy Mode disabled.");
        } catch (_) { }
      });
    }

    const btnRunWf = el("btn-vision-run-workflow");
    if (btnRunWf) {
      btnRunWf.addEventListener("click", async () => {
        const busy = Boolean(el("v-user-busy")?.checked);
        setFeedback("Running 6-Agent Wellness Orchestration...");
        try {
          await visionApi("/workflow/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_busy: busy, include_rag_context: true }),
          });
          setFeedback("6-Agent Wellness Check completed.");
          await refreshVisionWorkspace();
        } catch (err) {
          setFeedback(err.message, true);
        }
      });
    }

    const checkinForm = el("vision-checkin-form");
    if (checkinForm) {
      checkinForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await visionApi("/checkins", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              self_reported_mood: el("v-checkin-mood")?.value || "neutral",
              self_reported_fatigue: Number(el("v-checkin-fatigue")?.value || 2),
              self_reported_stress: Number(el("v-checkin-stress")?.value || 2),
              notes: el("v-checkin-notes")?.value || null,
            }),
          });
          setFeedback("Wellness check-in saved (24h retention).");
          if (el("v-checkin-notes")) el("v-checkin-notes").value = "";
        } catch (err) {
          setFeedback(err.message, true);
        }
      });
    }

    const recsList = el("vision-recs-list");
    if (recsList) {
      recsList.addEventListener("click", async (e) => {
        const btnApp = e.target.closest(".v-btn-approve");
        const btnRej = e.target.closest(".v-btn-reject");
        const btnFb = e.target.closest(".v-btn-feedback");
        const btnChat = e.target.closest(".v-btn-ask-chat");

        if (btnApp) {
          const runId = btnApp.dataset.runId;
          const act = btnApp.dataset.actionType;
          const mins = btnApp.dataset.minutes;
          await visionApi(`/workflow/recommendations/${encodeURIComponent(runId)}/action`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ approved: true, action_type: act }),
          });
          startWellnessTimer(runId, act, mins);
          refreshVisionWorkspace();
        } else if (btnRej) {
          await visionApi(`/workflow/recommendations/${encodeURIComponent(btnRej.dataset.runId)}/action`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ approved: false, action_type: btnRej.dataset.actionType }),
          });
          refreshVisionWorkspace();
        } else if (btnFb) {
          await visionApi(`/workflow/recommendations/${encodeURIComponent(btnFb.dataset.runId)}/feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ feedback: btnFb.dataset.fb }),
          });
          setFeedback("Feedback saved.");
          refreshVisionWorkspace();
        } else if (btnChat) {
          const q = `Based on my latest wellness observation (${btnChat.dataset.summary}), what practical workplace recovery advice fits my current vitals?`;
          if (typeof switchView === "function") switchView("assistant");
          const input = el("chat-input");
          if (input) input.value = q;
        }
      });
    }

    const btnStopTimer = el("btn-vision-timer-stop");
    if (btnStopTimer) {
      btnStopTimer.addEventListener("click", () => {
        if (VisionState.activeTimerId) clearInterval(VisionState.activeTimerId);
        VisionState.activeTimerId = null;
        el("vision-active-timer")?.classList.add("hidden");
      });
    }

    // Overlay visibility & mirror toggles
    const ovMap = [
      ["v-ov-box", "box"],
      ["v-ov-eyes", "eyes"],
      ["v-ov-expr", "expr"],
      ["v-ov-conf", "conf"],
      ["v-ov-gradcam", "gradcam"],
      ["v-ov-mirror", "mirror"],
    ];
    ovMap.forEach(([id, key]) => {
      const cb = el(id);
      if (!cb) return;
      cb.addEventListener("change", () => {
        VisionState.overlayPrefs[key] = cb.checked;
        if (key === "mirror") {
          document.querySelector(".vision-viewport")?.classList.toggle("is-mirrored", cb.checked);
        }
        if (key === "gradcam" && cb.checked && VisionState.activeAnalysisId && !VisionState.activeGradcamImg) {
          requestGradCAM(VisionState.activeAnalysisId, el("v-gradcam-class-select")?.value || null);
        }
        if (VisionState.latestObservation) drawOverlay(VisionState.latestObservation);
      });
    });

    const btnPauseInf = el("btn-vision-pause-infer");
    if (btnPauseInf) {
      btnPauseInf.addEventListener("click", () => {
        VisionState.inferencePaused = !VisionState.inferencePaused;
        updateActionButtonsState();
        setFeedback(
          VisionState.inferencePaused
            ? "Inference paused while keeping live camera preview active."
            : "Live inference resumed."
        );
      });
    }

    const btnComputeGc = el("btn-vision-compute-gradcam");
    if (btnComputeGc) {
      btnComputeGc.addEventListener("click", () => {
        if (!VisionState.activeAnalysisId) return;
        const cls = el("v-gradcam-class-select")?.value || null;
        requestGradCAM(VisionState.activeAnalysisId, cls);
      });
    }

    const clsSelect = el("v-gradcam-class-select");
    if (clsSelect) {
      clsSelect.addEventListener("change", () => {
        if (VisionState.activeAnalysisId) {
          requestGradCAM(VisionState.activeAnalysisId, clsSelect.value || null);
        }
      });
    }

    const opSlider = el("v-gradcam-opacity");
    if (opSlider) {
      opSlider.addEventListener("input", () => {
        const pct = Number(opSlider.value || 45);
        VisionState.gradcamAlpha = pct / 100;
        const lbl = el("v-gradcam-opacity-val");
        if (lbl) lbl.textContent = `${pct}%`;
        if (VisionState.latestObservation) drawOverlay(VisionState.latestObservation);
      });
      opSlider.addEventListener("change", () => {
        if (VisionState.activeAnalysisId && VisionState.activeGradcam) {
          requestGradCAM(VisionState.activeAnalysisId, el("v-gradcam-class-select")?.value || null);
        }
      });
    }

    const anlSelect = el("v-analysis-select");
    if (anlSelect) {
      anlSelect.addEventListener("change", () => {
        if (anlSelect.value) loadAnalysisBreakdown(anlSelect.value);
      });
    }

    const btnAskAssist = el("btn-vision-ask-assistant");
    if (btnAskAssist) {
      btnAskAssist.addEventListener("click", () => {
        const obs = VisionState.latestObservation || VisionState.observations?.[0];
        const q = obs
          ? `Explain my latest Health Vision analysis (${obs.analysis_id || "latest"}): expression cue '${obs.predicted_expression || "unavailable"}', confidence ${obs.confidence != null ? (obs.confidence * 100).toFixed(1) + "%" : "N/A"}, EAR ${obs.ear_value != null ? obs.ear_value.toFixed(3) : "unavailable"}, which pipeline stages ran or were skipped, and what wellness guidance applies.`
          : "Inspect my Health Vision model readiness status and explain how the facial expression and EAR drowsiness pipeline works.";
        if (typeof switchView === "function") switchView("assistant");
        const input = el("chat-input");
        if (input) {
          input.value = q;
          input.focus();
        }
      });
    }

    const btnRefreshMm = el("btn-vision-refresh-mm");
    if (btnRefreshMm) {
      btnRefreshMm.addEventListener("click", () => refreshMultimodalHub());
    }

    const btnOpenDash = el("btn-vision-open-dashboard");
    if (btnOpenDash) {
      btnOpenDash.addEventListener("click", () => {
        if (typeof switchView === "function") switchView("overview");
      });
    }

    const btnOpenRag = el("btn-vision-open-rag");
    if (btnOpenRag) {
      btnOpenRag.addEventListener("click", () => {
        const q = VisionState.multimodalSummary?.nlp?.rag_query || "heart rate skin temperature wellness monitoring";
        if (typeof switchView === "function") switchView("knowledge");
        const ragInput = el("rag-search-input");
        const ragForm = el("rag-search-form");
        if (ragInput) {
          ragInput.value = q;
          if (ragForm) ragForm.dispatchEvent(new Event("submit", { cancelable: true, bubbles: true }));
        }
      });
    }

    const btnAskMm = el("btn-vision-ask-mm");
    if (btnAskMm) {
      btnAskMm.addEventListener("click", () => {
        const q =
          VisionState.multimodalSummary?.suggested_chat_prompt ||
          "Give me a multimodal summary of my latest camera cues, IoT vitals, active alerts, and relevant medical guidelines.";
        if (typeof switchView === "function") switchView("assistant");
        const input = el("chat-input");
        if (input) {
          input.value = q;
          input.focus();
        }
      });
    }

    const mmAlertsList = el("v-mm-alerts-list");
    if (mmAlertsList) {
      mmAlertsList.addEventListener("click", async (e) => {
        const ackBtn = e.target.closest(".v-mm-ack-btn");
        const askBtn = e.target.closest(".v-mm-ask-alert");
        if (ackBtn) {
          const aid = ackBtn.dataset.alertId;
          try {
            await fetch(`/api/v1/alerts/${encodeURIComponent(aid)}/acknowledge`, { method: "POST" });
            setFeedback("Health alert acknowledged.");
            refreshMultimodalHub();
          } catch (err) {
            setFeedback(`Could not acknowledge alert: ${err.message}`, true);
          }
        } else if (askBtn) {
          const q = `Explain my active alert '${askBtn.dataset.title}' together with my latest Health Vision cues and indexed medical guidelines.`;
          if (typeof switchView === "function") switchView("assistant");
          const input = el("chat-input");
          if (input) {
            input.value = q;
            input.focus();
          }
        }
      });
    }

    // Keep overlay canvas aligned on window/viewport resize
    const viewport = document.querySelector(".vision-viewport");
    if (viewport && typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        if (VisionState.latestObservation) drawOverlay(VisionState.latestObservation);
      });
      ro.observe(viewport);
    }
  }

  window.initHealthVisionView = function initHealthVisionView() {
    if (!VisionState.initialized) {
      VisionState.initialized = true;
      wireEvents();
      setSourceMode("webcam");
      startEsp32StatusPoller();
      try {
        const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
        if (tz) {
          visionApi("/workflow/preferences", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ client_timezone: tz }),
          }).catch(() => { });
        }
      } catch (_) { }
    }
    if (window.OneeCompanion && typeof window.OneeCompanion.init === "function") {
      window.OneeCompanion.init();
    }
    refreshVisionWorkspace();
  };
})();
