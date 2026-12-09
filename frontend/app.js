/**
 * AI Powered Health Intilligence System - Frontend Application
 *
 * Architecture:
 * 1. AgriRover Light-Mode Dashboard (#overview):
 *    - Sticky top header + live IoT telemetry feed bar with packet flash indicators
 *    - Resizable 2-column split grid: 2x2 sensor cards (Heart Rate, Skin IR, Room Temp, Humidity; no SpO2)
 *      with Last-Held reading persistence, slider presets, and 1-click manual logging
 *    - Integrated AI Health Assessment, Active Health Alerts (physiological only), Derived Metrics & Trends
 * 2. OneeLpuAgent NLP Chatbot & Voice Agent (#assistant):
 *    - Pure Health, Wellness & Clinical RAG assistant (zero IoT/hardware debugging noise)
 *    - Zero-delay sentence-streaming TTS (speaks Sentence 1 via Fish Audio s3-pro + Groq fallback
 *      while tokens are still streaming, with parallel sentence audio prefetching)
 *    - Zero-CLS floating voice overlay, mic barge-in interrupt, and VAD auto-send via Groq Whisper STT
 * 3. Hybrid RAG & Clinical NLP Evaluation (#knowledge):
 *    - BM25 + FAISS RRF retrieval inspector, PDF/MD/TXT ingestion, BiLSTM/DistilBERT/NER/Attention lab,
 *      benchmark cards, and PCA / t-SNE embedding map
 */

const DEFAULT_CLOUD_ORIGIN =
  "https://aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net";
const API_BASE =
  typeof window !== "undefined" &&
    window.location &&
    window.location.protocol &&
    window.location.protocol.startsWith("http")
    ? ""
    : DEFAULT_CLOUD_ORIGIN;

const VIEW_ORDER = ["overview", "assistant", "knowledge", "vision"];
const VALID_VIEWS = new Set(VIEW_ORDER);

function normalizeViewName(viewName) {
  const clean = String(viewName || "").trim().toLowerCase();
  if (clean === "alerts" || clean === "dashboard") return "overview";
  if (clean === "chat" || clean === "chatbot") return "assistant";
  if (
    clean === "system" ||
    clean === "diagnostics" ||
    clean === "settings" ||
    clean === "rag" ||
    clean === "nlp"
  ) {
    return "knowledge";
  }
  return VALID_VIEWS.has(clean) ? clean : "overview";
}

const VOICE_STATE_META = {
  idle: { label: "Voice Ready", pillClass: "pill-ok" },
  listening: { label: "Listening...", pillClass: "pill-caution" },
  transcribing: { label: "Transcribing...", pillClass: "pill-caution" },
  review_transcript: { label: "Review Speech", pillClass: "pill-neutral" },
  thinking: { label: "Thinking...", pillClass: "pill-neutral" },
  executing_tool: { label: "Checking Health Context", pillClass: "pill-neutral" },
  generating_speech: { label: "Starting Voice...", pillClass: "pill-ok" },
  playing_audio: { label: "Speaking Live", pillClass: "pill-ok" },
  playback_blocked: { label: "Click Enable Audio", pillClass: "pill-caution" },
  failed: { label: "Voice Standby", pillClass: "pill-crit" },
};

const TOOL_LABELS = {
  get_latest_vitals: "Current Vitals",
  get_telemetry_history: "Recent Vitals Trend",
  get_active_alerts: "Health Alerts",
  search_clinical_guidelines: "Medical Guidelines",
};

const THINKING_PHRASES = [
  "Reviewing your latest vitals & wellness context...",
  "Cross-checking indexed clinical reference guidelines...",
  "Evaluating active physiological health alerts...",
  "Preparing a clear, evidence-grounded explanation...",
];

const DEFAULT_SUGGESTIONS = [
  "Summarize my latest heart rate and skin temperature readings",
  "Are there any active health alerts I should pay attention to?",
  "What is a healthy adult resting heart rate range?",
  "How do warm room temperatures and humidity affect resting pulse?",
  "When should elevated heart rate or fever symptoms be evaluated by a doctor?",
];

const SLIDER_PRESETS = {
  normal: { hr: 72, skin: 33.4, ambT: 24.0, ambH: 50, label: "Resting normal baseline" },
  active: { hr: 116, skin: 34.8, ambT: 25.0, ambH: 54, label: "Post-exercise elevated pulse" },
  warm: { hr: 94, skin: 36.2, ambT: 32.5, ambH: 72, label: "Warm humid room exposure" },
  cool: { hr: 64, skin: 28.4, ambT: 19.5, ambH: 42, label: "Cool skin surface reading" },
};

const AppState = {
  activeView: "overview",
  window: "1h",
  chartSeries: "vitals",
  alertFilter: "unack",
  projMethod: "pca",
  benchmarksLoaded: false,
  theme: "light",

  // Chat session state
  sessionId:
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? `sess-${crypto.randomUUID()}`
      : `sess-${Date.now()}`,
  sessions: [],
  messages: [],
  suggestions: [...DEFAULT_SUGGESTIONS],
  isStreaming: false,
  streamAbort: null,
  thinkingTimer: null,
  userScrolledUp: false,

  // Telemetry & Analytics cache
  latestObservation: null,
  lastValidMetrics: (() => {
    try {
      const saved =
        typeof localStorage !== "undefined"
          ? localStorage.getItem("health_monitor_last_readings")
          : null;
      return saved ? JSON.parse(saved) : {};
    } catch (_) {
      return {};
    }
  })(),
  latestAnalytics: null,
  latestAlerts: [],
  vitalsChart: null,
  projChart: null,
  ws: null,
  wsConnectedBefore: false,
  iotRefreshTimer: null,

  // Voice & Live Streaming TTS state (Fish Audio s3-pro primary + Groq fallback always active)
  ttsProvider: "fish_audio",
  ttsFallbackEnabled: true,
  ttsVoice: "troy",
  fishReferenceId: "",
  voiceState: "idle",
  isRecording: false,
  isSpeaking: false,
  voiceCancelled: false,
  activeVoiceStreamQueue: null,
  mediaStream: null,
  mediaRecorder: null,
  audioChunks: [],
  vadCtx: null,
  vadTimer: null,
  speechDetected: false,
  recordingStartAt: 0,
  lastVoiceAt: 0,
  activeAudio: null,
  activeAudioMsgId: null,
  ttsAbort: null,
  ttsRequestSeq: 0,
  audioCtx: null,
  audioUnlocked: false,
  pendingAutoplayMsgId: null,
};

// ---------------------------------------------------------------------------
// SVG Icon Helper
// ---------------------------------------------------------------------------
function iconSVG(name, size = 14) {
  const s = `width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"`;
  switch (name) {
    case "speaker":
      return `<svg ${s}><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;
    case "play":
      return `<svg ${s}><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
    case "pause":
      return `<svg ${s}><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`;
    case "stop":
      return `<svg ${s}><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`;
    case "replay":
      return `<svg ${s}><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`;
    case "copy":
      return `<svg ${s}><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
    case "check":
      return `<svg ${s}><polyline points="20 6 9 17 4 12"/></svg>`;
    case "retry":
      return `<svg ${s}><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>`;
    case "info":
      return `<svg ${s}><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`;
    case "user":
      return `<svg ${s}><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>`;
    case "bot":
      return `<svg ${s}><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`;
    case "trash":
      return `<svg ${s}><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>`;
    default:
      return "";
  }
}

// ---------------------------------------------------------------------------
// Core Formatting & Sanitization Helpers
// ---------------------------------------------------------------------------
function prefersReducedMotion() {
  return (
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function escapeHTML(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function formatNum(val, digits = 1) {
  if (val === null || val === undefined || val === "" || Number.isNaN(Number(val))) return "--";
  return Number(val).toFixed(digits);
}

function formatAudioTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function formatTimeShort(isoStr) {
  if (!isoStr) return "--";
  try {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch (_) {
    return String(isoStr);
  }
}

function resolveFreshnessPillClass(freshness) {
  switch (String(freshness || "").toUpperCase()) {
    case "LIVE":
    case "RECENT":
      return "pill-ok";
    case "USER_ENTERED":
      return "pill-neutral";
    case "STALE":
      return "pill-caution";
    case "OFFLINE":
      return "pill-crit";
    default:
      return "pill-neutral";
  }
}

function normalizeTtsProvider(provider) {
  const val = String(provider || "").trim().toLowerCase();
  if (val === "groq") return "groq";
  if (val === "fish" || val === "fish_audio" || val === "fish-audio") return "fish_audio";
  return "fish_audio";
}

function resolveSpeechPayload(msg) {
  if (!msg || typeof msg !== "object") return null;
  if (msg.speech_summary_status && msg.speech_summary_status !== "ready") return null;
  const txt = typeof msg.speech_summary === "string" ? msg.speech_summary.trim() : "";
  return txt ? { text: txt, exact_text: true } : null;
}

function resolveTtsRequestPayload(msg, opts = {}) {
  const sp = resolveSpeechPayload(msg);
  if (!sp) return null;
  const provider = normalizeTtsProvider(opts.provider || "fish_audio");
  const req = {
    text: sp.text,
    provider,
    voice: opts.voice || "troy",
    language: opts.language || "en",
    exact_text: true,
    fallback_enabled: Boolean(opts.fallbackEnabled),
  };
  if (provider === "fish_audio" && opts.referenceId && String(opts.referenceId).trim()) {
    req.reference_id = String(opts.referenceId).trim();
  }
  return req;
}

function formatTtsProviderShortLabel(provider, model = "") {
  const norm = normalizeTtsProvider(provider);
  if (norm === "fish_audio") {
    return model ? `Fish Audio (${model})` : "Fish Audio";
  }
  return model ? `Groq Orpheus (${model})` : "Groq Orpheus";
}

function cleanMarkdownForSpeech(raw) {
  if (!raw) return "";
  return String(raw)
    .replace(/```[\s\S]*?```/g, " ")
    .split("\n")
    .filter((line) => {
      const t = line.trim();
      if (!t) return false;
      if (/^\|.*\|$/.test(t) || /^\|?[\s:-]+\|[\s|:-]*$/.test(t)) return false;
      return true;
    })
    .join(" ")
    .replace(/\[C\d+\]/gi, "")
    .replace(/#+\s*/g, "")
    .replace(/[*_~`]/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\|[^\n|]+\|/g, " ")
    .replace(/(^|\s)[-*]\s+/g, " ")
    .replace(/°\s*C\b/gi, " degrees Celsius")
    .replace(/°\s*F\b/gi, " degrees Fahrenheit")
    .replace(/\bBPM\b/gi, "beats per minute")
    .replace(/%\s*RH\b/gi, " percent humidity")
    .replace(/\s+/g, " ")
    .replace(/\s+([.,!?;:])/g, "$1")
    .trim();
}

function skeletonCardsHTML(count = 2) {
  return Array.from({ length: count })
    .map(
      () => `
      <div class="skeleton-card" aria-hidden="true">
        <div class="skeleton-line h-lg w-60"></div>
        <div class="skeleton-line w-75"></div>
        <div class="skeleton-line w-40"></div>
      </div>`
    )
    .join("");
}

function setFieldError(inputEl, errorEl, msg) {
  if (inputEl) inputEl.setAttribute("aria-invalid", msg ? "true" : "false");
  if (errorEl) {
    errorEl.textContent = msg || "";
    errorEl.classList.toggle("hidden", !msg);
  }
}

// ---------------------------------------------------------------------------
// API Fetch, Top Progress Bar & Background Tasks
// ---------------------------------------------------------------------------
let _topProgressDepth = 0;
function beginTopProgress() {
  if (typeof document === "undefined") return;
  _topProgressDepth += 1;
  document.getElementById("global-top-progress")?.classList.remove("hidden");
}

function endTopProgress() {
  if (typeof document === "undefined") return;
  _topProgressDepth = Math.max(0, _topProgressDepth - 1);
  if (_topProgressDepth === 0) {
    document.getElementById("global-top-progress")?.classList.add("hidden");
  }
}

async function apiFetch(path, options = {}) {
  beginTopProgress();
  try {
    const resp = await fetch(`${API_BASE}${path}`, options);
    const contentType = resp.headers.get("content-type") || "";
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      if (contentType.includes("application/json")) {
        const data = await resp.json().catch(() => null);
        if (data?.detail) {
          detail = Array.isArray(data.detail)
            ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
            : String(data.detail);
        }
      } else {
        const txt = await resp.text().catch(() => "");
        if (txt) detail = txt.slice(0, 180);
      }
      throw new Error(detail);
    }
    if (contentType.includes("application/json")) {
      return await resp.json();
    }
    return resp;
  } finally {
    endTopProgress();
  }
}

function setButtonLoading(btn, isLoading, loadingText = "Working...") {
  if (!btn) return;
  if (isLoading) {
    if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHTML(loadingText)}</span>`;
  } else {
    btn.disabled = false;
    if (btn.dataset.origHtml) {
      btn.innerHTML = btn.dataset.origHtml;
      delete btn.dataset.origHtml;
    }
  }
}

const _bgTasks = new Map();
function upsertBackgroundTask(task) {
  if (!task || !task.id) return;
  const prev = _bgTasks.get(task.id) || {};
  _bgTasks.set(task.id, { ...prev, ...task, updatedAt: Date.now() });
  renderBackgroundTasks();
}

function removeBackgroundTask(taskId) {
  _bgTasks.delete(taskId);
  renderBackgroundTasks();
}

function toggleBgTasksDock(forceOpen = null) {
  const dock = document.getElementById("bg-tasks-dock");
  const pill = document.getElementById("btn-bg-tasks");
  if (!dock) return;
  const isOpen = !dock.classList.contains("hidden");
  const next = forceOpen !== null ? Boolean(forceOpen) : !isOpen;
  dock.classList.toggle("hidden", !next);
  pill?.setAttribute("aria-expanded", String(next));
}

function renderBackgroundTasks() {
  if (typeof document === "undefined") return;
  const pill = document.getElementById("btn-bg-tasks");
  const pillLbl = document.getElementById("bg-tasks-pill-label");
  const list = document.getElementById("bg-tasks-list");
  const dock = document.getElementById("bg-tasks-dock");
  const items = Array.from(_bgTasks.values()).sort((a, b) => b.updatedAt - a.updatedAt);
  const running = items.filter((t) => t.status === "running");

  if (pill) {
    if (items.length === 0) {
      pill.classList.add("hidden");
      dock?.classList.add("hidden");
    } else {
      pill.classList.remove("hidden");
      const spinner = pill.querySelector(".btn-spinner");
      if (spinner) spinner.classList.toggle("hidden", running.length === 0);
      if (pillLbl) {
        pillLbl.textContent =
          running.length > 0 ? `${running[0].shortLabel || "Indexing"} ${running[0].pct ?? 0}%` : `${items.length} done`;
      }
    }
  }

  if (!list) return;
  list.innerHTML = items.length
    ? items
      .map((t) => {
        const pct = Math.max(0, Math.min(100, Number(t.pct ?? 0)));
        const badgeCls =
          t.status === "completed" ? "pill-ok" : t.status === "failed" ? "pill-crit" : "pill-caution";
        const statusTxt =
          t.status === "completed" ? "Done" : t.status === "failed" ? "Failed" : `${pct}%`;
        return `
            <div class="bg-task-item">
              <div class="bg-task-row">
                <strong>${escapeHTML(t.title || "Background Job")}</strong>
                <span class="pill ${badgeCls}">${escapeHTML(statusTxt)}</span>
              </div>
              <div class="progress-track">
                <div class="progress-fill" style="width:${pct}%"></div>
              </div>
              <div class="bg-task-row">
                <span class="muted-sm">${escapeHTML(t.detail || "")}</span>
                ${t.status !== "running"
            ? `<button type="button" class="btn btn-xs btn-surface" data-dismiss-bg="${escapeHTML(t.id)}">Dismiss</button>`
            : ""
          }
              </div>
            </div>`;
      })
      .join("")
    : `<span class="muted-sm">No active background jobs.</span>`;

  list.querySelectorAll("[data-dismiss-bg]").forEach((btn) => {
    btn.addEventListener("click", () => removeBackgroundTask(btn.dataset.dismissBg));
  });
}

// ---------------------------------------------------------------------------
// Toast Notifications, Confirm Dialog & Tooltips
// ---------------------------------------------------------------------------
function showToast(message, type = "info", duration = 3500) {
  if (typeof document === "undefined") return;
  const region = document.getElementById("toast-region");
  if (!region) return;
  const item = document.createElement("div");
  item.className = `toast-item toast-${type}`;
  item.innerHTML = `
    <span class="toast-dot" aria-hidden="true"></span>
    <span class="toast-text">${escapeHTML(message)}</span>
    <button type="button" class="toast-close" aria-label="Dismiss">&times;</button>`;

  const dismiss = () => {
    if (item.isConnected) item.remove();
  };
  item.querySelector(".toast-close")?.addEventListener("click", dismiss);
  region.appendChild(item);
  while (region.children.length > 4) {
    region.firstElementChild?.remove();
  }
  if (duration > 0) setTimeout(dismiss, duration);
}

function closeDialogSafe(dlg) {
  if (dlg && dlg.open) dlg.close();
}

function confirmAction(title, message, proceedLabel = "Confirm") {
  return new Promise((resolve) => {
    const dlg = document.getElementById("confirm-dialog");
    if (!dlg) {
      resolve(false);
      return;
    }
    const titleEl = document.getElementById("confirm-dialog-title");
    const msgEl = document.getElementById("confirm-dialog-message");
    const okBtn = document.getElementById("btn-confirm-proceed");
    const cancelBtn = document.getElementById("btn-confirm-cancel");
    const closeBtn = document.getElementById("btn-close-confirm");

    if (titleEl) titleEl.textContent = title;
    if (msgEl) msgEl.textContent = message;
    if (okBtn) okBtn.textContent = proceedLabel;

    let settled = false;
    const finish = (val) => {
      if (settled) return;
      settled = true;
      dlg.removeEventListener("cancel", onCancel);
      okBtn?.removeEventListener("click", onOk);
      cancelBtn?.removeEventListener("click", onCancel);
      closeBtn?.removeEventListener("click", onCancel);
      closeDialogSafe(dlg);
      resolve(val);
    };
    const onOk = () => finish(true);
    const onCancel = (e) => {
      e?.preventDefault?.();
      finish(false);
    };

    okBtn?.addEventListener("click", onOk);
    cancelBtn?.addEventListener("click", onCancel);
    closeBtn?.addEventListener("click", onCancel);
    dlg.addEventListener("cancel", onCancel);
    dlg.showModal();
  });
}

function initPortalTooltips() {
  if (typeof document === "undefined") return;
  const tip = document.getElementById("floating-tooltip");
  if (!tip) return;

  let activeTarget = null;
  const hideTooltip = () => {
    activeTarget = null;
    tip.classList.add("hidden");
    tip.setAttribute("aria-hidden", "true");
  };

  const showTooltip = (target) => {
    const text = target?.getAttribute("data-tooltip");
    if (!text) {
      hideTooltip();
      return;
    }
    tip.textContent = text;
    tip.classList.remove("hidden");
    tip.setAttribute("aria-hidden", "false");

    const rect = target.getBoundingClientRect();
    const tipRect = tip.getBoundingClientRect();
    const pad = 10;
    let top = rect.bottom + 8;
    if (top + tipRect.height > window.innerHeight - pad && rect.top - tipRect.height - 8 > pad) {
      top = rect.top - tipRect.height - 8;
    }
    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  };

  document.addEventListener("mouseover", (e) => {
    const target = e.target?.closest?.("[data-tooltip]");
    if (!target) return;
    activeTarget = target;
    showTooltip(target);
  });
  document.addEventListener("mouseout", (e) => {
    if (!activeTarget) return;
    if (e.relatedTarget?.closest?.("[data-tooltip]") === activeTarget) return;
    hideTooltip();
  });
  window.addEventListener("scroll", hideTooltip, true);
}

// ---------------------------------------------------------------------------
// Safe Markdown & SmoothTokenPacer (OneeLpuAgent Pattern)
// ---------------------------------------------------------------------------
function renderInlineMarkdown(escapedText) {
  let out = escapedText;
  const codeSpans = [];
  out = out.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0001CODE${idx}\u0001`;
  });

  out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|\/[^\s)]+)\)/g, (_, label, url) => {
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");

  out = out.replace(
    /\[(C\d+)\]/g,
    `<button type="button" class="inline-cite-badge" data-cite-jump="$1" aria-label="Jump to citation $1">$1</button>`
  );

  out = out.replace(/\u0001CODE(\d+)\u0001/g, (_, idx) => codeSpans[Number(idx)] || "");
  return out;
}

function renderTableCellHtml(rawCell) {
  return String(rawCell || "")
    .split(/<br\s*\/?>/i)
    .map((part) => renderInlineMarkdown(escapeHTML(part)))
    .join("<br/>");
}

function renderMarkdown(rawText) {
  if (!rawText) return "";
  const normalized = String(rawText).replace(/\r\n/g, "\n");
  const codeBlocks = [];

  const withPlaceholders = normalized.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const cleanLang = escapeHTML((lang || "").trim());
    const langBar = cleanLang ? `<div class="md-code-lang">${cleanLang}</div>` : "";
    codeBlocks.push(`<div class="md-code-block">${langBar}<pre><code>${escapeHTML(code.trimEnd())}</code></pre></div>`);
    return `\n\u0000CODEBLOCK_${idx}\u0000\n`;
  });

  const lines = withPlaceholders.split("\n");
  const htmlParts = [];
  let inUl = false;
  let inOl = false;
  let inTable = false;
  let tableHeaderParsed = false;
  let paragraphLines = [];

  const flushParagraph = () => {
    if (paragraphLines.length) {
      htmlParts.push(`<p>${paragraphLines.map((l) => renderInlineMarkdown(escapeHTML(l))).join("<br/>")}</p>`);
      paragraphLines = [];
    }
  };

  const closeLists = () => {
    if (inUl) {
      htmlParts.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      htmlParts.push("</ol>");
      inOl = false;
    }
  };

  const closeTable = () => {
    if (inTable) {
      htmlParts.push(tableHeaderParsed ? "</tbody></table></div>" : "</thead></table></div>");
      inTable = false;
      tableHeaderParsed = false;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      flushParagraph();
      closeLists();
      closeTable();
      continue;
    }

    const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
    if (cbMatch) {
      flushParagraph();
      closeLists();
      closeTable();
      htmlParts.push(codeBlocks[Number(cbMatch[1])] || "");
      continue;
    }

    if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
      flushParagraph();
      closeLists();
      closeTable();
      htmlParts.push("<hr/>");
      continue;
    }

    if (trimmed.startsWith("|") && trimmed.includes("|", 1)) {
      flushParagraph();
      closeLists();
      const rawCells = trimmed
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim());

      if (/^[\s|:-]+$/.test(trimmed.replace(/\|/g, "")) && rawCells.every((c) => /^:?-+:?$/.test(c))) {
        if (inTable && !tableHeaderParsed) {
          htmlParts.push("</thead><tbody>");
          tableHeaderParsed = true;
        }
        continue;
      }

      if (!inTable) {
        inTable = true;
        tableHeaderParsed = false;
        htmlParts.push('<div class="md-table-wrap"><table><thead>');
        htmlParts.push(`<tr>${rawCells.map((c) => `<th>${renderTableCellHtml(c)}</th>`).join("")}</tr>`);
      } else if (!tableHeaderParsed) {
        htmlParts.push("</thead><tbody>");
        tableHeaderParsed = true;
        htmlParts.push(`<tr>${rawCells.map((c) => `<td>${renderTableCellHtml(c)}</td>`).join("")}</tr>`);
      } else {
        htmlParts.push(`<tr>${rawCells.map((c) => `<td>${renderTableCellHtml(c)}</td>`).join("")}</tr>`);
      }
      continue;
    }
    closeTable();

    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      flushParagraph();
      closeLists();
      const lvl = Math.min(4, hMatch[1].length + 1);
      htmlParts.push(`<h${lvl}>${renderInlineMarkdown(escapeHTML(hMatch[2]))}</h${lvl}>`);
      continue;
    }

    if (trimmed.startsWith("> ")) {
      flushParagraph();
      closeLists();
      htmlParts.push(`<blockquote>${renderInlineMarkdown(escapeHTML(trimmed.slice(2)))}</blockquote>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      flushParagraph();
      if (inOl) {
        htmlParts.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        htmlParts.push("<ul>");
        inUl = true;
      }
      htmlParts.push(`<li>${renderInlineMarkdown(escapeHTML(ulMatch[1]))}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      flushParagraph();
      if (inUl) {
        htmlParts.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        htmlParts.push("<ol>");
        inOl = true;
      }
      htmlParts.push(`<li>${renderInlineMarkdown(escapeHTML(olMatch[1]))}</li>`);
      continue;
    }

    closeLists();
    paragraphLines.push(rawLine);
  }

  flushParagraph();
  closeLists();
  closeTable();
  return htmlParts.join("");
}

function renderStreamingMarkdownSafe(text) {
  let safe = String(text || "");
  const fenceCount = (safe.match(/```/g) || []).length;
  if (fenceCount % 2 === 1) safe += "\n```";
  const lastNl = safe.lastIndexOf("\n");
  const tail = lastNl >= 0 ? safe.slice(lastNl + 1) : safe;
  if (tail.startsWith("|") && !tail.trimEnd().endsWith("|")) {
    safe = lastNl >= 0 ? safe.slice(0, lastNl) : "";
  }
  return renderMarkdown(safe);
}

class SmoothTokenPacer {
  constructor(onEmit, { intervalMs = 16 } = {}) {
    this.onEmit = onEmit;
    this.intervalMs = intervalMs;
    this.buffer = "";
    this.displayed = "";
    this.timer = null;
    this.streamDone = false;
    this.doneCallback = null;
    this.aborted = false;
  }

  enqueue(chunk) {
    if (this.aborted || !chunk) return;
    if (prefersReducedMotion()) {
      this.displayed += chunk;
      this.onEmit(this.displayed);
      return;
    }
    this.buffer += chunk;
    if (!this.timer) {
      this.timer = setInterval(() => this._tick(), this.intervalMs);
    }
  }

  _tick() {
    if (this.aborted) {
      this.abort();
      return;
    }
    if (!this.buffer.length) {
      if (this.streamDone) {
        clearInterval(this.timer);
        this.timer = null;
        if (typeof this.doneCallback === "function") {
          const cb = this.doneCallback;
          this.doneCallback = null;
          cb(this.displayed);
        }
      }
      return;
    }

    if (this.buffer.startsWith("|") || this.displayed.endsWith("\n|")) {
      const nlIdx = this.buffer.indexOf("\n");
      if (nlIdx >= 0) {
        const step = this.buffer.slice(0, nlIdx + 1);
        this.buffer = this.buffer.slice(nlIdx + 1);
        this.displayed += step;
        this.onEmit(this.displayed);
        return;
      }
      if (!this.streamDone && this.buffer.length < 160) return;
    }

    const chars = this.buffer.length > 180 ? 20 : this.buffer.length > 70 ? 9 : 5;
    let slice = this.buffer.slice(0, chars);
    const nextWs = this.buffer.slice(chars).search(/[\s\n]/);
    if (nextWs > 0 && nextWs <= 8) {
      slice = this.buffer.slice(0, chars + nextWs + 1);
    }
    const tableBoundary = slice.indexOf("\n|");
    if (tableBoundary >= 0) {
      slice = slice.slice(0, tableBoundary + 1);
    }
    this.buffer = this.buffer.slice(slice.length);
    this.displayed += slice;
    this.onEmit(this.displayed);
  }

  flushNow() {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    if (this.buffer.length) {
      this.displayed += this.buffer;
      this.buffer = "";
      this.onEmit(this.displayed);
    }
    return this.displayed;
  }

  finish(onDone) {
    this.streamDone = true;
    this.doneCallback = onDone || null;
    if (prefersReducedMotion() || !this.buffer.length) {
      this.flushNow();
      if (typeof this.doneCallback === "function") {
        const cb = this.doneCallback;
        this.doneCallback = null;
        cb(this.displayed);
      }
    }
  }

  abort() {
    this.aborted = true;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.buffer = "";
    this.doneCallback = null;
  }
}

// ---------------------------------------------------------------------------
// Theme & 3-Page Navigation (Dashboard | NLP Chatbot | RAG)
// ---------------------------------------------------------------------------
function applyTheme(mode, persist = true) {
  const clean = mode === "dark" ? "dark" : "light";
  AppState.theme = clean;
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = clean;
    document.querySelectorAll(".theme-btn").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.themeChoice === clean));
    });
  }
  if (persist) {
    try {
      localStorage.setItem("hms_agri_theme", clean);
    } catch (_) { }
  }
  refreshChartsForTheme();
}

function getThemeChartPalette() {
  const isDark = AppState.theme === "dark";
  return {
    tick: isDark ? "#B6B09F" : "#B6B09F",
    grid: isDark ? "rgba(182, 176, 159, 0.16)" : "rgba(182, 176, 159, 0.22)",
    legend: isDark ? "#F2F2F2" : "#000000",
    hr: isDark ? "#EAE4D5" : "#0d7c57",
    skin: isDark ? "#fbbf24" : "#d97706",
    amb: isDark ? "#94a3b8" : "#475569",
    hum: isDark ? "#38bdf8" : "#0284c7",
    tooltipBg: isDark ? "#000000" : "#ffffff",
    tooltipBorder: isDark ? "rgba(182, 176, 159, 0.34)" : "rgba(182, 176, 159, 0.45)",
  };
}

function refreshChartsForTheme() {
  const p = getThemeChartPalette();
  [AppState.vitalsChart, AppState.projChart].forEach((chart) => {
    if (!chart) return;
    if (chart.options?.plugins?.legend?.labels) {
      chart.options.plugins.legend.labels.color = p.legend;
    }
    if (chart.options?.plugins?.tooltip) {
      chart.options.plugins.tooltip.backgroundColor = p.tooltipBg;
      chart.options.plugins.tooltip.titleColor = p.legend;
      chart.options.plugins.tooltip.bodyColor = p.tick;
      chart.options.plugins.tooltip.borderColor = p.tooltipBorder;
    }
    if (chart.options?.scales) {
      Object.values(chart.options.scales).forEach((sc) => {
        if (sc.ticks) sc.ticks.color = p.tick;
        if (sc.title) sc.title.color = p.tick;
        if (sc.grid && sc.grid.drawOnChartArea !== false) sc.grid.color = p.grid;
      });
    }
    chart.update("none");
  });
}

function switchView(viewName, { updateHash = true } = {}) {
  const target = normalizeViewName(viewName);
  const applyDOM = () => {
    AppState.activeView = target;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === target;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-current", active ? "page" : "false");
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      const active = panel.id === `view-${target}`;
      panel.classList.toggle("active", active);
      panel.hidden = !active;
    });
  };

  if (
    AppState.activeView !== target &&
    typeof document !== "undefined" &&
    typeof document.startViewTransition === "function" &&
    !prefersReducedMotion()
  ) {
    try {
      const vt = document.startViewTransition(applyDOM);
      vt.finished.finally(() => {
        if (target === "overview" && AppState.vitalsChart) AppState.vitalsChart.resize();
        if (target === "knowledge" && AppState.projChart) AppState.projChart.resize();
      });
    } catch (_) {
      applyDOM();
    }
  } else {
    applyDOM();
  }

  if (updateHash && typeof window !== "undefined" && window.location.hash !== `#${target}`) {
    try {
      history.replaceState(null, "", `#${target}`);
    } catch (_) {
      window.location.hash = `#${target}`;
    }
  }

  if (target === "overview") {
    if (typeof window.OneeCompanion?.onViewDeactivated === "function") {
      window.OneeCompanion.onViewDeactivated();
    }
    stopActiveTTS();
    if (AppState.isRecording && typeof stopVoiceRecording === "function") stopVoiceRecording(true);
    refreshOverview();
    loadAlertsAndThresholds();
  } else if (target === "assistant") {
    if (typeof window.OneeCompanion?.onViewDeactivated === "function") {
      window.OneeCompanion.onViewDeactivated();
    }
    initAssistantView();
  } else if (target === "knowledge") {
    if (typeof window.OneeCompanion?.onViewDeactivated === "function") {
      window.OneeCompanion.onViewDeactivated();
    }
    stopActiveTTS();
    if (AppState.isRecording && typeof stopVoiceRecording === "function") stopVoiceRecording(true);
    loadDocuments();
    loadEvaluationBenchmarks(false);
    loadProjection(AppState.projMethod);
  } else if (target === "vision") {
    stopActiveTTS();
    if (AppState.isRecording && typeof stopVoiceRecording === "function") stopVoiceRecording(true);
    if (typeof window !== "undefined" && typeof window.initHealthVisionView === "function") {
      window.initHealthVisionView();
    }
    if (typeof window.OneeCompanion?.onViewActivated === "function") {
      window.OneeCompanion.onViewActivated();
    }
  }
}

// ---------------------------------------------------------------------------
// AgriRover Draggable Panel Resizer + Slider Preset Controls
// ---------------------------------------------------------------------------
function initDraggableResizer() {
  const resizer = document.getElementById("panelResizer");
  const grid = document.getElementById("dashboardGrid");
  if (!resizer || !grid) return;

  try {
    const savedW = Number(localStorage.getItem("hms_left_panel_width"));
    if (Number.isFinite(savedW) && savedW >= 310 && savedW <= 540) {
      grid.style.setProperty("--left-panel-width", `${savedW}px`);
    }
  } catch (_) { }

  let dragging = false;
  const onMove = (e) => {
    if (!dragging) return;
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const rect = grid.getBoundingClientRect();
    const width = Math.max(310, Math.min(540, Math.round(clientX - rect.left)));
    grid.style.setProperty("--left-panel-width", `${width}px`);
    if (AppState.vitalsChart) AppState.vitalsChart.resize();
  };

  const onUp = () => {
    if (!dragging) return;
    dragging = false;
    resizer.classList.remove("dragging");
    document.body.style.cursor = "";
    const cur = parseInt(getComputedStyle(grid).getPropertyValue("--left-panel-width"), 10);
    if (Number.isFinite(cur)) {
      try {
        localStorage.setItem("hms_left_panel_width", String(cur));
      } catch (_) { }
    }
  };

  resizer.addEventListener("mousedown", (e) => {
    e.preventDefault();
    dragging = true;
    resizer.classList.add("dragging");
    document.body.style.cursor = "col-resize";
  });
  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function updateSliderPreviewText() {
  const hr = document.getElementById("slider-hr")?.value || "74";
  const skin = document.getElementById("slider-skin")?.value || "33.4";
  const ambT = document.getElementById("slider-amb-t")?.value || "24.5";
  const ambH = document.getElementById("slider-amb-h")?.value || "52";
  const txt = document.getElementById("sliderPreviewText");
  if (txt) {
    txt.textContent = `${hr} BPM · ${Number(skin).toFixed(1)}°C Skin · ${Number(ambT).toFixed(1)}°C · ${ambH}% RH`;
  }
}

function flashIotChip(chipId) {
  const el = document.getElementById(chipId);
  if (!el) return;
  el.classList.remove("flash");
  void el.offsetWidth;
  el.classList.add("flash");
}

// ---------------------------------------------------------------------------
// Dashboard: Telemetry, Explanations, Signal Ring, Alerts & Trends Chart
// ---------------------------------------------------------------------------
function sanitizeSummaryText(raw) {
  if (!raw) return "";
  return String(raw)
    .replace(/^Manual:\s*/i, "")
    .replace(/,\s*SpO2\s+[^;,)]+/gi, "")
    .replace(/\bSpO2\s+[^;,)]+[;,]?\s*/gi, "")
    .replace(/\s{2,}/g, " ")
    .replace(/;\s*;/g, ";")
    .trim();
}

function buildPlainLanguageExplanations(obs, analytics) {
  if (!obs) {
    return {
      hr: "Waiting for HW-227 optical pulse reading or manual slider entry.",
      skin: "Non-contact IR surface reading (GY-906); typically 2-4 °C below core body temperature.",
      ambient: "Ambient room temperature and relative humidity (DHT11).",
      summary:
        "No live ESP8266 stream or manual health entry recorded yet. Stream from NodeMCU or click Log Slider Reading on the left.",
      notes: [
        "Last valid sensor values are automatically held when you lift your finger.",
        "Consumer wellness sensors provide informational tracking rather than clinical diagnosis.",
      ],
    };
  }

  const flags = obs.quality_flags || [];
  const noFinger = flags.includes("no_finger_on_max30102") || flags.includes("no_finger_on_hw227");
  const hr = obs.filtered_hr_bpm ?? obs.heart_rate_bpm;
  const skin = obs.filtered_skin_temp_c ?? obs.skin_surface_temp_c;
  const ambT = obs.ambient_temp_c;
  const ambH = obs.ambient_humidity_pct;
  const isManual = obs.source_mode === "USER_ENTERED";

  let hrExp = "Filtered optical pulse rate within resting band.";
  if (hr === null || hr === undefined) {
    hrExp = isManual
      ? "Heart rate was omitted from this manual entry."
      : noFinger
        ? "Finger lifted from HW-227 sensor; holding your most recent pulse reading on the card."
        : "Waiting for steady fingertip pulse waveform.";
  } else if (hr < 55) {
    hrExp = `Pulse ${Math.round(hr)} BPM is below the typical 60-100 BPM adult resting band.`;
  } else if (hr > 100) {
    hrExp = `Pulse ${Math.round(hr)} BPM is elevated above the typical 60-100 BPM resting range.`;
  } else {
    hrExp = `Pulse ${Math.round(hr)} BPM sits comfortably within the 60-100 BPM resting range.`;
  }

  let skinExp = "Surface IR reading (typically 2-4 °C below core temperature).";
  if (skin !== null && skin !== undefined) {
    if (skin > 37.5) {
      skinExp = `Elevated skin surface IR (${Number(skin).toFixed(1)} °C); check core temperature if feeling warm.`;
    } else if (skin < 29.0) {
      skinExp = `Cool peripheral skin surface (${Number(skin).toFixed(1)} °C), common in cool rooms or distant probe placement.`;
    } else {
      skinExp = `Normal skin surface IR (${Number(skin).toFixed(1)} °C; non-core peripheral reading).`;
    }
  }

  let ambExp = "Ambient room temperature and relative humidity.";
  if (ambT !== null && ambH !== null && ambT !== undefined && ambH !== undefined) {
    ambExp =
      ambT > 31 || ambH > 72
        ? `Warm/humid room (${Number(ambT).toFixed(1)} °C, ${Math.round(ambH)}% RH) can raise resting heart rate and skin temp.`
        : `Comfortable indoor microclimate (${Number(ambT).toFixed(1)} °C, ${Math.round(ambH)}% RH).`;
  }

  const freshness = obs.freshness || (isManual ? "USER_ENTERED" : "LIVE");
  const prefix = isManual
    ? "Manual Health Entry: "
    : freshness === "LIVE"
      ? "Live NodeMCU Telemetry: "
      : `Last Telemetry (${freshness}): `;

  const notes = [];
  if (analytics?.sample_count) {
    notes.push(`${analytics.sample_count} sample(s) analyzed in ${analytics.window || AppState.window} window`);
  }
  if (analytics?.notes?.length) {
    notes.push(...analytics.notes.slice(0, 2));
  }

  const cleanSummary = sanitizeSummaryText(obs.observation_summary || "Vitals processed.");
  return {
    hr: hrExp,
    skin: skinExp,
    ambient: ambExp,
    summary: `${prefix}${cleanSummary}`,
    notes,
  };
}

function buildWellnessSuggestions(obs) {
  if (!obs) {
    return [
      "Place your fingertip steadily on the pulse sensor or log a manual reading to generate personalized wellness tips.",
      "Keep your room between 20-26 °C and 35-60% humidity for reliable resting baseline measurements.",
    ];
  }
  const hr = obs.filtered_hr_bpm ?? obs.heart_rate_bpm;
  const skin = obs.filtered_skin_temp_c ?? obs.skin_surface_temp_c;
  const ambT = obs.ambient_temp_c;
  const ambH = obs.ambient_humidity_pct;
  const tips = [];

  if (hr !== null && hr !== undefined) {
    if (hr > 100) {
      tips.push(`Elevated pulse (${Math.round(hr)} BPM): Sit comfortably for 5 minutes, practice slow breathing, hydrate with water, and re-check.`);
    } else if (hr < 55) {
      tips.push(`Low pulse (${Math.round(hr)} BPM): Verify steady fingertip contact. If you feel dizzy, lightheaded, or fatigued, seek clinical evaluation.`);
    } else {
      tips.push(`Resting pulse (${Math.round(hr)} BPM) is within the typical 60-100 BPM adult band. Maintain regular hydration and light movement.`);
    }
  }

  if (skin !== null && skin !== undefined) {
    if (skin > 37.5) {
      tips.push(`Warm skin surface IR (${Number(skin).toFixed(1)} °C): Confirm with a standard oral or ear thermometer, drink fluids, and rest in a cool room.`);
    } else if (skin < 29.0) {
      tips.push(`Cool peripheral skin (${Number(skin).toFixed(1)} °C): Warm your hands and aim the IR sensor 2-4 cm from your forehead or inner wrist.`);
    }
  }

  if (ambT !== null && ambT !== undefined && (ambT > 30 || (ambH !== null && ambH > 70))) {
    tips.push(`Warm/humid room (${Number(ambT).toFixed(1)} °C, ${Math.round(ambH ?? 0)}% RH): Increase airflow or cooling and drink extra fluids to reduce thermal cardiovascular strain.`);
  } else if (ambT !== null && ambT !== undefined && ambT < 18) {
    tips.push(`Cool room (${Number(ambT).toFixed(1)} °C): Cooler air can lower peripheral skin temperature readings without indicating low core temperature.`);
  }

  if (!tips.length) {
    tips.push("Current physiological and room readings look steady. Ask the NLP Chatbot if you want clinical guideline context for any symptom.");
  }
  return tips.slice(0, 3);
}

function buildExplainableAlertGuidance(alert) {
  const title = String(alert?.title || "Health Threshold Alert");
  const lower = `${title} ${alert?.metric_name || ""}`.toLowerCase();
  const isCrit = String(alert?.severity || "").toUpperCase() === "CRITICAL";
  const isHigh = lower.includes("high") || lower.includes("tachy") || lower.includes("elevated");
  const isLow = lower.includes("low") || lower.includes("brady") || lower.includes("cool");

  if (lower.includes("heart") || lower.includes("pulse") || lower.includes("hr")) {
    if (isHigh) {
      return {
        why: isCrit
          ? "Sustained very high heart rate crossed the critical safety threshold. Intense exertion, dehydration, fever, stress, or arrhythmia can trigger this."
          : "Heart rate stayed above the normal resting threshold (100 BPM) across consecutive readings, often due to activity, caffeine, stress, or warm room air.",
        suggestions: [
          "Pause physical activity, sit upright, and take slow deep breaths for 5 minutes before re-checking.",
          "Drink a glass of water and avoid caffeine or nicotine while pulse is elevated.",
          "Seek urgent medical care immediately if accompanied by chest pain, shortness of breath, or fainting.",
        ],
        chatPrompt: `Explain my "${title}" alert using clinical guidelines and my latest vitals, and tell me what I should do next.`,
      };
    }
    return {
      why: "Heart rate fell below the typical resting band (60 BPM) across consecutive samples. This can be normal in trained athletes or reflect light fingertip contact.",
      suggestions: [
        "Hold your fingertip gently and steadily on the pulse sensor for 15 seconds to verify the reading.",
        "Note whether you take heart-rate-lowering medications (such as beta-blockers) or feel unusually tired.",
        "Consult a healthcare clinician promptly if you experience dizziness, confusion, or near-fainting.",
      ],
      chatPrompt: `Explain my "${title}" alert and when a low resting heart rate needs medical attention.`,
    };
  }

  if (lower.includes("skin") || lower.includes("ir temp") || lower.includes("fever")) {
    if (isHigh) {
      return {
        why: "Non-contact skin surface IR temperature rose above the elevated thermal threshold. This may reflect a fever, hot environment, or recent physical exertion.",
        suggestions: [
          "Verify core body temperature with a standard oral or tympanic clinical thermometer.",
          "Move to a cooler, ventilated space, wear light clothing, and hydrate with water or electrolytes.",
          "Seek medical evaluation if confirmed core fever exceeds 39 °C or persists with chills, rash, or stiff neck.",
        ],
        chatPrompt: `Explain my "${title}" alert and how to distinguish elevated skin surface temperature from a clinical fever.`,
      };
    }
    return {
      why: "Non-contact skin surface IR temperature dropped below the low threshold (29 °C). Peripheral skin cools quickly in air-conditioned rooms or if measured from too far away.",
      suggestions: [
        "Hold the IR sensor 2-4 cm from your forehead or inner wrist without clothing obstructing it.",
        "Warm your hands and check room temperature; cold extremities commonly read lower than core temperature.",
        "If you feel shivering, sluggish, or genuinely chilled, verify core temperature and warm up gradually.",
      ],
      chatPrompt: `Why did I get a "${title}" alert and how should I verify whether my temperature is safe?`,
    };
  }

  if (lower.includes("ambient") || lower.includes("room") || lower.includes("humidity")) {
    return {
      why: isLow
        ? "Indoor room temperature or humidity dropped below the comfortable baseline range, which can dry airways or cool peripheral skin."
        : "Indoor room temperature or humidity exceeded comfort limits, which can increase heart rate and thermal fatigue.",
      suggestions: [
        "Improve room ventilation, adjust air conditioning/heating, or move to a more comfortable space.",
        "Stay hydrated with water, especially if ambient temperature or humidity is elevated.",
        "Re-check your resting heart rate and skin temperature after 10-15 minutes in a cooler room.",
      ],
      chatPrompt: `How does my "${title}" room environment alert affect heart rate and body temperature?`,
    };
  }

  return {
    why: alert?.message || "A physiological reading crossed its configured safety threshold across consecutive samples.",
    suggestions: [
      "Sit calmly for 2-3 minutes and verify the measurement again to rule out motion or placement artifacts.",
      "Monitor for physical symptoms such as dizziness, chest discomfort, shortness of breath, or chills.",
      "Ask the NLP Chatbot for guideline-backed context or contact a clinician if symptoms persist.",
    ],
    chatPrompt: `Explain my "${title}" alert and recommend safe next steps.`,
  };
}

function updateSignalRing(pct, tone = "ok") {
  const circle = document.getElementById("signal-ring-circle");
  if (!circle) return;
  const circ = 163.4;
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  circle.style.strokeDashoffset = (circ - (clamped / 100) * circ).toFixed(1);
  circle.setAttribute("class", `ring-progress ${tone}`);
}

function renderObservation(obs, analytics = AppState.latestAnalytics, flashChips = false) {
  AppState.latestObservation = obs;
  const banner = document.getElementById("mode-banner");
  const pill = document.getElementById("obs-freshness-pill");
  const iotBadge = document.getElementById("badge-iot");
  const iotHeaderDot = document.getElementById("iotHeaderDot");
  const iotDot = document.getElementById("iotDot");
  const iotStatusText = document.getElementById("iotStatusText");
  const iotAgo = document.getElementById("iotAgo");

  const explain = buildPlainLanguageExplanations(obs, analytics);
  const elHrExp = document.getElementById("explain-hr");
  const elSkinExp = document.getElementById("explain-skin");
  const elAmbExp = document.getElementById("explain-ambient");
  const elSum = document.getElementById("obs-summary-text");
  const elNotes = document.getElementById("context-notes-list");

  if (elHrExp) elHrExp.textContent = explain.hr;
  if (elSkinExp) elSkinExp.textContent = explain.skin;
  if (elAmbExp) elAmbExp.textContent = explain.ambient;
  if (elSum) elSum.textContent = explain.summary;
  if (elNotes) {
    elNotes.innerHTML = explain.notes.map((n) => `<span class="sage-note-item">${escapeHTML(n)}</span>`).join("");
  }
  const elSugg = document.getElementById("wellness-suggestions-list");
  if (elSugg) {
    const tips = buildWellnessSuggestions(obs);
    elSugg.innerHTML = tips.map((t) => `<li>${escapeHTML(t)}</li>`).join("");
  }

  if (!obs) {
    document.getElementById("val-hr").textContent = "--";
    document.getElementById("val-skin-temp").textContent = "--";
    document.getElementById("val-amb-temp").textContent = "--";
    document.getElementById("val-amb-hum").textContent = "--";
    document.getElementById("val-quality-score").textContent = "--";
    document.getElementById("val-quality-label").textContent = "Waiting for Data";
    updateSignalRing(0, "warn");
    if (pill) {
      pill.textContent = "NO_DATA";
      pill.className = "panel-badge";
    }
    if (iotBadge) iotBadge.textContent = "ESP8266: Waiting";
    if (iotHeaderDot) iotHeaderDot.className = "badge-dot";
    if (iotDot) iotDot.className = "iot-dot";
    if (iotStatusText) iotStatusText.textContent = "Waiting for ESP8266 NodeMCU telemetry stream...";
    if (iotAgo) iotAgo.textContent = "--";
    return;
  }

  const isManual = obs.source_mode === "USER_ENTERED";
  const rawHrVal = obs.filtered_hr_bpm ?? obs.heart_rate_bpm;
  const rawSkinVal = obs.filtered_skin_temp_c ?? obs.skin_surface_temp_c;
  const rawAmbTemp = obs.ambient_temp_c;
  const rawAmbHum = obs.ambient_humidity_pct;

  // Preserve Last-Held valid reading per metric so values never drop to "--" on finger lift
  const cache = AppState.lastValidMetrics || (AppState.lastValidMetrics = {});
  const resolveMetric = (key, liveVal) => {
    if (liveVal !== null && liveVal !== undefined && !Number.isNaN(Number(liveVal)) && Number(liveVal) > 0) {
      cache[key] = { value: Number(liveVal), observedAt: obs.observed_at, isManual };
      return { value: Number(liveVal), held: false, observedAt: obs.observed_at };
    }
    if (cache[key] && cache[key].value !== null && cache[key].value !== undefined) {
      return { value: cache[key].value, held: true, observedAt: cache[key].observedAt };
    }
    return { value: null, held: false, observedAt: null };
  };

  const hrM = resolveMetric("hr", rawHrVal);
  const skinM = resolveMetric("skin", rawSkinVal);
  const ambTempM = resolveMetric("ambTemp", rawAmbTemp);
  const ambHumM = resolveMetric("ambHum", rawAmbHum);

  try {
    localStorage.setItem("health_monitor_last_readings", JSON.stringify(cache));
  } catch (_) { }

  const hrStr = formatNum(hrM.value, 0);
  const skinStr = formatNum(skinM.value, 1);
  const roomStr = formatNum(ambTempM.value, 1);
  const humStr = formatNum(ambHumM.value, 0);

  document.getElementById("val-hr").textContent = hrStr;
  document.getElementById("val-skin-temp").textContent = skinStr;
  document.getElementById("val-amb-temp").textContent = roomStr;
  document.getElementById("val-amb-hum").textContent = humStr;

  // Sync Live IoT Feed Bar chips
  const cHr = document.getElementById("iotChipHr");
  const cSkin = document.getElementById("iotChipSkin");
  const cRoom = document.getElementById("iotChipRoom");
  const cHum = document.getElementById("iotChipHum");
  if (cHr) cHr.textContent = hrStr;
  if (cSkin) cSkin.textContent = skinStr;
  if (cRoom) cRoom.textContent = roomStr;
  if (cHum) cHum.textContent = humStr;

  if (flashChips) {
    ["chipWrapHr", "chipWrapSkin", "chipWrapRoom", "chipWrapHum"].forEach(flashIotChip);
  }

  // Signal Quality Ring & Badges
  const q = Number(obs.signal_quality_score ?? 1);
  const qPct = isManual ? 100 : Math.round(q * 100);
  document.getElementById("val-quality-score").textContent = `${qPct}%`;
  document.getElementById("val-quality-label").textContent = isManual
    ? "Manual Health Entry"
    : q >= 0.9
      ? "All Sensors Active"
      : q >= 0.6
        ? "IR & Ambient Live"
        : q >= 0.3
          ? "Partial Sensor Signal"
          : "Waiting for Sensors";
  updateSignalRing(qPct, q >= 0.6 || isManual ? "ok" : q >= 0.3 ? "warn" : "crit");

  const qBadge = document.getElementById("hr-quality-badge");
  const flags = obs.quality_flags || [];
  const noFinger = flags.includes("no_finger_on_max30102") || flags.includes("no_finger_on_hw227");
  if (qBadge) {
    if (isManual) {
      qBadge.textContent = "MANUAL";
      qBadge.className = "pill pill-neutral";
    } else if (noFinger || hrM.held) {
      qBadge.textContent = hrM.value !== null ? "LAST HELD" : "PLACE FINGER";
      qBadge.className = "pill pill-caution";
    } else {
      qBadge.textContent = "LIVE PPG";
      qBadge.className = "pill pill-ok";
    }
  }

  const metaHr = document.getElementById("meta-hr");
  if (metaHr) {
    metaHr.textContent = isManual
      ? `Manual entry at ${formatTimeShort(obs.observed_at)}`
      : hrM.held
        ? `Held from ${formatTimeShort(hrM.observedAt)} (place finger for live HR)`
        : `Live HW-227 Optical Pulse`;
  }

  const freshness = obs.freshness || (isManual ? "USER_ENTERED" : "LIVE");
  const ageSec = obs.age_seconds;
  let ageLabel = "just now";
  if (ageSec !== null && ageSec !== undefined && Number.isFinite(Number(ageSec))) {
    const s = Math.max(0, Math.round(Number(ageSec)));
    if (s < 60) ageLabel = `${s}s ago`;
    else if (s < 3600) ageLabel = `${Math.floor(s / 60)}m ${s % 60}s ago`;
    else if (s < 86400) ageLabel = `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m ago`;
    else ageLabel = `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h ago`;
  }

  if (pill) {
    pill.textContent = isManual ? "MANUAL" : freshness;
    pill.className = `pill ${resolveFreshnessPillClass(freshness)}`;
  }

  const tsLbl = document.getElementById("obs-timestamp-label");
  if (tsLbl) {
    tsLbl.textContent = `${isManual ? "Source: User Entry" : `Node: ${obs.device_id}`} · Updated ${formatTimeShort(obs.observed_at)}`;
  }

  const isLive = freshness === "LIVE" || freshness === "RECENT";
  if (iotBadge) {
    iotBadge.textContent = isManual ? "Input: Manual" : `ESP8266: ${freshness}`;
  }
  if (iotHeaderDot) {
    iotHeaderDot.className = `badge-dot ${isLive ? "online" : freshness === "OFFLINE" ? "offline" : ""}`;
  }
  if (iotDot) {
    iotDot.className = `iot-dot ${isLive ? "live" : "stale"}`;
  }
  if (iotStatusText) {
    iotStatusText.textContent = isManual
      ? `Showing user-logged health reading (${formatTimeShort(obs.observed_at)})`
      : isLive
        ? `ESP8266 NodeMCU streaming live (${obs.device_id})`
        : `ESP8266 stream ${freshness.toLowerCase()} - holding last valid readings`;
  }
  if (iotAgo) iotAgo.textContent = ageLabel;

  if (banner) {
    if (isLive) {
      banner.className = "mode-banner hidden";
    } else if (isManual) {
      banner.className = "mode-banner banner-info";
      banner.textContent = "Manual health reading active. Live ESP8266 packets will automatically take over when streamed.";
    } else {
      banner.className = "mode-banner banner-warn";
      banner.textContent = `ESP8266 last seen ${ageLabel}. Displaying held readings until next packet arrives.`;
    }
  }
}

function renderAnalytics(data) {
  AppState.latestAnalytics = data;
  const grid = document.getElementById("analytics-grid");
  const fill = document.getElementById("completeness-fill");
  if (fill) fill.style.width = `${Math.min(100, Math.max(0, Number(data?.completeness_pct || 0)))}%`;
  if (!grid) return;

  const m = data?.metrics || {};
  const formatMetric = (k, unit, digits = 1) => {
    const item = m[k];
    if (!item || item.mean === null || item.mean === undefined) return { val: "--", sub: "No samples in window" };
    const slope = item.slope_per_sample;
    const slopeTxt = slope === null || slope === undefined ? "" : ` · slope ${slope >= 0 ? "+" : ""}${slope}`;
    return {
      val: `${Number(item.mean).toFixed(digits)} ${unit}`,
      sub: `min ${item.min} / max ${item.max}${slopeTxt}`,
    };
  };

  const cards = [
    [
      "Window Samples",
      {
        val: `${data?.sample_count ?? 0}`,
        sub: `${data?.completeness_pct ?? 0}% completeness (${data?.window || AppState.window})`,
      },
    ],
    ["Mean Heart Rate", formatMetric("filtered_hr_bpm", "BPM", 0)],
    ["Mean Skin IR", formatMetric("filtered_skin_temp_c", "°C", 1)],
    ["Mean Room Temp", formatMetric("ambient_temp_c", "°C", 1)],
    ["Mean Humidity", formatMetric("ambient_humidity_pct", "% RH", 0)],
  ];

  grid.innerHTML = cards
    .map(
      ([label, info]) => `
      <div class="derived-stat">
        <span>${escapeHTML(label)}</span>
        <strong>${escapeHTML(info.val)}</strong>
        <small>${escapeHTML(info.sub)}</small>
      </div>`
    )
    .join("");
}

function buildGapAwareSeries(rows) {
  const out = [];
  for (let i = 0; i < rows.length; i++) {
    if (i > 0) {
      const prevT = new Date(rows[i - 1].observed_at).getTime();
      const curT = new Date(rows[i].observed_at).getTime();
      if (Number.isFinite(prevT) && Number.isFinite(curT) && (curT - prevT) / 1000 > 180) {
        out.push({
          label: "gap",
          filtered_hr_bpm: null,
          filtered_spo2_pct: null,
          filtered_skin_temp_c: null,
          ambient_temp_c: null,
          ambient_humidity_pct: null,
        });
      }
    }
    const r = rows[i];
    out.push({
      label: formatTimeShort(r.observed_at),
      filtered_hr_bpm: r.filtered_hr_bpm ?? r.heart_rate_bpm ?? null,
      filtered_spo2_pct: r.filtered_spo2_pct ?? r.spo2_pct ?? null,
      filtered_skin_temp_c: r.filtered_skin_temp_c ?? r.skin_surface_temp_c ?? null,
      ambient_temp_c: r.ambient_temp_c ?? null,
      ambient_humidity_pct: r.ambient_humidity_pct ?? null,
    });
  }
  return out;
}

function renderHistoryChart(rows) {
  const canvas = document.getElementById("vitals-chart");
  const emptyOverlay = document.getElementById("vitals-chart-empty");
  const caption = document.getElementById("chart-source-caption");
  if (!canvas || typeof Chart === "undefined") return;

  const hasRows = Array.isArray(rows) && rows.length > 0;
  if (emptyOverlay) emptyOverlay.classList.toggle("hidden", hasRows);
  if (caption) {
    caption.textContent = `${rows.length} reading(s) in ${AppState.window} window · Disconnected intervals shown as breaks`;
  }

  const p = getThemeChartPalette();
  const seriesRows = buildGapAwareSeries(rows || []);
  const labels = seriesRows.map((r) => (r.label === "gap" ? "--" : r.label));

  let datasets;
  let scales;
  if (AppState.chartSeries === "thermal") {
    datasets = [
      {
        label: "Skin IR (°C)",
        data: seriesRows.map((r) => r.filtered_skin_temp_c),
        borderColor: p.skin,
        backgroundColor: p.skin,
        tension: 0.3,
        spanGaps: false,
        yAxisID: "y",
        pointRadius: 2.5,
      },
      {
        label: "Room Temp (°C)",
        data: seriesRows.map((r) => r.ambient_temp_c),
        borderColor: p.amb,
        backgroundColor: p.amb,
        borderDash: [4, 4],
        tension: 0.3,
        spanGaps: false,
        yAxisID: "y",
        pointRadius: 2.5,
      },
      {
        label: "Humidity (% RH)",
        data: seriesRows.map((r) => r.ambient_humidity_pct),
        borderColor: p.hum,
        backgroundColor: p.hum,
        tension: 0.3,
        spanGaps: false,
        yAxisID: "y1",
        pointRadius: 2.5,
      },
    ];
    scales = {
      x: { ticks: { color: p.tick, maxTicksLimit: 8 }, grid: { color: p.grid } },
      y: {
        type: "linear",
        position: "left",
        title: { display: true, text: "°C", color: p.tick },
        ticks: { color: p.tick },
        grid: { color: p.grid },
      },
      y1: {
        type: "linear",
        position: "right",
        min: 0,
        max: 100,
        title: { display: true, text: "% RH", color: p.tick },
        ticks: { color: p.tick },
        grid: { drawOnChartArea: false },
      },
    };
  } else {
    datasets = [
      {
        label: "Heart Rate (BPM)",
        data: seriesRows.map((r) => r.filtered_hr_bpm),
        borderColor: p.hr,
        backgroundColor: p.hr,
        tension: 0.3,
        spanGaps: false,
        yAxisID: "y",
        pointRadius: 2.5,
      },
    ];
    scales = {
      x: { ticks: { color: p.tick, maxTicksLimit: 8 }, grid: { color: p.grid } },
      y: {
        type: "linear",
        position: "left",
        suggestedMin: 50,
        suggestedMax: 135,
        title: { display: true, text: "BPM", color: p.tick },
        ticks: { color: p.tick },
        grid: { color: p.grid },
      },
    };
  }

  if (AppState.vitalsChart) {
    AppState.vitalsChart.data.labels = labels;
    AppState.vitalsChart.data.datasets = datasets;
    AppState.vitalsChart.options.scales = scales;
    AppState.vitalsChart.update();
    refreshChartsForTheme();
    return;
  }

  AppState.vitalsChart = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "bottom", labels: { color: p.legend, usePointStyle: true, boxWidth: 8 } },
        tooltip: {
          backgroundColor: p.tooltipBg,
          titleColor: p.legend,
          bodyColor: p.tick,
          borderColor: p.tooltipBorder,
          borderWidth: 1,
        },
      },
      scales,
    },
  });
}

function renderRecentObservationsList(rows) {
  const list = document.getElementById("recent-obs-list");
  if (!list) return;
  if (!rows || !rows.length) {
    list.innerHTML = `<div class="record-row"><span class="muted-sm">No observations recorded in the ${escapeHTML(AppState.window)} window.</span></div>`;
    return;
  }

  const latestRows = [...rows].reverse().slice(0, 8);
  list.innerHTML = latestRows
    .map((r) => {
      const isManual = r.source_mode === "USER_ENTERED";
      const srcTag = isManual
        ? `<span class="pill pill-neutral">MANUAL</span>`
        : `<span class="pill pill-ok">ESP8266</span>`;
      return `
        <div class="record-row">
          <div class="record-row-head">
            <strong>${escapeHTML(formatTimeShort(r.observed_at))} · ${escapeHTML(r.device_id)}</strong>
            ${srcTag}
          </div>
          <span class="muted-sm">${escapeHTML(sanitizeSummaryText(r.observation_summary) || "Telemetry logged")}</span>
        </div>`;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// Integrated Health Alerts & Threshold Rules (Physiological Only)
// ---------------------------------------------------------------------------
function validateThresholdValues(vals) {
  const fields = [
    ["Low Critical", vals.low_critical],
    ["Low Warning", vals.low_warning],
    ["High Warning", vals.high_warning],
    ["High Critical", vals.high_critical],
  ];
  const present = fields.filter(([, v]) => v !== null && v !== undefined && !Number.isNaN(Number(v)));
  for (let i = 0; i < present.length - 1; i++) {
    const [nameA, valA] = present[i];
    const [nameB, valB] = present[i + 1];
    if (Number(valA) > Number(valB)) {
      return `Invalid ordering: ${nameA} (${valA}) cannot exceed ${nameB} (${valB}).`;
    }
  }
  const hyst = Number(vals.hysteresis_count);
  if (!Number.isInteger(hyst) || hyst < 1 || hyst > 20) {
    return "Hysteresis count must be a whole number between 1 and 20.";
  }
  return null;
}

async function loadAlertsAndThresholds() {
  try {
    const [allAlertsRes, threshRes] = await Promise.all([
      apiFetch("/api/v1/alerts?limit=60&unacknowledged_only=false"),
      apiFetch("/api/v1/alerts/thresholds"),
    ]);

    // Filter out hardware/wiring DEVICE_WARNING items and SpO2 legacy items
    const healthAlerts = (allAlertsRes.alerts || []).filter((a) => {
      const cat = String(a.alert_category || "").toUpperCase();
      const key = String(a.metric_name || a.title || "").toLowerCase();
      return cat !== "DEVICE_WARNING" && !key.includes("spo2");
    });

    AppState.latestAlerts = healthAlerts;
    const activeCount = healthAlerts.filter((a) => !a.acknowledged).length;

    const summaryPill = document.getElementById("overview-alert-summary");
    if (summaryPill) {
      summaryPill.textContent = `${activeCount} active alert${activeCount === 1 ? "" : "s"}`;
      summaryPill.className = `pill ${activeCount > 0 ? "pill-caution" : "pill-ok"}`;
    }
    const chipAlerts = document.getElementById("iotChipAlerts");
    if (chipAlerts) chipAlerts.textContent = String(activeCount);

    const visibleAlerts =
      AppState.alertFilter === "unack" ? healthAlerts.filter((a) => !a.acknowledged) : healthAlerts;

    const alertsList = document.getElementById("alerts-list");
    if (alertsList) {
      if (!visibleAlerts.length) {
        alertsList.innerHTML = `
          <div class="alert-all-clear">
            <span>All Clear - No active physiological threshold alerts require attention.</span>
          </div>`;
      } else {
        alertsList.innerHTML = visibleAlerts
          .slice(0, 8)
          .map((a) => {
            const isCrit = a.severity === "CRITICAL";
            const sevCls = isCrit ? "pill-crit" : "pill-caution";
            const cardTone = isCrit ? "crit" : "warn";
            const guidance = buildExplainableAlertGuidance(a);
            const actionHtml = a.acknowledged
              ? `<span class="pill pill-ok">Acknowledged</span>`
              : `<button type="button" class="btn btn-xs btn-surface" data-ack-id="${a.id}">Acknowledge</button>`;
            return `
              <div class="alert-card-item ${cardTone}">
                <div class="record-row-head">
                  <strong>${escapeHTML(a.title)}</strong>
                  <span class="pill ${sevCls}">${escapeHTML(a.severity)}</span>
                </div>
                <p class="alert-explain-why"><strong>Why it triggered:</strong> ${escapeHTML(guidance.why)}</p>
                <div class="alert-suggestions-block">
                  <span class="alert-suggestions-title">Suggested Actions</span>
                  <ul class="alert-suggestions-list">
                    ${guidance.suggestions.map((s) => `<li>${escapeHTML(s)}</li>`).join("")}
                  </ul>
                </div>
                <div class="record-row-head">
                  <span class="muted-sm">${escapeHTML(formatTimeShort(a.created_at))}</span>
                  <div class="alert-card-actions">
                    <button type="button" class="btn btn-xs btn-accent-soft" data-ask-alert="${escapeHTML(guidance.chatPrompt)}">Ask Chatbot &rarr;</button>
                    ${actionHtml}
                  </div>
                </div>
              </div>`;
          })
          .join("");

        alertsList.querySelectorAll("[data-ask-alert]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const prompt = btn.dataset.askAlert;
            switchView("assistant");
            if (prompt) sendStreamingChat(prompt);
          });
        });

        alertsList.querySelectorAll("[data-ack-id]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            btn.disabled = true;
            try {
              await apiFetch(`/api/v1/alerts/${btn.dataset.ackId}/acknowledge`, { method: "POST" });
              showToast("Health alert acknowledged.", "success", 2000);
              loadAlertsAndThresholds();
            } catch (err) {
              btn.disabled = false;
              showToast(`Failed to acknowledge: ${err.message}`, "error");
            }
          });
        });
      }
    }

    // Populate Thresholds Modal Table (excluding SpO2)
    const tbody = document.getElementById("thresholds-tbody");
    if (tbody) {
      const thresholds = (threshRes.thresholds || []).filter(
        (t) => !String(t.metric_key || "").toLowerCase().includes("spo2")
      );
      tbody.innerHTML = thresholds
        .map(
          (t) => `
          <tr>
            <th>${escapeHTML(t.display_name)} (${escapeHTML(t.unit)})</th>
            <td>${t.low_warning ?? "--"} / ${t.low_critical ?? "--"}</td>
            <td>${t.high_warning ?? "--"} / ${t.high_critical ?? "--"}</td>
            <td>${t.hysteresis_count}x · ${t.enabled ? "On" : "Off"}</td>
            <td><button type="button" class="btn btn-xs btn-surface" data-edit-thresh='${escapeHTML(JSON.stringify(t))}'>Edit</button></td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("[data-edit-thresh]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const t = JSON.parse(btn.dataset.editThresh);
          document.getElementById("thresh-metric-key").value = t.metric_key;
          document.getElementById("thresh-metric-label").textContent = `${t.display_name} (${t.unit})`;
          document.getElementById("thresh-low-warn").value = t.low_warning ?? "";
          document.getElementById("thresh-low-crit").value = t.low_critical ?? "";
          document.getElementById("thresh-high-warn").value = t.high_warning ?? "";
          document.getElementById("thresh-high-crit").value = t.high_critical ?? "";
          document.getElementById("thresh-hyst").value = t.hysteresis_count ?? 2;
          const enabledEl = document.getElementById("thresh-enabled");
          if (enabledEl) enabledEl.checked = t.enabled !== false;
          const errEl = document.getElementById("thresh-form-error");
          if (errEl) {
            errEl.textContent = "";
            errEl.classList.add("hidden");
          }
          document.getElementById("thresh-form")?.classList.remove("hidden");
        });
      });
    }
  } catch (err) {
    console.error("Failed loading alerts:", err);
  }
}

async function refreshOverview() {
  try {
    const [latestRes, histRes, analyticsRes] = await Promise.all([
      apiFetch("/api/v1/iot/latest"),
      apiFetch(`/api/v1/iot/history?window=${AppState.window}`),
      apiFetch(`/api/v1/iot/analytics?window=${AppState.window}`),
    ]);
    AppState.latestAnalytics = analyticsRes;
    renderAnalytics(analyticsRes);
    renderObservation(latestRes.observation, analyticsRes, false);
    renderHistoryChart(histRes.observations || []);
    renderRecentObservationsList(histRes.observations || []);
    loadAlertsAndThresholds();
  } catch (err) {
    console.error("Overview refresh failed:", err);
  }
}

function initLiveWebSocket() {
  if (typeof window === "undefined" || typeof WebSocket === "undefined") return;
  const isHttp = window.location.protocol === "http:" || window.location.protocol === "https:";
  const proto = window.location.protocol === "http:" ? "ws:" : "wss:";
  const host =
    isHttp && window.location.host
      ? window.location.host
      : "aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net";
  try {
    const ws = new WebSocket(`${proto}//${host}/api/v1/iot/live-ws`);
    AppState.ws = ws;
    ws.onopen = () => {
      AppState.wsConnectedBefore = true;
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.event === "TELEMETRY_UPDATE" || msg.event === "INITIAL_STATE") {
          if (msg.data) {
            renderObservation(msg.data, AppState.latestAnalytics, msg.event === "TELEMETRY_UPDATE");
          }
          if (msg.event === "TELEMETRY_UPDATE" && AppState.activeView === "overview") {
            refreshOverview();
          }
        } else if (msg.event === "ALERT_TRIGGERED") {
          const list = (Array.isArray(msg.data) ? msg.data : [msg.data]).filter(
            (a) => String(a?.alert_category || "").toUpperCase() !== "DEVICE_WARNING"
          );
          if (list[0]?.title) {
            showToast(`Health Alert: ${list[0].title}`, "warning", 4500);
          }
          loadAlertsAndThresholds();
        }
      } catch (_) { }
    };
    ws.onclose = () => {
      setTimeout(initLiveWebSocket, 4000);
    };
  } catch (_) { }
}

// ---------------------------------------------------------------------------
// OneeLpuAgent Zero-Delay Live Sentence-Streaming Voice & Chatbot
// ---------------------------------------------------------------------------
function setVoiceUIState(state) {
  AppState.voiceState = VOICE_STATE_META[state] ? state : "idle";
  const pill = document.getElementById("voice-state-pill");
  if (!pill) return;
  const meta = VOICE_STATE_META[AppState.voiceState];
  pill.textContent = meta.label;
  pill.className = `pill ${meta.pillClass}`;
}

function showFloatingVoiceBar(visible, text = "", showCancel = false) {
  const bar = document.getElementById("floating-voice-bar");
  const txt = document.getElementById("voice-status");
  const cancelBtn = document.getElementById("btn-cancel-voice");
  if (!bar) return;
  bar.classList.toggle("active", Boolean(visible));
  if (txt && text) txt.textContent = text;
  if (cancelBtn) cancelBtn.classList.toggle("hidden", !showCancel);
}

function updateMicButtonUI() {
  const micBtn = document.getElementById("btn-record-voice");
  if (!micBtn) return;
  micBtn.classList.toggle("listening", AppState.isRecording);
  micBtn.classList.toggle("speaking", AppState.isSpeaking && !AppState.isRecording);
  micBtn.setAttribute(
    "aria-label",
    AppState.isRecording
      ? "Stop voice recording"
      : AppState.isSpeaking
        ? "Interrupt voice playback and speak"
        : "Voice input"
  );
}

function getSharedAudioCtx() {
  if (!AppState.audioCtx && typeof window !== "undefined") {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) AppState.audioCtx = new AudioCtx();
  }
  return AppState.audioCtx;
}

async function unlockAudioContext() {
  const ctx = getSharedAudioCtx();
  if (ctx && ctx.state === "suspended") {
    try {
      await ctx.resume();
    } catch (_) { }
  }
  AppState.audioUnlocked = true;
  document.getElementById("btn-unlock-audio")?.classList.add("hidden");
  if (AppState.pendingAutoplayMsgId) {
    const msgId = AppState.pendingAutoplayMsgId;
    AppState.pendingAutoplayMsgId = null;
    speakAssistantMessage(msgId);
  }
}

/**
 * StreamingVoiceSentencePacer (Modeled directly after OneeLpuAgent):
 * Emits the VERY FIRST sentence as soon as >=14 chars end at punctuation/newline
 * so Fish Audio starts speaking while the LLM is still streaming Sentence 2+!
 */
class StreamingVoiceSentencePacer {
  constructor({ executionId, onSentence, firstSentenceMinLength = 14, minSentenceLength = 26 }) {
    this.executionId = executionId;
    this.onSentence = onSentence;
    this.firstMinLength = firstSentenceMinLength;
    this.minLength = minSentenceLength;
    this.buffer = "";
    this.accumulated = "";
    this.isFinished = false;
    this.isCancelled = false;
    this.emittedCount = 0;
  }

  push(token) {
    if (this.isCancelled || this.isFinished || !token) return;
    this.buffer += token;
    this._process(false);
  }

  finish() {
    if (this.isCancelled || this.isFinished) return;
    this.isFinished = true;
    this._process(true);
  }

  cancel() {
    this.isCancelled = true;
    this.buffer = "";
    this.accumulated = "";
  }

  getEmittedCount() {
    return this.emittedCount;
  }

  _process(isFinalFlush) {
    if (this.isCancelled) return;
    // Split on sentence enders (. ! ?), colons followed by newline, or paragraph breaks
    const sentenceRegex = /([^\n.!?]+[.!?]+(?:\s+|$)|[^\n]+(?:\n\n|\n))/g;
    let match;
    let lastIndex = 0;

    while ((match = sentenceRegex.exec(this.buffer)) !== null) {
      const rawChunk = match[0];
      lastIndex = match.index + rawChunk.length;
      const cleaned = cleanMarkdownForSpeech(rawChunk);
      if (!cleaned) continue;

      this.accumulated = this.accumulated ? `${this.accumulated} ${cleaned}` : cleaned;
      const targetMin = this.emittedCount === 0 ? this.firstMinLength : this.minLength;
      if (this.accumulated.length >= targetMin) {
        const toEmit = this.accumulated;
        this.accumulated = "";
        this.emittedCount += 1;
        this.onSentence(toEmit, false);
      }
    }

    if (lastIndex > 0) {
      this.buffer = this.buffer.slice(lastIndex);
    }

    if (isFinalFlush) {
      const rem = cleanMarkdownForSpeech(this.buffer);
      this.buffer = "";
      let finalChunk = this.accumulated;
      this.accumulated = "";
      if (rem) finalChunk = finalChunk ? `${finalChunk} ${rem}` : rem;
      if (finalChunk && finalChunk.trim().length > 2) {
        this.emittedCount += 1;
        this.onSentence(finalChunk.trim(), true);
      }
    }
  }
}

/**
 * StreamingTTSQueue:
 * Immediately dispatches parallel HTTP POSTs to /api/v1/voice/synthesize
 * as each sentence arrives, playing Sentence 1 immediately and chaining
 * already-prefetched Sentence 2..N blobs back-to-back with zero gap!
 */
class StreamingTTSQueue {
  constructor({ msgId, provider = "fish_audio", fallbackEnabled = true, language = "en" }) {
    this.msgId = msgId;
    this.provider = normalizeTtsProvider(provider);
    this.fallbackEnabled = fallbackEnabled;
    this.language = language;
    this.cancelled = false;
    this.queue = [];
    this.isPlaying = false;
    this.currentAudio = null;
    this.abortController = new AbortController();
    this.maxSentences = 9;
    this.enqueuedCount = 0;
  }

  enqueue(sentence) {
    if (this.cancelled || !sentence || this.enqueuedCount >= this.maxSentences) return;
    if (AppState.activeView !== "assistant") {
      this.cancel();
      return;
    }
    const trimmed = sentence.trim();
    if (trimmed.length < 3) return;
    this.enqueuedCount += 1;

    if (!this.isPlaying && this.enqueuedCount === 1) {
      setVoiceUIState("generating_speech");
    }

    const reqBody = {
      text: trimmed.slice(0, 550),
      provider: this.provider,
      voice: AppState.ttsVoice || "troy",
      language: this.language === "auto" ? "en" : this.language,
      exact_text: true,
      fallback_enabled: this.fallbackEnabled,
    };
    if (this.provider === "fish_audio" && AppState.fishReferenceId) {
      reqBody.reference_id = AppState.fishReferenceId;
    }

    const fetchPromise = fetch(`${API_BASE}/api/v1/voice/synthesize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
      signal: this.abortController.signal,
    })
      .then(async (resp) => {
        if (!resp.ok) return null;
        const blob = await resp.blob();
        if (!blob || blob.size < 64) return null;
        return URL.createObjectURL(blob);
      })
      .catch(() => null);

    this.queue.push({ text: trimmed, fetchPromise });
    if (!this.isPlaying) {
      this._drain();
    }
  }

  async _drain() {
    if (this.isPlaying || this.cancelled) return;
    if (AppState.activeView !== "assistant") {
      this.cancel();
      return;
    }
    if (typeof window.OneeCompanion?.stopSpeaking === "function") {
      window.OneeCompanion.stopSpeaking();
    }
    this.isPlaying = true;
    AppState.activeAudioMsgId = this.msgId;

    while (this.queue.length > 0 && !this.cancelled) {
      if (AppState.activeView !== "assistant") {
        this.cancel();
        break;
      }
      const item = this.queue.shift();
      const blobUrl = await item.fetchPromise;
      if (this.cancelled || !blobUrl) {
        if (blobUrl) URL.revokeObjectURL(blobUrl);
        continue;
      }

      const playedOk = await new Promise((resolve) => {
        if (this.cancelled) {
          URL.revokeObjectURL(blobUrl);
          resolve(false);
          return;
        }
        const audio = new Audio(blobUrl);
        this.currentAudio = audio;
        AppState.activeAudio = audio;
        AppState.isSpeaking = true;
        setVoiceUIState("playing_audio");
        updateMicButtonUI();
        showFloatingVoiceBar(true, "Speaking live... (click mic to interrupt)", false);
        syncSpeakerButtonsDOM();

        const cleanup = (ok) => {
          URL.revokeObjectURL(blobUrl);
          if (this.currentAudio === audio) this.currentAudio = null;
          if (AppState.activeAudio === audio) AppState.activeAudio = null;
          resolve(ok);
        };
        audio.onended = () => cleanup(true);
        audio.onerror = () => cleanup(false);
        audio.play().catch((err) => {
          if (err?.name === "NotAllowedError") {
            AppState.pendingAutoplayMsgId = this.msgId;
            setVoiceUIState("playback_blocked");
            document.getElementById("btn-unlock-audio")?.classList.remove("hidden");
          }
          cleanup(false);
        });
      });

      if (!playedOk && AppState.voiceState === "playback_blocked") {
        this.cancel();
        break;
      }
    }

    this.isPlaying = false;
    if (!this.cancelled && AppState.activeVoiceStreamQueue === this) {
      AppState.activeVoiceStreamQueue = null;
      AppState.isSpeaking = false;
      AppState.activeAudioMsgId = null;
      showFloatingVoiceBar(false);
      if (!AppState.isStreaming && !AppState.isRecording && AppState.voiceState !== "playback_blocked") {
        setVoiceUIState("idle");
      }
      updateMicButtonUI();
      syncSpeakerButtonsDOM();
    }
  }

  cancel() {
    this.cancelled = true;
    this.queue.forEach((q) => {
      q.fetchPromise?.then((u) => u && URL.revokeObjectURL(u)).catch(() => { });
    });
    this.queue = [];
    try {
      this.abortController.abort();
    } catch (_) { }
    if (this.currentAudio) {
      try {
        this.currentAudio.pause();
        this.currentAudio.currentTime = 0;
      } catch (_) { }
      this.currentAudio = null;
    }
  }
}

function stopActiveTTS() {
  AppState.ttsRequestSeq += 1;
  if (AppState.activeVoiceStreamQueue) {
    AppState.activeVoiceStreamQueue.cancel();
    AppState.activeVoiceStreamQueue = null;
  }
  if (AppState.ttsAbort) {
    try {
      AppState.ttsAbort.abort();
    } catch (_) { }
    AppState.ttsAbort = null;
  }
  if (AppState.activeAudio) {
    try {
      AppState.activeAudio.pause();
      AppState.activeAudio.currentTime = 0;
    } catch (_) { }
    AppState.activeAudio = null;
  }
  AppState.isSpeaking = false;
  AppState.activeAudioMsgId = null;
  updateMicButtonUI();
  syncSpeakerButtonsDOM();
  if (!AppState.isRecording) {
    showFloatingVoiceBar(false);
    if (AppState.voiceState === "playing_audio" || AppState.voiceState === "generating_speech") {
      setVoiceUIState("idle");
    }
  }
}

if (typeof window !== "undefined") {
  window.stopActiveTTS = stopActiveTTS;
  window.getActiveViewName = () => AppState.activeView;
}

async function speakAssistantMessage(msgId) {
  if (AppState.activeView !== "assistant") return;
  if (typeof window.OneeCompanion?.stopSpeaking === "function") {
    window.OneeCompanion.stopSpeaking();
  }
  const msg = AppState.messages.find((m) => m.id === msgId);
  if (!msg) return;

  // Toggle off if already speaking this exact message
  if (AppState.isSpeaking && AppState.activeAudioMsgId === msgId) {
    stopActiveTTS();
    return;
  }

  stopActiveTTS();
  await unlockAudioContext();

  const summaryPayload = resolveSpeechPayload(msg);
  const fullSpoken = summaryPayload ? summaryPayload.text : cleanMarkdownForSpeech(msg.content || "");
  if (!fullSpoken) return;

  const queue = new StreamingTTSQueue({
    msgId: msg.id,
    provider: AppState.ttsProvider || "fish_audio",
    fallbackEnabled: true,
    language: "en",
  });
  AppState.activeVoiceStreamQueue = queue;

  const pacer = new StreamingVoiceSentencePacer({
    executionId: msg.id,
    firstSentenceMinLength: 14,
    minSentenceLength: 28,
    onSentence: (s) => queue.enqueue(s),
  });
  pacer.push(fullSpoken);
  pacer.finish();
}

function syncSpeakerButtonsDOM() {
  if (typeof document === "undefined") return;
  document.querySelectorAll("[data-speak-msg]").forEach((btn) => {
    const id = btn.dataset.speakMsg;
    const active = AppState.isSpeaking && AppState.activeAudioMsgId === id;
    btn.classList.toggle("active", active);
    btn.innerHTML = active ? `${iconSVG("stop", 13)} Stop` : `${iconSVG("speaker", 13)} Speak`;
  });
}

// ---------------------------------------------------------------------------
// OneeLpuAgent Chat Rendering, History Drawer & Streaming Orchestration
// ---------------------------------------------------------------------------
function isNearBottom(el, threshold = 72) {
  if (!el) return true;
  return el.scrollHeight - el.scrollTop - el.clientHeight <= threshold;
}

function updateJumpBottomButton() {
  const btn = document.getElementById("btn-chat-jump-bottom");
  if (!btn) return;
  btn.classList.toggle("hidden", !(AppState.userScrolledUp && AppState.messages.length > 0));
}

function scrollChatToBottom(force = false) {
  const feed = document.getElementById("chat-messages");
  if (!feed) return;
  if (force) AppState.userScrolledUp = false;
  if (!AppState.userScrolledUp || force) {
    feed.scrollTop = feed.scrollHeight;
  }
  updateJumpBottomButton();
}

function setThinkingBar(visible, customText = null) {
  const bar = document.getElementById("chat-thinking-bar");
  const phrase = document.getElementById("thinking-phrase");
  if (!bar) return;
  if (visible) {
    bar.classList.remove("hidden");
    if (customText && phrase) phrase.textContent = customText;
    if (!AppState.thinkingTimer) {
      let idx = 0;
      AppState.thinkingTimer = setInterval(() => {
        idx = (idx + 1) % THINKING_PHRASES.length;
        if (phrase) phrase.textContent = THINKING_PHRASES[idx];
      }, 2300);
    }
    scrollChatToBottom(false);
  } else {
    bar.classList.add("hidden");
    if (AppState.thinkingTimer) {
      clearInterval(AppState.thinkingTimer);
      AppState.thinkingTimer = null;
    }
  }
}

function buildMessagePartsHTML(m) {
  if (m.role === "user") {
    return `<div class="msg-bubble">${escapeHTML(m.content || "").replace(/\n/g, "<br/>")}</div>`;
  }

  const stepsHtml =
    m.tool_calls && m.tool_calls.length
      ? `<div class="tool-steps-strip">
          ${m.tool_calls
        .filter((tc) => tc.tool !== "get_device_diagnostics")
        .map(
          (tc) =>
            `<span class="tool-step-chip">${escapeHTML(TOOL_LABELS[tc.tool] || tc.tool)}</span>`
        )
        .join("")}
        </div>`
      : "";

  const bodyHtml = m.isStreaming
    ? `<div class="md-body">${renderStreamingMarkdownSafe(m.content || "...")}</div>`
    : `<div class="md-body">${renderMarkdown(m.content || "")}</div>`;

  const citesHtml =
    !m.isStreaming && m.citations && m.citations.length
      ? `<details class="citations-drawer">
          <summary>${m.citations.length} Clinical Guideline Citation${m.citations.length === 1 ? "" : "s"}</summary>
          ${m.citations
        .map(
          (c) => `
              <div class="citation-card" data-cite-marker="${escapeHTML(c.marker)}">
                <strong>[${escapeHTML(c.marker)}] ${escapeHTML(c.title)} · ${escapeHTML(c.section_path)} (pp.${c.page_start}-${c.page_end})</strong>
                <div class="citation-excerpt">${escapeHTML(c.excerpt)}</div>
              </div>`
        )
        .join("")}
        </details>`
      : "";

  const isPlayingThis = AppState.isSpeaking && AppState.activeAudioMsgId === m.id;
  const metaTxt = m.latency_ms
    ? `${(m.latency_ms / 1000).toFixed(1)}s`
    : m.isStreaming
      ? "Streaming..."
      : "Health Assistant";

  const footerHtml = !m.isStreaming
    ? `<div class="msg-footer">
        <span>${escapeHTML(metaTxt)}</span>
        <div class="msg-actions">
          ${!m.isError
      ? `<button type="button" class="msg-action-btn ${isPlayingThis ? "active" : ""}" data-speak-msg="${escapeHTML(m.id)}">
                  ${isPlayingThis ? `${iconSVG("stop", 13)} Stop` : `${iconSVG("speaker", 13)} Speak`}
                </button>`
      : ""
    }
          <button type="button" class="msg-action-btn" data-copy-msg="${escapeHTML(m.id)}">${iconSVG("copy", 13)} Copy</button>
          <button type="button" class="msg-action-btn" data-regen-msg="${escapeHTML(m.id)}">${iconSVG("retry", 13)} Retry</button>
        </div>
      </div>`
    : `<div class="msg-footer"><span>${escapeHTML(metaTxt)}</span></div>`;

  const bubbleClass = m.isError ? "msg-bubble error-bubble" : "msg-bubble";
  return `<div class="${bubbleClass}">${stepsHtml}${bodyHtml}${citesHtml}${footerHtml}</div>`;
}

function buildMessageHTML(m) {
  const roleCls = m.role === "user" ? "user" : "assistant";
  const avatarHtml =
    m.role === "assistant"
      ? `<div class="msg-avatar" aria-hidden="true">${iconSVG("bot", 14)}</div>`
      : "";
  return `
    <div class="msg-row ${roleCls}" data-msg-id="${escapeHTML(m.id)}">
      ${avatarHtml}
      ${buildMessagePartsHTML(m)}
    </div>`;
}

function bindMessageActions(root) {
  root.querySelectorAll("[data-speak-msg]").forEach((btn) => {
    btn.addEventListener("click", () => speakAssistantMessage(btn.dataset.speakMsg));
  });

  root.querySelectorAll("[data-copy-msg]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const m = AppState.messages.find((x) => x.id === btn.dataset.copyMsg);
      if (!m) return;
      try {
        await navigator.clipboard.writeText(m.content || "");
        btn.innerHTML = `${iconSVG("check", 13)} Copied`;
        setTimeout(() => {
          btn.innerHTML = `${iconSVG("copy", 13)} Copy`;
        }, 1500);
      } catch (_) { }
    });
  });

  root.querySelectorAll("[data-regen-msg]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = AppState.messages.findIndex((x) => x.id === btn.dataset.regenMsg);
      for (let i = idx - 1; i >= 0; i--) {
        if (AppState.messages[i]?.role === "user") {
          sendStreamingChat(AppState.messages[i].content);
          break;
        }
      }
    });
  });

  root.querySelectorAll("[data-cite-jump]").forEach((badge) => {
    badge.addEventListener("click", () => {
      const marker = badge.dataset.citeJump;
      const bubble = badge.closest(".msg-bubble");
      const drawer = bubble?.querySelector(".citations-drawer");
      if (drawer) drawer.open = true;
      const card = bubble?.querySelector(`[data-cite-marker="${marker}"]`);
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
}

function renderChatMessages(messages) {
  const feed = document.getElementById("chat-messages");
  if (!feed) return;
  if (!messages || !messages.length) {
    feed.innerHTML = `
      <div class="chat-empty-hero">
        <div class="chat-empty-icon" aria-hidden="true">${iconSVG("bot", 22)}</div>
        <h2>How can I help with your health today?</h2>
        <p>Ask about your live heart rate, skin and room temperature context, active health alerts, or medical reference guidelines. Voice responses stream live sentence-by-sentence with zero waiting.</p>
      </div>`;
    updateJumpBottomButton();
    return;
  }
  feed.innerHTML = messages.map(buildMessageHTML).join("");
  bindMessageActions(feed);
  scrollChatToBottom(true);
}

function updateStreamingMessageDOM(msgObj) {
  const feed = document.getElementById("chat-messages");
  if (!feed) return;
  let row = feed.querySelector(`[data-msg-id="${CSS.escape(String(msgObj.id))}"]`);
  if (!row) {
    feed.querySelector(".chat-empty-hero")?.remove();
    feed.insertAdjacentHTML("beforeend", buildMessageHTML(msgObj));
    row = feed.querySelector(`[data-msg-id="${CSS.escape(String(msgObj.id))}"]`);
  } else {
    const avatarHtml =
      msgObj.role === "assistant"
        ? `<div class="msg-avatar" aria-hidden="true">${iconSVG("bot", 14)}</div>`
        : "";
    row.innerHTML = avatarHtml + buildMessagePartsHTML(msgObj);
  }
  if (row) bindMessageActions(row);
  scrollChatToBottom(false);
}

function renderSuggestionRail() {
  const rail = document.getElementById("suggestion-rail");
  if (!rail) return;
  const items = AppState.suggestions?.length ? AppState.suggestions : DEFAULT_SUGGESTIONS;
  rail.innerHTML = items
    .map(
      (q) =>
        `<button type="button" class="suggestion-chip" ${AppState.isStreaming ? "disabled" : ""} data-suggest="${escapeHTML(q)}">${escapeHTML(q)}</button>`
    )
    .join("");
  rail.querySelectorAll("[data-suggest]").forEach((btn) => {
    btn.addEventListener("click", () => sendStreamingChat(btn.dataset.suggest));
  });
  updateSuggestionArrows();
}

function updateSuggestionArrows() {
  const rail = document.getElementById("suggestion-rail");
  if (!rail) return;
  const canLeft = rail.scrollLeft > 8;
  const canRight = rail.scrollLeft + rail.clientWidth < rail.scrollWidth - 8;
  document.getElementById("btn-rail-left")?.classList.toggle("hidden", !canLeft);
  document.getElementById("btn-rail-right")?.classList.toggle("hidden", !canRight);
  document.getElementById("rail-fade-left")?.classList.toggle("show", canLeft);
  document.getElementById("rail-fade-right")?.classList.toggle("show", canRight);
}

async function sendStreamingChat(queryText, options = {}) {
  const trimmed = String(queryText || "").trim();
  if (!trimmed || AppState.isStreaming) return;

  await unlockAudioContext();
  if (AppState.isSpeaking || AppState.activeVoiceStreamQueue) {
    stopActiveTTS();
  }

  const input = document.getElementById("chat-input");
  const sendBtn = document.getElementById("btn-send-chat");
  const stopBtn = document.getElementById("btn-stop-stream");

  if (!options.keepInput && input) {
    input.value = "";
    input.style.height = "auto";
  }

  const priorHistory = AppState.messages
    .filter((m) => !m.isStreaming && !m.isError && typeof m.content === "string" && m.content.trim().length > 0)
    .filter((m) => m.role === "user" || m.role === "assistant")
    .slice(-10)
    .map((m) => ({
      role: m.role,
      content: m.content.trim().slice(0, 3500),
      intent: m.intent || null,
    }));

  const userMsg = { id: `u-${Date.now()}`, role: "user", content: trimmed };
  const asstMsg = {
    id: `a-${Date.now() + 1}`,
    role: "assistant",
    content: "",
    isStreaming: true,
    citations: [],
    tool_calls: [],
    speech_summary: null,
    speech_summary_status: null,
  };

  AppState.messages.push(userMsg, asstMsg);
  if (AppState.messages.length === 2) {
    renderChatMessages(AppState.messages);
  } else {
    updateStreamingMessageDOM(userMsg);
    updateStreamingMessageDOM(asstMsg);
  }

  AppState.isStreaming = true;
  AppState.userScrolledUp = false;
  scrollChatToBottom(true);

  sendBtn?.classList.add("hidden");
  stopBtn?.classList.remove("hidden");
  setVoiceUIState("thinking");
  setThinkingBar(true, THINKING_PHRASES[0]);
  renderSuggestionRail();

  const controller = new AbortController();
  AppState.streamAbort = controller;

  const pacer = new SmoothTokenPacer((textSoFar) => {
    asstMsg.content = textSoFar;
    updateStreamingMessageDOM(asstMsg);
  });

  // Zero-delay live sentence-streaming voice pipeline (Fish Audio s3-pro + Groq fallback)
  const voiceQueue = new StreamingTTSQueue({
    msgId: asstMsg.id,
    provider: AppState.ttsProvider || "fish_audio",
    fallbackEnabled: true,
    language: options.sttLanguage || "en",
  });
  AppState.activeVoiceStreamQueue = voiceQueue;

  const voicePacer = new StreamingVoiceSentencePacer({
    executionId: asstMsg.id,
    firstSentenceMinLength: 14,
    minSentenceLength: 26,
    onSentence: (sentence) => voiceQueue.enqueue(sentence),
  });

  try {
    const resp = await fetch(`${API_BASE}/api/v1/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: trimmed.slice(0, 3500),
        session_id: AppState.sessionId,
        history: priorHistory,
        max_tool_calls: 4,
      }),
      signal: controller.signal,
    });

    if (!resp.ok || !resp.body) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson?.detail) {
          detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail).slice(0, 180);
        }
      } catch (_) { }
      throw new Error(`Streaming failed (${detail})`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let firstTokenSeen = false;
    let donePayload = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;
        let evt;
        try {
          evt = JSON.parse(jsonStr);
        } catch (_) {
          continue;
        }

        if (evt.type === "session" && evt.data?.session_id) {
          AppState.sessionId = evt.data.session_id;
        } else if (evt.type === "activity" && evt.data?.title) {
          if (!firstTokenSeen) setThinkingBar(true, evt.data.title);
        } else if (evt.type === "tool_call" && evt.data) {
          asstMsg.tool_calls.push(evt.data);
          updateStreamingMessageDOM(asstMsg);
        } else if (evt.type === "citations" && Array.isArray(evt.data)) {
          asstMsg.citations = evt.data;
          updateStreamingMessageDOM(asstMsg);
        } else if (evt.type === "token" && typeof evt.data === "string") {
          if (!firstTokenSeen) {
            firstTokenSeen = true;
            setThinkingBar(false);
          }
          pacer.enqueue(evt.data);
          voicePacer.push(evt.data);
        } else if (evt.type === "suggestions" && Array.isArray(evt.data)) {
          AppState.suggestions = evt.data;
          renderSuggestionRail();
        } else if (evt.type === "done" && evt.data) {
          donePayload = evt.data;
        } else if (evt.type === "error") {
          throw new Error(evt.data?.message || "Assistant stream error");
        }
      }
    }

    pacer.flushNow();
    voicePacer.finish();
    setThinkingBar(false);

    if (donePayload) {
      AppState.sessionId = donePayload.session_id || AppState.sessionId;
      asstMsg.content = donePayload.answer || asstMsg.content;
      asstMsg.intent = donePayload.intent || null;
      asstMsg.citations = donePayload.citations || asstMsg.citations;
      asstMsg.tool_calls = donePayload.tool_calls || asstMsg.tool_calls;
      asstMsg.model_used = donePayload.model_used;
      asstMsg.latency_ms = donePayload.latency_ms;
      asstMsg.speech_summary = donePayload.speech_summary ?? null;
      asstMsg.speech_summary_status =
        donePayload.speech_summary_status || (asstMsg.speech_summary ? "ready" : "unavailable");
      if (Array.isArray(donePayload.suggestions) && donePayload.suggestions.length) {
        AppState.suggestions = donePayload.suggestions;
      }
    }
    asstMsg.isStreaming = false;
    updateStreamingMessageDOM(asstMsg);

    // Fallback only if zero streamed tokens were emitted (e.g., instant guardrail response)
    if (voicePacer.getEmittedCount() === 0 && asstMsg.content) {
      const spoken = cleanMarkdownForSpeech(asstMsg.speech_summary || asstMsg.content);
      if (spoken) voiceQueue.enqueue(spoken);
      else setVoiceUIState("idle");
    }

    loadSessions();
  } catch (err) {
    pacer.abort();
    voicePacer.cancel();
    voiceQueue.cancel();
    setThinkingBar(false);
    asstMsg.isStreaming = false;
    if (err.name === "AbortError") {
      asstMsg.content = (asstMsg.content || "").trim() || "(Generation stopped.)";
      setVoiceUIState("idle");
    } else {
      asstMsg.isError = true;
      asstMsg.content = `Unable to complete response: ${err.message}`;
      setVoiceUIState("failed");
      showToast(`Assistant error: ${err.message}`, "error");
    }
    updateStreamingMessageDOM(asstMsg);
  } finally {
    AppState.isStreaming = false;
    AppState.streamAbort = null;
    sendBtn?.classList.remove("hidden");
    stopBtn?.classList.add("hidden");
    renderSuggestionRail();
  }
}

// ---------------------------------------------------------------------------
// Microphone Capture + VAD Auto-Stop + Barge-In + Groq Whisper STT
// ---------------------------------------------------------------------------
function cleanupVoiceCapture() {
  if (AppState.vadTimer) {
    clearInterval(AppState.vadTimer);
    AppState.vadTimer = null;
  }
  if (AppState.vadCtx) {
    try {
      AppState.vadCtx.close();
    } catch (_) { }
    AppState.vadCtx = null;
  }
  if (AppState.mediaStream) {
    AppState.mediaStream.getTracks().forEach((t) => t.stop());
    AppState.mediaStream = null;
  }
  AppState.mediaRecorder = null;
  AppState.isRecording = false;
  updateMicButtonUI();
  if (!AppState.isSpeaking) showFloatingVoiceBar(false);
}

function startVAD(stream) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    src.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    AppState.vadCtx = ctx;
    AppState.speechDetected = false;
    AppState.recordingStartAt = Date.now();
    AppState.lastVoiceAt = Date.now();

    AppState.vadTimer = setInterval(() => {
      if (!AppState.isRecording) return;
      analyser.getFloatTimeDomainData(buf);
      let sumSq = 0;
      for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
      const rms = Math.sqrt(sumSq / buf.length);
      const now = Date.now();
      if (rms > 0.02) {
        AppState.speechDetected = true;
        AppState.lastVoiceAt = now;
        const stEl = document.getElementById("voice-status");
        if (stEl) stEl.textContent = "Listening... pause briefly when done speaking";
      } else if (
        AppState.speechDetected &&
        now - AppState.lastVoiceAt > 1350 &&
        now - AppState.recordingStartAt > 1000
      ) {
        stopVoiceRecording(false);
      } else if (!AppState.speechDetected && now - AppState.recordingStartAt > 12000) {
        stopVoiceRecording(false);
      }
    }, 90);
  } catch (_) { }
}

function stopVoiceRecording(cancelled = false) {
  AppState.voiceCancelled = cancelled;
  if (AppState.vadTimer) {
    clearInterval(AppState.vadTimer);
    AppState.vadTimer = null;
  }
  if (AppState.mediaRecorder && AppState.mediaRecorder.state !== "inactive") {
    try {
      AppState.mediaRecorder.stop();
    } catch (_) { }
  } else {
    cleanupVoiceCapture();
  }
}

async function handleMicToggle() {
  await unlockAudioContext();

  // Barge-In: If assistant is currently speaking, interrupt TTS immediately and start listening!
  if (AppState.isSpeaking) {
    stopActiveTTS();
  }

  if (AppState.isRecording) {
    stopVoiceRecording(false);
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    showToast("Microphone requires an HTTPS connection in a modern browser.", "error");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    try {
      localStorage.setItem("health_mic_permission_granted", "1");
    } catch (_) { }
    AppState.mediaStream = stream;
    AppState.audioChunks = [];
    AppState.voiceCancelled = false;

    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : MediaRecorder.isTypeSupported("audio/webm")
        ? "audio/webm"
        : "";
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    AppState.mediaRecorder = recorder;
    AppState.isRecording = true;
    setVoiceUIState("listening");
    updateMicButtonUI();
    showFloatingVoiceBar(true, "Listening... speak naturally", true);

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) AppState.audioChunks.push(ev.data);
    };

    recorder.onstop = async () => {
      const wasCancelled = AppState.voiceCancelled;
      const chunks = [...AppState.audioChunks];
      const recMime = recorder.mimeType || "audio/webm";
      cleanupVoiceCapture();

      if (wasCancelled) {
        setVoiceUIState("idle");
        return;
      }

      const blob = new Blob(chunks, { type: recMime });
      if (blob.size < 350) {
        setVoiceUIState("idle");
        showToast("Audio too brief - tap mic and speak your question.", "warning");
        return;
      }

      setVoiceUIState("transcribing");
      showFloatingVoiceBar(true, "Transcribing your speech...", false);

      try {
        const fd = new FormData();
        fd.append("file", blob, "recording.webm");
        const sttRes = await apiFetch("/api/v1/voice/transcribe", { method: "POST", body: fd });
        showFloatingVoiceBar(false);

        const transcript = (sttRes.text || "").trim();
        if (!transcript) {
          setVoiceUIState("idle");
          showToast("Could not hear clear speech. Please try again.", "warning");
          return;
        }

        // Auto-send immediately for lively zero-delay conversation!
        await sendStreamingChat(transcript, {
          triggerTTS: true,
          sttLanguage: sttRes.language || "en",
        });
      } catch (err) {
        showFloatingVoiceBar(false);
        setVoiceUIState("failed");
        showToast(`Voice transcription failed: ${err.message}`, "error");
      }
    };

    recorder.start(220);
    startVAD(stream);
  } catch (err) {
    cleanupVoiceCapture();
    setVoiceUIState("failed");
    showToast(`Microphone unavailable: ${err.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// Chat Sessions History Drawer
// ---------------------------------------------------------------------------
async function loadSessions() {
  try {
    const res = await apiFetch("/api/v1/chat/sessions?limit=50");
    AppState.sessions = res.sessions || [];
    renderSessionsDrawer(AppState.sessions);
  } catch (_) {
    renderSessionsDrawer([]);
  }
}

function renderSessionsDrawer(sessions) {
  const list = document.getElementById("sessions-list");
  const clearBtn = document.getElementById("btn-clear-all-history");
  const toggleBtnLabel = document.querySelector("#btn-toggle-drawer span");
  const total = sessions ? sessions.length : 0;
  if (toggleBtnLabel) toggleBtnLabel.textContent = total > 0 ? `History (${total})` : "History";
  if (clearBtn) clearBtn.disabled = total === 0;
  if (!list) return;

  if (!total) {
    list.innerHTML = `<div class="record-row"><span class="muted-sm">No saved conversations yet.</span></div>`;
    return;
  }

  list.innerHTML = sessions
    .map((s) => {
      const isActive = s.session_id === AppState.sessionId;
      const count = Number(s.message_count ?? 0);
      return `
        <div class="session-item ${isActive ? "active" : ""}">
          <button type="button" class="session-item-main" data-open-sess="${escapeHTML(s.session_id)}">
            <strong>${escapeHTML(s.title || "Health Conversation")}</strong>
            <span class="session-item-meta">${escapeHTML(formatTimeShort(s.updated_at))} · ${count} msg${count === 1 ? "" : "s"}</span>
          </button>
          <button type="button" class="session-del-btn" data-del-sess="${escapeHTML(s.session_id)}" data-del-title="${escapeHTML(s.title || "chat")}" aria-label="Delete conversation">
            ${iconSVG("trash", 13)}
          </button>
        </div>`;
    })
    .join("");

  list.querySelectorAll("[data-open-sess]").forEach((btn) => {
    btn.addEventListener("click", () => loadSessionMessages(btn.dataset.openSess));
  });

  list.querySelectorAll("[data-del-sess]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const sid = btn.dataset.delSess;
      const ok = await confirmAction("Delete Conversation?", `Delete "${btn.dataset.delTitle}" from history?`, "Delete");
      if (!ok) return;
      try {
        await apiFetch(`/api/v1/chat/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
        if (sid === AppState.sessionId) {
          stopActiveTTS();
          AppState.sessionId = `sess-${Date.now()}`;
          AppState.messages = [];
          renderChatMessages([]);
        }
        loadSessions();
      } catch (err) {
        showToast(`Delete failed: ${err.message}`, "error");
      }
    });
  });
}

function toggleConvDrawer(open = null) {
  const drawer = document.getElementById("conv-drawer");
  const backdrop = document.getElementById("conv-drawer-backdrop");
  const btn = document.getElementById("btn-toggle-drawer");
  if (!drawer) return;
  const next = open !== null ? Boolean(open) : drawer.classList.contains("hidden");
  drawer.classList.toggle("hidden", !next);
  backdrop?.classList.toggle("hidden", !next);
  btn?.setAttribute("aria-expanded", String(next));
  if (next) loadSessions();
}

async function loadSessionMessages(sessionId) {
  try {
    stopActiveTTS();
    const res = await apiFetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`);
    AppState.sessionId = sessionId;
    AppState.messages = (res.messages || []).map((m, idx) => ({
      id: `m-${m.id || idx}`,
      role: m.role,
      content: m.content || "",
      intent: m.intent || null,
      citations: m.citations || [],
      tool_calls: m.tool_calls || [],
      model_used: m.model_used || null,
      latency_ms: m.latency_ms || null,
      speech_summary: m.speech_summary ?? null,
      speech_summary_status: m.speech_summary_status || (m.speech_summary ? "ready" : null),
      isStreaming: false,
    }));
    AppState.userScrolledUp = false;
    renderChatMessages(AppState.messages);
    toggleConvDrawer(false);
    renderSessionsDrawer(AppState.sessions || []);
  } catch (err) {
    showToast(`Failed loading chat: ${err.message}`, "error");
  }
}

async function initAssistantView() {
  renderChatMessages(AppState.messages);
  renderSuggestionRail();
  loadSessions();
}

// ---------------------------------------------------------------------------
// RAG Page: Documents, Hybrid Search, Clinical NLP Lab & Benchmarks
// ---------------------------------------------------------------------------
async function loadDocuments() {
  const tbody = document.getElementById("documents-tbody");
  if (tbody && !tbody.children.length) {
    tbody.innerHTML = `<tr><td colspan="6">${skeletonCardsHTML(1)}</td></tr>`;
  }
  try {
    const res = await apiFetch("/api/v1/documents");
    const badge = document.getElementById("doc-count-badge");
    if (badge) badge.textContent = `${res.count} docs · ${res.faiss_vectors} vectors`;
    if (!tbody) return;
    const docs = res.documents || [];
    if (!docs.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted-sm">No reference documents indexed yet. Click + Upload Document to add PDF, Markdown, or TXT files.</td></tr>`;
      return;
    }
    tbody.innerHTML = docs
      .map(
        (d) => `
        <tr>
          <th>${escapeHTML(d.title)}</th>
          <td>${escapeHTML(d.publisher)}</td>
          <td><span class="pill ${d.doc_category === "clinical_guideline" ? "pill-ok" : "pill-neutral"}">${escapeHTML(d.doc_category)}</span></td>
          <td>${escapeHTML(d.specialty)}</td>
          <td>${d.chunk_count}</td>
          <td><button type="button" class="btn btn-xs btn-outline-danger" data-del-doc="${escapeHTML(d.doc_id)}" data-del-title="${escapeHTML(d.title)}">Delete</button></td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-del-doc]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const ok = await confirmAction(
          "Delete Indexed Document?",
          `Remove "${btn.dataset.delTitle}" from FAISS & BM25 retrieval?`,
          "Delete Document"
        );
        if (!ok) return;
        btn.disabled = true;
        try {
          await apiFetch(`/api/v1/documents/${encodeURIComponent(btn.dataset.delDoc)}`, { method: "DELETE" });
          showToast(`Deleted "${btn.dataset.delTitle}".`, "success");
          loadDocuments();
        } catch (err) {
          btn.disabled = false;
          showToast(`Delete failed: ${err.message}`, "error");
        }
      });
    });
  } catch (err) {
    console.error("Failed loading documents:", err);
  }
}

async function runNlpEndpoint(path, body) {
  const out = document.getElementById("nlp-output");
  if (!out) return;
  if (!body || (!body.text && !body.prompt)) {
    out.textContent = "Enter a clinical utterance above first.";
    return;
  }
  out.innerHTML = `<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;"><span class="btn-spinner" aria-hidden="true"></span><strong>Running NLP pipeline...</strong></div>`;
  try {
    const res = await apiFetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const jsonDetails = `<details class="clean-disclosure" style="margin-top:8px;"><summary>Raw JSON output</summary><pre style="margin-top:6px;white-space:pre-wrap;font-family:var(--font-mono);font-size:0.73rem;">${escapeHTML(JSON.stringify(res, null, 2))}</pre></details>`;

    if (path.endsWith("/ner")) {
      const chips = (res.entities || [])
        .map(
          (e) =>
            `<span class="ner-chip"><strong>${escapeHTML(e.label)}</strong>: ${escapeHTML(e.text)}${e.negated ? " (NEGATED)" : ""}</span>`
        )
        .join("");
      out.innerHTML = `<div><strong>Extracted Clinical Entities (${res.count ?? 0}):</strong></div><div style="margin-top:6px;">${chips || '<span class="muted-sm">No entities detected.</span>'}</div>${jsonDetails}`;
    } else if (path.endsWith("/classify")) {
      const models = [
        ["BiLSTM-Attention", res.bilstm],
        ["DistilBERT", res.distilbert],
      ].filter(([, m]) => m && typeof m === "object");

      const cards = models
        .map(([title, m]) => {
          const probs = Object.entries(m.probabilities || {})
            .sort((a, b) => Number(b[1]) - Number(a[1]))
            .slice(0, 3);
          const confPct = m.confidence !== undefined ? `${(Number(m.confidence) * 100).toFixed(1)}%` : "--";
          return `
            <div class="nlp-subcard">
              <div class="nlp-subcard-head">
                <strong>${escapeHTML(m.model || title)}</strong>
                <span class="pill pill-ok">${escapeHTML(m.predicted_intent || "--")} · ${confPct}</span>
              </div>
              ${probs
              .map(([lbl, p]) => {
                const pct = Math.max(0, Math.min(100, Number(p) * 100));
                return `
                    <div class="nlp-prob-row">
                      <span>${escapeHTML(lbl)}</span>
                      <span>${pct.toFixed(1)}%</span>
                      <div class="nlp-prob-bar"><div class="nlp-prob-fill" style="width:${pct.toFixed(1)}%"></div></div>
                    </div>`;
              })
              .join("")}
            </div>`;
        })
        .join("");
      out.innerHTML = `<div class="nlp-result-grid">${cards}</div>${jsonDetails}`;
    } else if (path.endsWith("/preprocess")) {
      const toks = (res.filtered_tokens || res.word_tokens || [])
        .map((t) => `<span class="ner-chip">${escapeHTML(t)}</span>`)
        .join("");
      const tfidf = (res.tfidf_top_terms || [])
        .slice(0, 6)
        .map((item) => {
          const term = Array.isArray(item) ? item[0] : item.term || "";
          const score = Array.isArray(item) ? item[1] : item.score ?? 0;
          return `<span class="ner-chip"><strong>${escapeHTML(term)}</strong> ${Number(score).toFixed(2)}</span>`;
        })
        .join("");
      out.innerHTML = `
        <div class="nlp-result-grid">
          <div class="nlp-subcard">
            <strong>Filtered Tokens &amp; Negations</strong>
            <div>${toks || '<span class="muted-sm">None</span>'}</div>
            <span class="muted-sm">Negations preserved: ${escapeHTML((res.preserved_negations || []).join(", ") || "none")}</span>
          </div>
          <div class="nlp-subcard">
            <strong>TF-IDF Salient Terms</strong>
            <div>${tfidf || '<span class="muted-sm">None</span>'}</div>
          </div>
        </div>${jsonDetails}`;
    } else if (path.endsWith("/summarize")) {
      const ext = res.extractive_attention || {};
      const s2s = res.seq2seq_transformer || {};
      out.innerHTML = `
        <div class="nlp-result-grid">
          <div class="nlp-subcard">
            <div class="nlp-subcard-head"><strong>Extractive Attention</strong><span class="pill pill-neutral">${Number(ext.latency_ms ?? 0).toFixed(1)} ms</span></div>
            <span>${escapeHTML(ext.summary || "No summary.")}</span>
          </div>
          <div class="nlp-subcard">
            <div class="nlp-subcard-head"><strong>${escapeHTML(s2s.model || "Seq2Seq")}</strong><span class="pill pill-neutral">${Number(s2s.latency_ms ?? 0).toFixed(1)} ms</span></div>
            <span>${escapeHTML(s2s.summary || "No summary.")}</span>
          </div>
        </div>${jsonDetails}`;
    } else if (path.endsWith("/generate-compare")) {
      const strategies = res.strategies || [];
      out.innerHTML = `
        <div class="nlp-result-grid">
          ${strategies
          .map(
            (s) => `
              <div class="nlp-subcard">
                <div class="nlp-subcard-head"><strong>${escapeHTML(s.strategy)}</strong><span class="pill pill-neutral">${Number(s.latency_ms ?? 0).toFixed(0)} ms</span></div>
                <span>${escapeHTML((s.generated_text || "").trim() || "(empty)")}</span>
                <span class="muted-sm">Distinct-2: ${s.distinct_2 ?? "--"}</span>
              </div>`
          )
          .join("")}
        </div>${jsonDetails}`;
    } else if (path.endsWith("/attention-inspect")) {
      const attn = res.attention || {};
      const toks = attn.tokens || [];
      const mat = attn.matrix || [];
      const n = Math.min(toks.length, 9);
      let gridHtml = `<div style="margin-bottom:6px;"><strong>DistilBERT Layer ${attn.layer}, Head ${attn.head} Self-Attention:</strong></div>`;
      gridHtml += `<div class="attn-grid" style="grid-template-columns: repeat(${n + 1}, minmax(44px, auto));">`;
      gridHtml += `<div></div>` + toks.slice(0, n).map((t) => `<div class="attn-cell"><strong>${escapeHTML(t)}</strong></div>`).join("");
      for (let i = 0; i < n; i++) {
        gridHtml += `<div class="attn-cell"><strong>${escapeHTML(toks[i])}</strong></div>`;
        for (let j = 0; j < n; j++) {
          const w = mat[i]?.[j] ?? 0;
          const alpha = Math.min(0.75, w * 1.8);
          gridHtml += `<div class="attn-cell" style="background: rgba(16, 152, 107, ${alpha});">${w.toFixed(2)}</div>`;
        }
      }
      gridHtml += `</div>`;
      out.innerHTML = gridHtml + jsonDetails;
    } else {
      out.innerHTML = jsonDetails;
    }
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
}

async function loadEvaluationBenchmarks(showToastMsg = false) {
  const box = document.getElementById("benchmarks-container");
  if (!box) return;
  if (!AppState.benchmarksLoaded) box.innerHTML = skeletonCardsHTML(1);
  try {
    const res = await apiFetch("/api/v1/nlp/benchmarks");
    const nlp = res.nlp_benchmarks || {};
    const rag = res.rag_evaluation || {};
    const ret = rag.retrieval || {};
    const guard = rag.guardrails || {};
    const bilstm = nlp.intent_classification?.bilstm_attention || {};
    const distil = nlp.intent_classification?.distilbert || {};
    const ner = nlp.clinical_ner?.overall || {};
    const extMean = nlp.summarization_rouge?.extractive_attention_mean || {};

    const cards = [
      [
        "BiLSTM + Attention",
        bilstm.test_accuracy !== undefined ? `${(bilstm.test_accuracy * 100).toFixed(1)}%` : "--",
        `Macro F1: ${bilstm.test_macro_f1 ?? "--"}`,
      ],
      [
        "DistilBERT Intent",
        distil.test_accuracy !== undefined ? `${(distil.test_accuracy * 100).toFixed(1)}%` : "--",
        `Macro F1: ${distil.test_macro_f1 ?? "--"}`,
      ],
      ["Clinical NER", ner.f1 !== undefined ? `${ner.f1} F1` : "--", `P ${ner.precision ?? "--"} · R ${ner.recall ?? "--"}`],
      ["Summarization", extMean.rougeL !== undefined ? `ROUGE-L ${extMean.rougeL}` : "--", "Extractive + Seq2Seq"],
      ["Hybrid RAG RRF", ret.mrr !== undefined ? `MRR ${ret.mrr}` : "--", `Recall@5: ${ret.recall_at_k ?? "--"}`],
      [
        "Safety Guardrails",
        guard.safety_compliance_rate !== undefined ? `${(guard.safety_compliance_rate * 100).toFixed(0)}%` : "--",
        `${guard.passed_cases ?? 0}/${guard.total_safety_cases ?? 0} cases`,
      ],
    ];

    box.innerHTML = `
      <div class="derived-grid">
        ${cards
        .map(
          ([lbl, val, sub]) => `
            <div class="derived-stat">
              <span>${escapeHTML(lbl)}</span>
              <strong>${escapeHTML(val)}</strong>
              <small>${escapeHTML(sub)}</small>
            </div>`
        )
        .join("")}
      </div>`;
    AppState.benchmarksLoaded = true;
    if (showToastMsg) showToast("Benchmarks refreshed.", "info", 1800);
  } catch (err) {
    box.innerHTML = `<span class="muted-sm">Benchmarks unavailable: ${escapeHTML(err.message)}</span>`;
  }
}

async function loadProjection(method = "pca") {
  try {
    const res = await apiFetch(`/api/v1/nlp/embeddings-projection?method=${method}`);
    if (!res.available) return;
    const canvas = document.getElementById("embedding-proj-chart");
    if (!canvas || typeof Chart === "undefined") return;

    const p = getThemeChartPalette();
    const palette = ["#0d7c57", "#0284c7", "#d97706", "#7c3aed", "#dc2626", "#000000"];
    const byLabel = {};
    (res.points || []).forEach((pt) => {
      if (!byLabel[pt.label]) byLabel[pt.label] = [];
      byLabel[pt.label].push({ x: pt.x, y: pt.y, title: pt.title });
    });

    const datasets = Object.entries(byLabel).map(([lbl, pts], i) => ({
      label: lbl,
      data: pts,
      backgroundColor: palette[i % palette.length],
      pointRadius: 4,
    }));

    if (AppState.projChart) {
      AppState.projChart.data.datasets = datasets;
      AppState.projChart.update();
      refreshChartsForTheme();
      return;
    }
    AppState.projChart = new Chart(canvas.getContext("2d"), {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "bottom", labels: { color: p.legend, boxWidth: 8 } } },
        scales: {
          x: { ticks: { color: p.tick }, grid: { color: p.grid } },
          y: { ticks: { color: p.tick }, grid: { color: p.grid } },
        },
      },
    });
  } catch (_) { }
}

// ---------------------------------------------------------------------------
// DOM Event Wiring
// ---------------------------------------------------------------------------
function initEventListeners() {
  initPortalTooltips();
  initDraggableResizer();

  // 3-Tab Top Navigation
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.getElementById("btn-ask-about-vitals")?.addEventListener("click", () => {
    switchView("assistant");
    document.getElementById("chat-input")?.focus();
  });

  // Theme Toggle (Light / Dark)
  document.querySelectorAll(".theme-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice, true));
  });

  // Left Panel Sliders & Quick Presets
  ["slider-hr", "slider-skin", "slider-amb-t", "slider-amb-h"].forEach((id) => {
    document.getElementById(id)?.addEventListener("input", updateSliderPreviewText);
  });
  updateSliderPreviewText();

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = SLIDER_PRESETS[btn.dataset.preset];
      if (!p) return;
      document.getElementById("slider-hr").value = p.hr;
      document.getElementById("slider-skin").value = p.skin;
      document.getElementById("slider-amb-t").value = p.ambT;
      document.getElementById("slider-amb-h").value = p.ambH;
      updateSliderPreviewText();
      showToast(`Preset loaded: ${p.label}. Click "Log Slider Reading" to apply.`, "info", 2400);
    });
  });

  document.getElementById("btn-log-slider-reading")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const payload = {
      heart_rate_bpm: Number(document.getElementById("slider-hr")?.value || 74),
      skin_surface_temp_c: Number(document.getElementById("slider-skin")?.value || 33.4),
      ambient_temp_c: Number(document.getElementById("slider-amb-t")?.value || 24.5),
      ambient_humidity_pct: Number(document.getElementById("slider-amb-h")?.value || 52),
      notes: "Dashboard slider health entry",
    };
    setButtonLoading(btn, true, "Logging...");
    try {
      await apiFetch("/api/v1/iot/manual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      showToast("Health reading logged and analyzed.", "success", 2200);
      await refreshOverview();
    } catch (err) {
      showToast(`Failed logging reading: ${err.message}`, "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  // Refresh Telemetry
  document.getElementById("btn-refresh-vitals")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    setButtonLoading(btn, true, "...");
    try {
      await refreshOverview();
    } finally {
      setButtonLoading(btn, false);
    }
  });

  // Chart Series & Window Selectors
  document.querySelectorAll("[data-window]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-window]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.window = btn.dataset.window;
      refreshOverview();
    });
  });
  document.querySelectorAll("[data-series]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-series]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.chartSeries = btn.dataset.series;
      refreshOverview();
    });
  });

  // Integrated Dashboard Alerts Controls
  document.querySelectorAll("[data-alert-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-alert-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.alertFilter = btn.dataset.alertFilter;
      loadAlertsAndThresholds();
    });
  });

  document.getElementById("btn-ack-all")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const unack = (AppState.latestAlerts || []).filter((a) => !a.acknowledged);
    if (!unack.length) {
      showToast("No active health alerts to acknowledge.", "info", 2000);
      return;
    }
    btn.disabled = true;
    try {
      await Promise.all(unack.map((a) => apiFetch(`/api/v1/alerts/${a.id}/acknowledge`, { method: "POST" })));
      showToast(`Acknowledged ${unack.length} health alert(s).`, "success");
      loadAlertsAndThresholds();
    } catch (err) {
      showToast(`Failed acknowledging alerts: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // Thresholds Dialog
  const threshDialog = document.getElementById("thresh-dialog");
  document.getElementById("btn-open-thresholds")?.addEventListener("click", () => {
    loadAlertsAndThresholds();
    document.getElementById("thresh-form")?.classList.add("hidden");
    threshDialog?.showModal();
  });
  document.getElementById("btn-close-thresh")?.addEventListener("click", () => closeDialogSafe(threshDialog));
  document.getElementById("btn-cancel-thresh")?.addEventListener("click", () => {
    document.getElementById("thresh-form")?.classList.add("hidden");
  });
  document.getElementById("thresh-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const parseOpt = (id) => {
      const v = document.getElementById(id)?.value.trim();
      return !v ? null : Number(v);
    };
    const payload = {
      low_warning: parseOpt("thresh-low-warn"),
      low_critical: parseOpt("thresh-low-crit"),
      high_warning: parseOpt("thresh-high-warn"),
      high_critical: parseOpt("thresh-high-crit"),
      hysteresis_count: Number(document.getElementById("thresh-hyst")?.value),
      enabled: Boolean(document.getElementById("thresh-enabled")?.checked ?? true),
    };
    const thErr = document.getElementById("thresh-form-error");
    const errMsg = validateThresholdValues(payload);
    if (errMsg) {
      if (thErr) {
        thErr.textContent = errMsg;
        thErr.classList.remove("hidden");
      }
      return;
    }
    const submitBtn = document.getElementById("btn-submit-thresh");
    setButtonLoading(submitBtn, true, "Saving...");
    try {
      const key = document.getElementById("thresh-metric-key")?.value;
      await apiFetch(`/api/v1/alerts/thresholds/${encodeURIComponent(key)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      document.getElementById("thresh-form")?.classList.add("hidden");
      showToast("Threshold rule updated.", "success");
      loadAlertsAndThresholds();
    } catch (err) {
      if (thErr) {
        thErr.textContent = err.message;
        thErr.classList.remove("hidden");
      }
    } finally {
      setButtonLoading(submitBtn, false);
    }
  });

  // Manual Form Dialog
  const manualDialog = document.getElementById("manual-dialog");
  const manualErr = document.getElementById("manual-form-error");
  document.getElementById("btn-open-manual-dialog")?.addEventListener("click", () => {
    if (manualErr) manualErr.classList.add("hidden");
    manualDialog?.showModal();
  });
  document.getElementById("btn-close-manual")?.addEventListener("click", () => closeDialogSafe(manualDialog));
  document.getElementById("btn-cancel-manual")?.addEventListener("click", () => closeDialogSafe(manualDialog));
  document.getElementById("manual-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const optNum = (id) => {
      const raw = document.getElementById(id)?.value.trim();
      return raw ? Number(raw) : null;
    };
    const payload = {
      heart_rate_bpm: optNum("manual-hr"),
      skin_surface_temp_c: optNum("manual-skin"),
      ambient_temp_c: optNum("manual-amb-t"),
      ambient_humidity_pct: optNum("manual-amb-h"),
      notes: document.getElementById("manual-notes")?.value.trim() || null,
    };
    if (
      payload.heart_rate_bpm === null &&
      payload.skin_surface_temp_c === null &&
      payload.ambient_temp_c === null &&
      payload.ambient_humidity_pct === null
    ) {
      if (manualErr) {
        manualErr.textContent = "Enter at least one measurement value.";
        manualErr.classList.remove("hidden");
      }
      return;
    }
    const submitBtn = document.getElementById("btn-submit-manual");
    setButtonLoading(submitBtn, true, "Saving...");
    try {
      await apiFetch("/api/v1/iot/manual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      closeDialogSafe(manualDialog);
      e.target.reset();
      showToast("Measurement saved.", "success");
      refreshOverview();
    } catch (err) {
      if (manualErr) {
        manualErr.textContent = err.message;
        manualErr.classList.remove("hidden");
      }
    } finally {
      setButtonLoading(submitBtn, false);
    }
  });

  // Background Jobs Dock & Document Upload Dialog
  document.getElementById("btn-bg-tasks")?.addEventListener("click", () => toggleBgTasksDock());
  document.getElementById("btn-close-bg-dock")?.addEventListener("click", () => toggleBgTasksDock(false));

  const upDialog = document.getElementById("upload-dialog");
  const upProgBox = document.getElementById("upload-progress-box");
  const upStageLbl = document.getElementById("upload-stage-label");
  const upDetailLbl = document.getElementById("upload-detail-label");
  const upPctBadge = document.getElementById("upload-pct-badge");
  const upProgFill = document.getElementById("upload-progress-fill");
  const upBgBtn = document.getElementById("btn-upload-background");

  let _uploadDismissedToBg = false;
  document.getElementById("btn-open-upload-dialog")?.addEventListener("click", () => {
    _uploadDismissedToBg = false;
    upProgBox?.classList.add("hidden");
    upBgBtn?.classList.add("hidden");
    upDialog?.showModal();
  });
  document.getElementById("btn-close-upload")?.addEventListener("click", () => closeDialogSafe(upDialog));
  document.getElementById("btn-cancel-upload")?.addEventListener("click", () => closeDialogSafe(upDialog));
  upBgBtn?.addEventListener("click", () => {
    _uploadDismissedToBg = true;
    closeDialogSafe(upDialog);
    toggleBgTasksDock(true);
  });

  document.getElementById("upload-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("upload-file")?.files?.[0];
    const pub = document.getElementById("upload-publisher")?.value.trim();
    const spec = document.getElementById("upload-specialty")?.value.trim();
    if (!file || !pub || !spec) {
      showToast("Select a file and fill publisher & specialty.", "warning");
      return;
    }

    const submitBtn = document.getElementById("btn-submit-upload");
    const jobId = `up-${Date.now().toString(36)}`;
    const titleVal = document.getElementById("upload-title")?.value.trim();
    const taskTitle = titleVal || file.name;

    setButtonLoading(submitBtn, true, "Indexing...");
    upProgBox?.classList.remove("hidden");
    upBgBtn?.classList.remove("hidden");
    upsertBackgroundTask({ id: jobId, title: taskTitle, shortLabel: "Indexing", status: "running", pct: 10 });

    const fd = new FormData();
    fd.append("file", file);
    if (titleVal) fd.append("title", titleVal);
    fd.append("publisher", pub);
    fd.append("specialty", spec);
    fd.append("doc_category", document.getElementById("upload-category")?.value || "clinical_guideline");
    fd.append("job_id", jobId);

    try {
      const res = await apiFetch("/api/v1/documents/upload", { method: "POST", body: fd });
      const msg =
        res.status === "deduplicated"
          ? res.message
          : `Indexed "${res.document?.title || file.name}" (${res.chunks_created} chunks).`;
      if (upStageLbl) upStageLbl.textContent = "Complete";
      if (upDetailLbl) upDetailLbl.textContent = msg;
      if (upPctBadge) upPctBadge.textContent = "100%";
      if (upProgFill) upProgFill.style.width = "100%";
      upsertBackgroundTask({ id: jobId, title: taskTitle, shortLabel: "Done", status: "completed", pct: 100, detail: msg });
      e.target.reset();
      if (!_uploadDismissedToBg && upDialog?.open) {
        setTimeout(() => closeDialogSafe(upDialog), 350);
      }
      showToast(msg, "success");
      loadDocuments();
    } catch (err) {
      upsertBackgroundTask({ id: jobId, title: taskTitle, shortLabel: "Failed", status: "failed", pct: 0, detail: err.message });
      showToast(`Upload failed: ${err.message}`, "error");
    } finally {
      upBgBtn?.classList.add("hidden");
      setButtonLoading(submitBtn, false);
    }
  });

  // RAG Hybrid Search & Reindex
  document.getElementById("btn-reindex-rag")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    setButtonLoading(btn, true, "Rebuilding...");
    try {
      const res = await apiFetch("/api/v1/documents/reindex", { method: "POST" });
      showToast(`Rebuilt index (${res.faiss_vectors} FAISS vectors, ${res.bm25_chunks} BM25 chunks).`, "success");
      loadDocuments();
    } catch (err) {
      showToast(`Reindex failed: ${err.message}`, "error");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  const ragInput = document.getElementById("rag-search-input");
  const ragErr = document.getElementById("rag-search-error");
  ragInput?.addEventListener("input", () => setFieldError(ragInput, ragErr, ""));
  document.getElementById("rag-search-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = ragInput?.value.trim() || "";
    if (q.length < 2) {
      setFieldError(ragInput, ragErr, "Enter at least 2 characters to search.");
      return;
    }
    const btn = document.getElementById("btn-rag-search");
    const box = document.getElementById("rag-search-results");
    setButtonLoading(btn, true, "Searching...");
    if (box) box.innerHTML = skeletonCardsHTML(2);
    try {
      const res = await apiFetch("/api/v1/documents/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: 5 }),
      });
      const passages = res.passages || [];
      if (box) {
        box.innerHTML = passages.length
          ? passages
            .map(
              (p) => `
                <div class="record-row">
                  <div class="record-row-head">
                    <strong>[${escapeHTML(p.marker)}] ${escapeHTML(p.title)}</strong>
                    <span class="pill pill-ok">Rerank ${p.rerank_score} · Dense ${p.dense_score} · BM25 ${p.bm25_score}</span>
                  </div>
                  <span class="muted-sm">${escapeHTML(p.section_path)} (pp.${p.page_start}-${p.page_end})</span>
                  <p style="margin-top:4px;font-size:0.8rem;">${escapeHTML(p.text)}</p>
                </div>`
            )
            .join("")
          : `<div class="record-row"><span class="muted-sm">No matching clinical passages found.</span></div>`;
      }
    } catch (err) {
      if (box) box.innerHTML = `<div class="record-row"><span class="muted-sm">Error: ${escapeHTML(err.message)}</span></div>`;
    } finally {
      setButtonLoading(btn, false);
    }
  });

  // NLP Chatbot Controls (OneeLpuAgent UX)
  document.getElementById("btn-toggle-drawer")?.addEventListener("click", () => toggleConvDrawer());
  document.getElementById("btn-close-drawer")?.addEventListener("click", () => toggleConvDrawer(false));
  document.getElementById("conv-drawer-backdrop")?.addEventListener("click", () => toggleConvDrawer(false));

  const startFreshChat = async () => {
    AppState.streamAbort?.abort();
    stopActiveTTS();
    try {
      const res = await apiFetch("/api/v1/chat/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New Health Conversation" }),
      });
      AppState.sessionId = res.session?.session_id || `sess-${Date.now()}`;
    } catch (_) {
      AppState.sessionId = `sess-${Date.now()}`;
    }
    AppState.messages = [];
    AppState.suggestions = [...DEFAULT_SUGGESTIONS];
    AppState.userScrolledUp = false;
    renderChatMessages([]);
    renderSuggestionRail();
    toggleConvDrawer(false);
    loadSessions();
  };
  document.getElementById("btn-new-session")?.addEventListener("click", startFreshChat);
  document.getElementById("btn-drawer-new-chat")?.addEventListener("click", startFreshChat);

  document.getElementById("btn-clear-all-history")?.addEventListener("click", async () => {
    const ok = await confirmAction(
      "Clear All Saved Conversations?",
      "Delete all saved chat history from SQLite? Sensor readings and RAG documents remain untouched.",
      "Clear All"
    );
    if (!ok) return;
    try {
      await apiFetch("/api/v1/chat/sessions", { method: "DELETE" });
      stopActiveTTS();
      AppState.sessionId = `sess-${Date.now()}`;
      AppState.messages = [];
      renderChatMessages([]);
      loadSessions();
      showToast("Cleared saved conversations.", "success");
    } catch (err) {
      showToast(`Clear failed: ${err.message}`, "error");
    }
  });

  const chatFeed = document.getElementById("chat-messages");
  if (chatFeed) {
    const onScroll = () => {
      AppState.userScrolledUp = !isNearBottom(chatFeed);
      updateJumpBottomButton();
    };
    chatFeed.addEventListener("scroll", onScroll, { passive: true });
  }
  document.getElementById("btn-chat-jump-bottom")?.addEventListener("click", () => scrollChatToBottom(true));

  const chatInput = document.getElementById("chat-input");
  chatInput?.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 120)}px`;
  });
  chatInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendStreamingChat(chatInput.value);
    }
  });
  document.getElementById("chat-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    sendStreamingChat(chatInput?.value || "");
  });
  document.getElementById("btn-stop-stream")?.addEventListener("click", () => {
    AppState.streamAbort?.abort();
    stopActiveTTS();
  });

  // OneeLpuAgent Horizontal Suggestion Rail (Wheel + Pointer Drag + Arrows)
  const rail = document.getElementById("suggestion-rail");
  if (rail) {
    rail.addEventListener("scroll", updateSuggestionArrows);
    rail.addEventListener(
      "wheel",
      (e) => {
        if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
          e.preventDefault();
          rail.scrollLeft += e.deltaY * 0.9;
        }
      },
      { passive: false }
    );
    let isDown = false;
    let startX = 0;
    let scrollStart = 0;
    rail.addEventListener("mousedown", (e) => {
      isDown = true;
      startX = e.pageX;
      scrollStart = rail.scrollLeft;
    });
    window.addEventListener("mouseup", () => {
      isDown = false;
    });
    rail.addEventListener("mousemove", (e) => {
      if (!isDown) return;
      rail.scrollLeft = scrollStart - (e.pageX - startX);
    });
    document.getElementById("btn-rail-left")?.addEventListener("click", () => {
      rail.scrollBy({ left: -240, behavior: "smooth" });
    });
    document.getElementById("btn-rail-right")?.addEventListener("click", () => {
      rail.scrollBy({ left: 240, behavior: "smooth" });
    });
  }

  // Voice Buttons
  document.getElementById("btn-record-voice")?.addEventListener("click", handleMicToggle);
  document.getElementById("btn-cancel-voice")?.addEventListener("click", () => stopVoiceRecording(true));
  document.getElementById("btn-unlock-audio")?.addEventListener("click", () => unlockAudioContext());

  // Clinical NLP Lab & Projection Buttons (on RAG Tab)
  const getNlpText = () => document.getElementById("nlp-input-text")?.value.trim() || "";
  document.getElementById("btn-nlp-preprocess")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/preprocess", { text: getNlpText() })
  );
  document.getElementById("btn-nlp-classify")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/classify", { text: getNlpText(), model_type: "both" })
  );
  document.getElementById("btn-nlp-ner")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/ner", { text: getNlpText() })
  );
  document.getElementById("btn-nlp-attention")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/attention-inspect", { text: getNlpText(), layer: -1, head: 0 })
  );
  document.getElementById("btn-nlp-summarize")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/summarize", { text: getNlpText() })
  );
  document.getElementById("btn-nlp-decode")?.addEventListener("click", () =>
    runNlpEndpoint("/api/v1/nlp/generate-compare", { prompt: getNlpText(), max_new_tokens: 40 })
  );
  document.getElementById("btn-load-benchmarks")?.addEventListener("click", () => loadEvaluationBenchmarks(true));

  document.querySelectorAll("[data-proj]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-proj]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.projMethod = btn.dataset.proj;
      loadProjection(AppState.projMethod);
    });
  });

  window.addEventListener("hashchange", () => {
    const norm = normalizeViewName(window.location.hash.replace(/^#/, ""));
    if (norm !== AppState.activeView) switchView(norm, { updateHash: false });
  });
}

// ---------------------------------------------------------------------------
// Application Bootstrap (Light Mode Default)
// ---------------------------------------------------------------------------
async function bootDashboard() {
  try {
    const savedTheme = localStorage.getItem("hms_agri_theme");
    applyTheme(savedTheme === "dark" ? "dark" : "light", false);
  } catch (_) {
    applyTheme("light", false);
  }

  initEventListeners();

  // Check backend health & load optional Fish reference ID
  try {
    const [health, settingsRes] = await Promise.all([
      apiFetch("/api/v1/health"),
      apiFetch("/api/v1/settings").catch(() => null),
    ]);
    const b = document.getElementById("badge-backend");
    const dot = document.getElementById("backendDot");
    const ok = health?.status === "ok";
    if (b) b.textContent = `Backend: ${ok ? "Online" : "Degraded"}`;
    if (dot) dot.className = `badge-dot ${ok ? "online" : ""}`;

    const st = settingsRes?.settings || {};
    AppState.ttsProvider = "fish_audio";
    AppState.ttsFallbackEnabled = true;
    AppState.fishReferenceId = st.fish_tts_reference_id || "";
    if (st.default_tts_voice) AppState.ttsVoice = st.default_tts_voice;
  } catch (_) {
    const b = document.getElementById("badge-backend");
    const dot = document.getElementById("backendDot");
    if (b) b.textContent = "Backend: Offline";
    if (dot) dot.className = "badge-dot offline";
  }

  const startView = normalizeViewName(window.location.hash.replace(/^#/, ""));
  switchView(startView, { updateHash: true });
  if (startView !== "overview") refreshOverview();

  initLiveWebSocket();

  if (AppState.iotRefreshTimer) clearInterval(AppState.iotRefreshTimer);
  AppState.iotRefreshTimer = setInterval(() => {
    if (AppState.activeView === "overview") refreshOverview();
  }, 15000);
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  window.addEventListener("DOMContentLoaded", bootDashboard);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    escapeHTML,
    formatNum,
    resolveFreshnessPillClass,
    renderMarkdown,
    validateThresholdValues,
    buildGapAwareSeries,
    resolveSpeechPayload,
    resolveTtsRequestPayload,
    formatTtsProviderShortLabel,
    formatAudioTime,
    iconSVG,
    renderStreamingMarkdownSafe,
    VOICE_STATE_META,
    SmoothTokenPacer,
    StreamingVoiceSentencePacer,
    cleanMarkdownForSpeech,
    buildExplainableAlertGuidance,
    buildWellnessSuggestions,
    normalizeViewName,
  };
}
