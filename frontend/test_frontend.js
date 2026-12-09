const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const {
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
} = require("./app.js");

const htmlPath = path.join(__dirname, "index.html");
const cssPath = path.join(__dirname, "style.css");

test("escapeHTML neutralizes XSS script tags and quotes", () => {
  const dirty = `<script>alert("xss")</script>'&`;
  const clean = escapeHTML(dirty);
  assert.equal(clean.includes("<script>"), false);
  assert.equal(clean, "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;&#039;&amp;");
});

test("formatNum handles null/undefined/NaN honestly with --", () => {
  assert.equal(formatNum(null), "--");
  assert.equal(formatNum(undefined), "--");
  assert.equal(formatNum("not-a-num"), "--");
  assert.equal(formatNum(97.84, 1), "97.8");
});

test("resolveFreshnessPillClass classifies genuine hardware, manual entry, stale, offline, and empty states", () => {
  assert.equal(resolveFreshnessPillClass("LIVE"), "pill-ok");
  assert.equal(resolveFreshnessPillClass("RECENT"), "pill-ok");
  assert.equal(resolveFreshnessPillClass("USER_ENTERED"), "pill-neutral");
  assert.equal(resolveFreshnessPillClass("STALE"), "pill-caution");
  assert.equal(resolveFreshnessPillClass("OFFLINE"), "pill-crit");
  assert.equal(resolveFreshnessPillClass("NO_DATA"), "pill-neutral");
});

test("renderMarkdown safely escapes XSS while formatting bold, lists, tables, code blocks, and citations", () => {
  const md =
    "## Vitals\n- **HR**: 74 BPM [C1]\n<img src=x onerror=alert(1)>\n| Metric | Value |\n| --- | --- |\n| Pulse | 74 BPM |\n```json\n{\"ok\":true}\n```";
  const html = renderMarkdown(md);
  assert.equal(html.includes("<img"), false);
  assert.ok(html.includes("<strong>HR</strong>"));
  assert.ok(html.includes('class="inline-cite-badge"'));
  assert.ok(html.includes('class="md-table-wrap"') && html.includes("<td>74 BPM</td>"));
  assert.ok(html.includes('class="md-code-lang">json</div>'));
});

test("validateThresholdValues enforces low_critical <= low_warning <= high_warning <= high_critical", () => {
  assert.equal(
    validateThresholdValues({
      low_critical: 40,
      low_warning: 50,
      high_warning: 110,
      high_critical: 130,
      hysteresis_count: 2,
    }),
    null
  );
  const badOrder = validateThresholdValues({
    low_critical: 60,
    low_warning: 50,
    high_warning: 110,
    high_critical: 130,
    hysteresis_count: 2,
  });
  assert.ok(badOrder && badOrder.includes("cannot exceed"));
});

test("buildGapAwareSeries inserts null gap break when interval exceeds 180s", () => {
  const rows = [
    { observed_at: "2026-12-07T10:00:00Z", filtered_hr_bpm: 72 },
    { observed_at: "2026-12-07T10:10:00Z", filtered_hr_bpm: 76 },
  ];
  const out = buildGapAwareSeries(rows);
  assert.equal(out.length, 3);
  assert.equal(out[1].filtered_hr_bpm, null);
});

test("index.html enforces AgriRover 3-tab light-mode layout, OneeLpuAgent chatbot, and removes SpO2/sidebar/voice-toolbar", () => {
  const html = fs.readFileSync(htmlPath, "utf-8");
  assert.ok(html.includes("AI Powered Health Intilligence System"));
  assert.match(html, /<html[^>]+data-theme="light"/);
  assert.match(html, /<meta\s+name="color-scheme"\s+content="light dark"/);
  assert.match(html, /data-theme-choice="light"/);
  assert.match(html, /data-theme-choice="dark"/);

  // Removed legacy elements (no sidebar, no standalone alerts/system/settings pages, no SpO2, no voice config bar)
  assert.equal(/id="app-sidebar"|id="view-system"|id="view-alerts"|id="val-spo2"|id="tts-provider-segmented"/i.test(html), false);
  assert.equal(/spo2/i.test(html), false, "SpO2 must be completely absent from index.html");

  for (const dlg of ["manual-dialog", "upload-dialog", "thresh-dialog", "confirm-dialog"]) {
    assert.ok(html.includes(`<dialog id="${dlg}"`), `Missing dialog ${dlg}`);
  }
  assert.equal(html.includes('role="dialog"'), false);
  assert.ok(html.includes('role="switch"'), "Expected accessible pill toggle switches");

  for (const id of [
    "global-top-progress",
    "iotFeedBar",
    "iotLiveValues",
    "iotChipHr",
    "iotChipSkin",
    "iotChipRoom",
    "iotChipHum",
    "iotChipAlerts",
    "view-overview",
    "view-assistant",
    "view-knowledge",
    "dashboardGrid",
    "leftPanel",
    "panelResizer",
    "rightColumn",
    "val-hr",
    "val-skin-temp",
    "val-amb-temp",
    "val-amb-hum",
    "btn-log-slider-reading",
    "alerts-list",
    "analytics-grid",
    "vitals-chart",
    "chat-messages",
    "chat-thinking-bar",
    "btn-chat-jump-bottom",
    "suggestion-rail",
    "floating-voice-bar",
    "btn-record-voice",
    "btn-send-chat",
    "conv-drawer",
    "sessions-list",
    "rag-search-form",
    "documents-tbody",
    "nlp-input-text",
    "benchmarks-container",
    "embedding-proj-chart",
    "floating-tooltip",
    "toast-region",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing DOM id="${id}"`);
  }

  assert.equal(normalizeViewName("overview"), "overview");
  assert.equal(normalizeViewName("alerts"), "overview");
  assert.equal(normalizeViewName("assistant"), "assistant");
  assert.equal(normalizeViewName("knowledge"), "knowledge");
  assert.equal(normalizeViewName("diagnostics"), "knowledge");
  assert.equal(normalizeViewName("settings"), "knowledge");
});

test("style.css has balanced braces, light-dark tokens, AgriRover grid, and OneeLpuAgent zero-CLS voice bar", () => {
  const css = fs.readFileSync(cssPath, "utf-8");
  let depth = 0;
  for (const ch of css) {
    if (ch === "{") depth++;
    else if (ch === "}") depth--;
    assert.ok(depth >= 0, "Unexpected closing brace in style.css");
  }
  assert.equal(depth, 0, "Unclosed CSS block in style.css");
  assert.ok(css.includes(".iot-feed-bar"), "Expected AgriRover .iot-feed-bar styles");
  assert.ok(css.includes(".main-grid"), "Expected AgriRover .main-grid styles");
  assert.ok(css.includes("height: calc(100dvh - 108px)"), "Expected viewport-locked fixed-left / scrollable-right grid");
  assert.ok(css.includes(".sensor-grid"), "Expected AgriRover 2x2 .sensor-grid styles");
  assert.ok(css.includes(".alert-explain-why"), "Expected explainable alert card styles");
  assert.ok(css.includes(".wellness-suggestions-box"), "Expected wellness suggestions styles");
  assert.ok(css.includes(".onee-voice-bar"), "Expected OneeLpuAgent floating .onee-voice-bar styles");
  assert.ok(css.includes(".skeleton-card"), "Expected .skeleton-card styles");
  assert.ok(css.includes(".toggle-switch"), "Expected .toggle-switch styles");
  assert.ok(css.includes(".floating-tooltip"), "Expected .floating-tooltip portal styles");
  assert.ok(css.includes("color-scheme: light dark"), "Missing root color-scheme");
  assert.ok(css.includes("light-dark("), "Missing light-dark() adaptive tokens");
  assert.ok(css.includes("@starting-style"), "Missing @starting-style entry animations");
  assert.ok(css.includes("transition-behavior: allow-discrete"), "Missing discrete transition support");
  assert.ok(css.includes("view-transition-name: main-view"), "Missing SPA page view transition rules");
});

test("StreamingVoiceSentencePacer emits Sentence 1 immediately mid-stream and strips Markdown tables", () => {
  const sentences = [];
  const pacer = new StreamingVoiceSentencePacer({
    executionId: "msg-1",
    firstSentenceMinLength: 14,
    minSentenceLength: 24,
    onSentence: (s) => sentences.push(s),
  });

  pacer.push("Your resting heart rate is 74 BPM [C1]. ");
  assert.equal(sentences.length, 1, "Sentence 1 must emit immediately before Sentence 2 arrives");
  assert.equal(sentences[0], "Your resting heart rate is 74 beats per minute.");

  pacer.push("\n| Metric | Value |\n| --- | --- |\n| Pulse | 74 |\n");
  pacer.push("Ambient temperature at 24°C is comfortable.");
  pacer.finish();

  assert.equal(sentences.length, 2);
  assert.equal(sentences[1], "Ambient temperature at 24 degrees Celsius is comfortable.");
  assert.equal(cleanMarkdownForSpeech("| Col1 | Col2 |\n| --- | --- |"), "");
});

test("buildExplainableAlertGuidance and buildWellnessSuggestions provide clear physiological explanations and actionable steps", () => {
  const hrGuide = buildExplainableAlertGuidance({
    title: "High Heart Rate (118 BPM)",
    metric_name: "heart_rate_bpm",
    severity: "WARNING",
  });
  assert.ok(hrGuide.why.length > 20);
  assert.ok(Array.isArray(hrGuide.suggestions) && hrGuide.suggestions.length >= 2);
  assert.ok(hrGuide.chatPrompt.includes("High Heart Rate"));

  const skinGuide = buildExplainableAlertGuidance({
    title: "High Skin Surface IR Temp (38.4 C)",
    metric_name: "skin_surface_temp_c",
    severity: "CRITICAL",
  });
  assert.ok(skinGuide.why.toLowerCase().includes("skin"));
  assert.ok(skinGuide.suggestions.some((s) => s.toLowerCase().includes("thermometer")));

  const tips = buildWellnessSuggestions({
    filtered_hr_bpm: 112,
    filtered_skin_temp_c: 33.8,
    ambient_temp_c: 32.0,
    ambient_humidity_pct: 75,
  });
  assert.ok(tips.length >= 2);
  assert.ok(tips[0].includes("112 BPM"));
});

test("resolveSpeechPayload and resolveTtsRequestPayload default to fish_audio", () => {
  const readyMsg = {
    content: "## Markdown\n**Heart rate**: 74 BPM",
    speech_summary: "Your heart rate is 74 beats per minute.",
    speech_summary_status: "ready",
  };
  assert.deepEqual(resolveSpeechPayload(readyMsg), {
    text: "Your heart rate is 74 beats per minute.",
    exact_text: true,
  });
  const defaultReq = resolveTtsRequestPayload(readyMsg, {});
  assert.equal(defaultReq.provider, "fish_audio");
  assert.equal(formatTtsProviderShortLabel("fish_audio", "s3-pro"), "Fish Audio (s3-pro)");
  assert.equal(formatTtsProviderShortLabel("groq"), "Groq Orpheus");
});

test("SmoothTokenPacer streams prose before atomic table lines without leaking partial pipes", () => {
  const emitted = [];
  const pacer = new SmoothTokenPacer((txt) => emitted.push(txt), { intervalMs: 5 });
  pacer.enqueue("Overview:\n| Metric | Value |\n| --- | --- |\n| HR | 72");
  pacer._tick();
  pacer._tick();
  pacer._tick();
  pacer._tick();
  assert.equal(emitted.some((snap) => snap.endsWith("| HR | 72")), false);
  pacer.enqueue(" BPM |\n");
  const finalTxt = pacer.flushNow();
  assert.equal(finalTxt, "Overview:\n| Metric | Value |\n| --- | --- |\n| HR | 72 BPM |\n");
  pacer.abort();
});

test("formatAudioTime formats playback seconds into m:ss", () => {
  assert.equal(formatAudioTime(0), "0:00");
  assert.equal(formatAudioTime(9), "0:09");
  assert.equal(formatAudioTime(75.8), "1:15");
});

test("zero Unicode em dashes in frontend assets and docs, unified SVG icons, and safe streaming markdown", () => {
  const jsPath = path.join(__dirname, "app.js");
  const readmePath = path.join(__dirname, "..", "README.md");
  const apiRefPath = path.join(__dirname, "..", "docs", "API_REFERENCE.md");
  for (const fp of [htmlPath, cssPath, jsPath, readmePath, apiRefPath]) {
    const content = fs.readFileSync(fp, "utf-8");
    assert.equal(content.includes("\u2014"), false, `Unexpected em dash found in ${path.basename(fp)}`);
  }
  const svg = iconSVG("play", 14);
  assert.ok(svg.startsWith("<svg") && svg.includes('width="14"'));
  const unclosedFence = "Here is code:\n```json\n{\"hr\": 74}";
  assert.ok(renderStreamingMarkdownSafe(unclosedFence).includes("<pre><code>"));
  const partialTable = "| Metric | Value |\n| --- | --- |\n| HR | 74";
  assert.equal(renderStreamingMarkdownSafe(partialTable).includes("| 74"), false);
  for (const key of [
    "idle",
    "listening",
    "transcribing",
    "thinking",
    "executing_tool",
    "generating_speech",
    "playing_audio",
    "playback_blocked",
    "failed",
  ]) {
    assert.ok(VOICE_STATE_META[key], `Missing VOICE_STATE_META.${key}`);
  }
});

test("Health Vision isolated UI assets have balanced braces, zero em dashes, and required DOM ids", () => {
  const html = fs.readFileSync(htmlPath, "utf-8");
  const visionCssPath = path.join(__dirname, "vision.css");
  const visionJsPath = path.join(__dirname, "vision.js");
  const visionDocPath = path.join(__dirname, "..", "docs", "VISION_AND_WELLNESS_SUBSYSTEM.md");

  for (const fp of [visionCssPath, visionJsPath, visionDocPath]) {
    const content = fs.readFileSync(fp, "utf-8");
    assert.equal(content.includes("\u2014"), false, `Unexpected em dash in ${path.basename(fp)}`);
  }

  const vcss = fs.readFileSync(visionCssPath, "utf-8");
  let depth = 0;
  for (const ch of vcss) {
    if (ch === "{") depth++;
    else if (ch === "}") depth--;
    assert.ok(depth >= 0, "Unexpected closing brace in vision.css");
  }
  assert.equal(depth, 0, "Unclosed CSS block in vision.css");

  assert.equal(normalizeViewName("vision"), "vision");
  for (const id of [
    "view-vision",
    "v-consent-camera",
    "v-consent-facial",
    "v-consent-temporal",
    "v-consent-drowsy",
    "btn-vision-pause",
    "btn-vision-wipe",
    "vision-esp32-img",
    "vision-upload-preview",
    "vision-webcam-video",
    "vision-overlay-canvas",
    "btn-vision-start-webcam",
    "btn-vision-stop-webcam",
    "btn-vision-capture-frame",
    "btn-vision-analyze-upload",
    "btn-vision-run-workflow",
    "vision-recs-list",
    "vision-trend-chart",
    "vision-models-grid",
    "btn-vision-pause-infer",
    "v-ov-box",
    "v-ov-eyes",
    "v-ov-expr",
    "v-ov-conf",
    "v-ov-gradcam",
    "v-ov-mirror",
    "vision-telemetry-bar",
    "v-analysis-select",
    "v-gradcam-class-select",
    "btn-vision-compute-gradcam",
    "btn-vision-ask-assistant",
    "v-gradcam-opacity",
    "vision-artifacts-grid",
    "vision-eye-inspector",
    "vision-stages-list",
    "vision-multimodal-panel",
    "v-mm-briefing",
    "v-mm-alerts-list",
    "v-mm-suggestions-list",
    "v-mm-rag-list",
    "btn-vision-open-rag",
    "btn-vision-ask-mm",
    "onee-companion-panel",
    "onee-avatar-stage",
    "onee-avatar-mount",
    "onee-status-pill",
    "onee-chat-feed",
    "onee-chat-form",
    "onee-chat-input",
    "btn-onee-mic",
    "v-onee-proactive-voice",
    "v-onee-quiet-mode",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing Health Vision DOM id="${id}"`);
  }
});
