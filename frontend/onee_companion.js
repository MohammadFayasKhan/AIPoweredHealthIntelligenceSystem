/* ============================================================================
   ONEE AI WELLNESS COMPANION CONTROLLER (v3 - Lively Zero-Delay Voice Agent)
   Mirrors the main NLP Chatbot & Voice Assistant architecture:
     - POST /api/v1/chat/stream ({ query, session_id, history, max_tool_calls: 4 })
     - StreamingVoiceSentencePacer + prefetched POST /api/v1/voice/synthesize
       using direct HTMLAudio playback (100% reliable in Safari) + smooth cadence mouth/ring pulse
     - Circular 3-state Mic Button (#btn-onee-mic: idle mic / listening stop / speaking interrupt)
       with 1.3s VAD silence auto-stop & zero-delay auto-send -> Groq Whisper STT
     - Dynamic time-of-day greeting, contextual follow-up chips, and 6-agent proactive suggestions.
   ============================================================================ */
(function () {
  "use strict";

  const STATE_META = {
    idle: { anim: "idle", label: "Ready", sub: "Idle · Ready to talk" },
    greeting: { anim: "happy", label: "Welcome", sub: "Saying hello..." },
    observing: { anim: "curious", label: "Observing", sub: "Watching consented cues" },
    listening: { anim: "listening", label: "Listening", sub: "Listening... auto-sends on pause" },
    thinking: { anim: "thinking", label: "Thinking", sub: "Understanding your question..." },
    tool: { anim: "searching", label: "Checking", sub: "Checking observations & guides..." },
    processing: { anim: "working", label: "Responding", sub: "Preparing response..." },
    speaking: { anim: "happy", label: "Speaking", sub: "Speaking via Fish Audio (tap mic to interrupt)" },
    suggestion: { anim: "excited", label: "Suggestion", sub: "Optional wellness suggestion" },
    paused: { anim: "sleeping", label: "Paused", sub: "Companion paused" },
    unavailable: { anim: "sad", label: "Unavailable", sub: "Assistant offline" },
  };

  const CompanionState = {
    initialized: false,
    greetedOnSession: false,
    avatarInstance: null,
    avatarDef: null,
    currentState: "idle",
    activeAnim: "idle",
    proactiveVoice: true,
    quietMode: false,
    paused: false,
    micPermitted: false,
    globalUnlockWired: false,
    audioCtx: null,
    audioUnlocked: false,
    speaking: false,
    listening: false,
    busyStreaming: false,
    sessionId: `onee-companion-${Date.now()}`,
    history: [],
    mediaRecorder: null,
    recordedChunks: [],
    micStream: null,
    vadTimer: null,
    vadCtx: null,
    speechAbort: null,
    speechQueue: [],
    speechDraining: false,
    activeAudio: null,
    activeAudioUrl: null,
    pulseRafId: null,
    spokenRunIds: new Set(),
    lastProactiveSpokenAt: 0,
    lastProactiveByAction: new Map(),
    proactivePhraseSeq: 0,
    pendingAudioSentences: [],
  };

  function isVisionViewActive() {
    if (typeof window !== "undefined" && typeof window.getActiveViewName === "function") {
      return window.getActiveViewName() === "vision";
    }
    const panel = el("view-vision");
    return Boolean(panel && !panel.hidden);
  }

  function installGlobalAudioUnlock() {
    if (CompanionState.globalUnlockWired || typeof document === "undefined") return;
    CompanionState.globalUnlockWired = true;
    const onFirstGesture = async () => {
      await unlockCompanionAudio();
      if (!isVisionViewActive()) return;
      el("btn-onee-unlock-audio")?.classList.add("hidden");
      const pending = CompanionState.pendingAudioSentences.splice(0);
      if (pending.length && CompanionState.proactiveVoice && !CompanionState.quietMode && !CompanionState.paused) {
        pending.forEach((s) => enqueueSentenceSpeech(s));
      }
    };
    document.addEventListener("pointerdown", onFirstGesture, { once: true, passive: true });
    document.addEventListener("keydown", onFirstGesture, { once: true, passive: true });
  }

  async function syncMicPermissionOnLoad() {
    try {
      const saved = typeof localStorage !== "undefined" ? localStorage.getItem("health_mic_permission_granted") === "1" : false;
      CompanionState.micPermitted = saved;
      if (navigator.permissions && typeof navigator.permissions.query === "function") {
        const st = await navigator.permissions.query({ name: "microphone" });
        const applyPerm = () => {
          const granted = st.state === "granted";
          CompanionState.micPermitted = granted;
          try {
            if (granted) localStorage.setItem("health_mic_permission_granted", "1");
            else if (st.state === "denied") localStorage.setItem("health_mic_permission_granted", "0");
          } catch (_) { }
          const btnMic = el("btn-onee-mic");
          if (btnMic && !CompanionState.listening && !CompanionState.speaking) {
            btnMic.title = granted
              ? "Microphone permission saved · Tap to speak (auto-sends on pause)"
              : "Tap to speak (auto-sends when you pause)";
          }
        };
        applyPerm();
        st.onchange = applyPerm;
      }
    } catch (_) { }
  }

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

  function cleanForVoice(text) {
    if (typeof cleanMarkdownForSpeech === "function") return cleanMarkdownForSpeech(text);
    return String(text || "")
      .replace(/\[C\d+\]/g, "")
      .replace(/[*_`#>]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function getTimeGreeting() {
    const h = new Date().getHours();
    let idx = 0;
    try {
      idx = Number(localStorage.getItem("onee_greet_seq") || "0");
      localStorage.setItem("onee_greet_seq", String((idx + 1) % 100));
    } catch (_) { }

    let pool;
    if (h >= 5 && h < 12) {
      pool = [
        "Good morning! I'm Onee. How are you feeling as you kick off the day?",
        "Morning! Good to see you here. Want a quick wellness look or an easy stretch to start?",
        "Hey there, good morning! How's your energy looking so far today?",
      ];
    } else if (h >= 12 && h < 17) {
      pool = [
        "Good afternoon! I'm Onee - how's your focus and energy holding up right now?",
        "Hey, good afternoon! Need a brief eye break, a hydration check, or just someone to check in with?",
        "Welcome back this afternoon! How are you feeling at your desk so far?",
      ];
    } else if (h >= 17 && h < 22) {
      pool = [
        "Good evening! I'm Onee. How are you holding up after today's stretch?",
        "Hey, good evening! Want to glance at your current wellness cues or take a short breather?",
        "Evening! Glad you checked in. Let me know how you're feeling or tap the mic anytime.",
      ];
    } else {
      pool = [
        "Hey, it's getting late tonight! How are your eyes and energy holding up right now?",
        "Working late tonight? I'm Onee - we can take a quick calming break whenever you need one.",
        "Hi there! Late hours can creep up on your eyes. Want a quick check-in or wind-down tip?",
      ];
    }
    return pool[idx % pool.length];
  }

  function sanitizeAvatarDefinition(data) {
    try {
      const clone = JSON.parse(JSON.stringify(data));
      if (clone?.body?.primary) {
        for (const k of ["morphRoundness", "tipRoundness", "baseRoundness"]) {
          if (typeof clone.body.primary[k] === "number") {
            clone.body.primary[k] = Math.min(1, Math.max(0, clone.body.primary[k]));
          }
        }
      }
      return clone;
    } catch (_) {
      return data;
    }
  }

  async function unlockCompanionAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC && !CompanionState.audioCtx) {
        CompanionState.audioCtx = new AC();
      }
      if (CompanionState.audioCtx && CompanionState.audioCtx.state === "suspended") {
        await CompanionState.audioCtx.resume();
      }
      CompanionState.audioUnlocked = true;
    } catch (_) { }
  }

  function showCompanionVoiceBar(visible, text, canStop = true) {
    const bar = el("onee-comp-voice-bar");
    const txt = el("onee-comp-voice-text");
    const cancelBtn = el("btn-onee-cancel-voice");
    if (!bar) return;
    bar.classList.toggle("is-visible", Boolean(visible));
    if (txt && text) txt.textContent = text;
    if (cancelBtn) cancelBtn.classList.toggle("hidden", !canStop);
  }

  function updateMicVisualState() {
    const btnMic = el("btn-onee-mic");
    if (!btnMic) return;
    btnMic.classList.toggle("is-recording", CompanionState.listening);
    btnMic.classList.toggle("is-speaking", CompanionState.speaking && !CompanionState.listening);
    btnMic.setAttribute(
      "aria-label",
      CompanionState.listening
        ? "Stop listening and send"
        : CompanionState.speaking
          ? "Interrupt Onee and speak"
          : "Speak to Onee"
    );
  }

  function setCompanionState(stateKey, customSub, pokeGesture) {
    const meta = STATE_META[stateKey] || STATE_META.idle;
    CompanionState.currentState = stateKey;
    updateMicVisualState();

    const pill = el("onee-status-pill");
    const sub = el("onee-avatar-substate");
    const stage = el("onee-avatar-stage");
    if (pill) {
      pill.textContent = meta.label;
      pill.className =
        stateKey === "speaking" || stateKey === "listening" || stateKey === "suggestion" || stateKey === "greeting"
          ? "pill pill-ok"
          : stateKey === "paused" || stateKey === "unavailable"
            ? "pill pill-caution"
            : "pill pill-neutral";
    }
    if (sub) sub.textContent = customSub || meta.sub;
    if (stage) {
      stage.dataset.state = stateKey;
      stage.classList.toggle("is-speaking", stateKey === "speaking");
      stage.classList.toggle("is-listening", stateKey === "listening");
      stage.classList.toggle(
        "is-thinking",
        stateKey === "thinking" || stateKey === "tool" || stateKey === "processing"
      );
    }

    const inst = CompanionState.avatarInstance;
    if (inst) {
      try {
        if (CompanionState.activeAnim !== meta.anim && typeof inst.setState === "function") {
          inst.setState(meta.anim);
          CompanionState.activeAnim = meta.anim;
        }
        if (typeof inst.setMuted === "function") {
          inst.setMuted(stateKey === "paused" || stateKey === "unavailable");
        }
        if (typeof inst.poke === "function") {
          if (pokeGesture) inst.poke(pokeGesture);
          else if (stateKey === "suggestion" || stateKey === "greeting") inst.poke("bounce");
          else if (stateKey === "speaking") inst.poke("nod");
        }
      } catch (_) { }
    }
  }

  function renderFollowupChips(items) {
    const wrap = el("onee-quick-row");
    if (!wrap) return;
    const wellnessDefaults = [
      "Guide me through calm 2-minute box breathing",
      "What wellness alerts or cues are active?",
      "Check my eye openness & wellness tips",
    ];
    const clean = Array.isArray(items) ? items.filter(Boolean) : [];
    const hasWellness = clean.some((s) =>
      /breath|wellness|eye|observation|break|posture|sleep|relax|tired/i.test(s)
    );
    const list = clean.length && hasWellness ? clean.slice(0, 3) : wellnessDefaults;
    wrap.innerHTML = list
      .map((txt) => `<button type="button" class="btn btn-xs btn-surface onee-quick-chip" data-prompt="${esc(txt)}">${esc(txt)}</button>`)
      .join("");
  }

  async function mountOneeAvatar() {
    const mount = el("onee-avatar-mount");
    if (!mount || CompanionState.avatarInstance) return;
    if (!window.OneeAvatarWeb || typeof window.OneeAvatarWeb.createAvatar !== "function") {
      mount.innerHTML = '<div class="muted-sm">Onee avatar runtime unavailable.</div>';
      return;
    }

    try {
      const resp = await fetch("/static/vendor/onee.avatar.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const raw = await resp.json();
      CompanionState.avatarDef = sanitizeAvatarDefinition(raw);

      mount.innerHTML = "";
      const instance = window.OneeAvatarWeb.createAvatar(mount, {
        character: CompanionState.avatarDef,
        state: "idle",
        followPointer: true,
        settleAfterMs: 0,
        size: "100%",
        ariaLabel: "Onee interactive wellness companion avatar",
      });
      CompanionState.avatarInstance = instance;
      CompanionState.activeAnim = "idle";

      const stage = el("onee-avatar-stage");
      if (stage) {
        stage.style.cursor = "pointer";
        stage.title = "Click Onee to greet or interrupt";
        stage.addEventListener("click", () => {
          unlockCompanionAudio();
          try {
            if (typeof instance.poke === "function") instance.poke("bounce");
          } catch (_) { }
          if (!CompanionState.paused && !CompanionState.busyStreaming && !CompanionState.speaking) {
            const greet = getTimeGreeting();
            appendCompanionMessage("assistant", greet, "Wellness Companion greeting");
            setCompanionState("greeting", "Saying hello...", "bounce");
            if (!CompanionState.quietMode) enqueueSentenceSpeech(greet);
          }
        });
      }
    } catch (err) {
      mount.innerHTML = `<div class="muted-sm">Avatar unavailable (${esc(err.message)})</div>`;
    }
  }

  function seedInitialGreeting() {
    if (CompanionState.greetedOnSession) return;
    CompanionState.greetedOnSession = true;
    const feed = el("onee-chat-feed");
    if (feed) feed.innerHTML = "";
    const greet = getTimeGreeting();
    appendCompanionMessage("assistant", greet, "Ready when you are · Tap Speak or pick a prompt below");
    renderFollowupChips();
  }

  function appendCompanionMessage(role, text, metaNote) {
    const feed = el("onee-chat-feed");
    if (!feed) return null;
    const msgEl = document.createElement("div");
    msgEl.className = `onee-comp-msg is-${role}`;
    const rendered =
      role === "assistant" && typeof renderMarkdown === "function"
        ? renderMarkdown(text || "")
        : esc(text || "");
    msgEl.innerHTML = `
      <div class="onee-comp-msg-head">
        <strong>${role === "user" ? "You" : "Onee"}</strong>
        <span class="muted-sm">${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
      </div>
      <div class="onee-comp-msg-body">${rendered}</div>
      ${metaNote ? `<div class="onee-comp-msg-meta">${esc(metaNote)}</div>` : ""}
    `;
    feed.appendChild(msgEl);
    feed.scrollTop = feed.scrollHeight;
    return msgEl;
  }

  function startSpeechCadencePulse() {
    if (CompanionState.pulseRafId) cancelAnimationFrame(CompanionState.pulseRafId);
    const stage = el("onee-avatar-stage");
    if (!stage) return;
    let lastNod = performance.now();
    const tick = (now) => {
      if (!CompanionState.speaking) {
        stage.style.setProperty("--onee-amp", "0");
        CompanionState.pulseRafId = null;
        return;
      }
      // Smooth multi-harmonic vocal cadence envelope (Safari-safe, zero WebAudio muting)
      const t = now * 0.008;
      const env = 0.35 + 0.35 * Math.abs(Math.sin(t)) + 0.2 * Math.abs(Math.sin(t * 2.3 + 0.7));
      stage.style.setProperty("--onee-amp", Math.min(1, env).toFixed(3));
      if (now - lastNod > 1800 && CompanionState.avatarInstance?.poke) {
        lastNod = now;
        try {
          CompanionState.avatarInstance.poke("nod");
        } catch (_) { }
      }
      CompanionState.pulseRafId = requestAnimationFrame(tick);
    };
    CompanionState.pulseRafId = requestAnimationFrame(tick);
  }

  function stopSpeaking(keepState = false) {
    if (CompanionState.pulseRafId) {
      cancelAnimationFrame(CompanionState.pulseRafId);
      CompanionState.pulseRafId = null;
    }
    const stage = el("onee-avatar-stage");
    if (stage) stage.style.setProperty("--onee-amp", "0");

    if (CompanionState.speechAbort) {
      try {
        CompanionState.speechAbort.abort();
      } catch (_) { }
      CompanionState.speechAbort = null;
    }
    CompanionState.speechQueue.forEach((item) => {
      item.fetchPromise?.then((u) => u && URL.revokeObjectURL(u)).catch(() => { });
    });
    CompanionState.speechQueue = [];
    CompanionState.speechDraining = false;

    if (CompanionState.activeAudio) {
      try {
        CompanionState.activeAudio.pause();
        CompanionState.activeAudio.src = "";
      } catch (_) { }
      CompanionState.activeAudio = null;
    }
    if (CompanionState.activeAudioUrl) {
      try {
        URL.revokeObjectURL(CompanionState.activeAudioUrl);
      } catch (_) { }
      CompanionState.activeAudioUrl = null;
    }
    CompanionState.speaking = false;
    updateMicVisualState();
    showCompanionVoiceBar(false);
    el("btn-onee-stop-speak")?.classList.add("hidden");
    if (!keepState && !CompanionState.listening && !CompanionState.busyStreaming) {
      setCompanionState(CompanionState.paused ? "paused" : "idle");
    }
  }

  function enqueueSentenceSpeech(sentence) {
    if (CompanionState.quietMode || CompanionState.paused) return;
    if (!isVisionViewActive()) return;
    if (typeof window.stopActiveTTS === "function") {
      window.stopActiveTTS();
    }
    const clean = cleanForVoice(sentence);
    if (!clean || clean.length < 3) return;

    if (!CompanionState.speechAbort) {
      CompanionState.speechAbort = new AbortController();
    }
    const signal = CompanionState.speechAbort.signal;

    const provider =
      typeof normalizeTtsProvider === "function" && window.AppState?.ttsProvider
        ? normalizeTtsProvider(window.AppState.ttsProvider)
        : "fish_audio";

    const reqBody = {
      text: clean.slice(0, 550),
      provider,
      voice: window.AppState?.ttsVoice || "troy",
      language:
        window.AppState?.ttsLanguage && window.AppState.ttsLanguage !== "auto"
          ? window.AppState.ttsLanguage
          : "en",
      exact_text: true,
      fallback_enabled: true,
    };
    if (provider === "fish_audio" && window.AppState?.fishReferenceId) {
      reqBody.reference_id = window.AppState.fishReferenceId;
    }

    const fetchPromise = fetch("/api/v1/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
      signal,
    })
      .then(async (resp) => {
        if (!resp.ok) return null;
        const blob = await resp.blob();
        if (!blob || blob.size < 64) return null;
        return URL.createObjectURL(blob);
      })
      .catch(() => null);

    CompanionState.speechQueue.push({ text: clean, fetchPromise });
    if (!CompanionState.speechDraining) {
      drainSpeechQueue();
    }
  }

  async function drainSpeechQueue() {
    if (CompanionState.speechDraining) return;
    CompanionState.speechDraining = true;

    while (
      CompanionState.speechQueue.length > 0 &&
      !CompanionState.quietMode &&
      !CompanionState.paused &&
      isVisionViewActive()
    ) {
      const item = CompanionState.speechQueue.shift();
      const blobUrl = await item.fetchPromise;
      if (!blobUrl) continue;
      if (!isVisionViewActive()) {
        try { URL.revokeObjectURL(blobUrl); } catch (_) { }
        break;
      }

      const played = await new Promise((resolve) => {
        // Pure HTML5 Audio playback (same proven path as StreamingTTSQueue; zero Safari WebAudio muting)
        const audio = new Audio(blobUrl);
        CompanionState.activeAudio = audio;
        CompanionState.activeAudioUrl = blobUrl;

        const finish = (ok) => {
          URL.revokeObjectURL(blobUrl);
          if (CompanionState.activeAudio === audio) CompanionState.activeAudio = null;
          if (CompanionState.activeAudioUrl === blobUrl) CompanionState.activeAudioUrl = null;
          resolve(ok);
        };
        audio.onended = () => finish(true);
        audio.onerror = () => finish(false);
        audio
          .play()
          .then(() => {
            CompanionState.audioUnlocked = true;
            CompanionState.speaking = true;
            el("btn-onee-unlock-audio")?.classList.add("hidden");
            el("btn-onee-stop-speak")?.classList.remove("hidden");
            showCompanionVoiceBar(true, "Speaking balanced summary via Fish Audio... (tap mic to interrupt)", true);
            setCompanionState("speaking", "Speaking via Fish Audio (tap mic to interrupt)");
            startSpeechCadencePulse();
          })
          .catch((err) => {
            if (err?.name === "NotAllowedError") {
              CompanionState.pendingAudioSentences.push(item.text);
              el("btn-onee-unlock-audio")?.classList.remove("hidden");
              setCompanionState("idle", "Click Enable Audio to hear Onee");
            }
            finish(false);
          });
      });

      if (!played && CompanionState.pendingAudioSentences.length > 0) {
        break;
      }
    }

    CompanionState.speechDraining = false;
    CompanionState.speaking = false;
    updateMicVisualState();
    showCompanionVoiceBar(false);
    if (CompanionState.pulseRafId) {
      cancelAnimationFrame(CompanionState.pulseRafId);
      CompanionState.pulseRafId = null;
    }
    const stage = el("onee-avatar-stage");
    if (stage) stage.style.setProperty("--onee-amp", "0");
    el("btn-onee-stop-speak")?.classList.add("hidden");
    if (
      !CompanionState.busyStreaming &&
      !CompanionState.listening &&
      !CompanionState.paused &&
      CompanionState.pendingAudioSentences.length === 0
    ) {
      setCompanionState("idle");
    }
  }

  async function sendCompanionPrompt(userText) {
    const q = String(userText || "").trim();
    if (!q || CompanionState.busyStreaming || CompanionState.paused) return;

    await unlockCompanionAudio();
    stopSpeaking(true);
    CompanionState.busyStreaming = true;

    const priorHistory = CompanionState.history.slice(-8);
    appendCompanionMessage("user", q);
    CompanionState.history.push({ role: "user", content: q });
    setCompanionState("thinking", "Understanding your intent...");

    const msgEl = appendCompanionMessage("assistant", "...");
    const bodyEl = msgEl ? msgEl.querySelector(".onee-comp-msg-body") : null;
    let renderedText = "";
    let fullAnswer = "";
    let donePayload = null;
    let firstToken = false;

    const smoothPacer =
      typeof SmoothTokenPacer === "function"
        ? new SmoothTokenPacer((displayedText) => {
            if (bodyEl) {
              bodyEl.innerHTML =
                typeof renderMarkdown === "function" ? renderMarkdown(displayedText) : esc(displayedText);
            }
            const feed = el("onee-chat-feed");
            if (feed) feed.scrollTop = feed.scrollHeight;
          })
        : null;

    try {
      const res = await fetch("/api/v1/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q.slice(0, 3500),
          session_id: CompanionState.sessionId,
          history: priorHistory,
          max_tool_calls: 4,
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`Assistant HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";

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
            CompanionState.sessionId = evt.data.session_id;
          } else if (evt.type === "activity" && evt.data?.title) {
            if (!firstToken) setCompanionState("tool", evt.data.title);
          } else if (evt.type === "token" && typeof evt.data === "string") {
            if (!firstToken) {
              firstToken = true;
              setCompanionState("processing", "Streaming response...");
            }
            fullAnswer += evt.data;
            if (smoothPacer) {
              smoothPacer.enqueue(evt.data);
            } else {
              renderedText = fullAnswer;
              if (bodyEl) {
                bodyEl.innerHTML =
                  typeof renderMarkdown === "function" ? renderMarkdown(renderedText) : esc(renderedText);
              }
              const feed = el("onee-chat-feed");
              if (feed) feed.scrollTop = feed.scrollHeight;
            }
          } else if (evt.type === "suggestions" && Array.isArray(evt.data)) {
            renderFollowupChips(evt.data);
          } else if (evt.type === "done" && evt.data) {
            donePayload = evt.data;
          } else if (evt.type === "error") {
            throw new Error(evt.data?.message || "Assistant stream error");
          }
        }
      }

      if (smoothPacer) smoothPacer.flushNow();

      if (donePayload) {
        CompanionState.sessionId = donePayload.session_id || CompanionState.sessionId;
        if (donePayload.answer) {
          fullAnswer = donePayload.answer;
          if (bodyEl) {
            bodyEl.innerHTML =
              typeof renderMarkdown === "function" ? renderMarkdown(fullAnswer) : esc(fullAnswer);
          }
        }
        if (Array.isArray(donePayload.suggestions) && donePayload.suggestions.length) {
          renderFollowupChips(donePayload.suggestions);
        }
        // Speak ONLY the balanced 2-sentence speech_summary (never read the full Markdown essay aloud)
        if (!CompanionState.quietMode) {
          const balancedSpoken =
            donePayload.speech_summary_status === "ready" && donePayload.speech_summary
              ? donePayload.speech_summary
              : cleanForVoice(fullAnswer).slice(0, 260);
          if (balancedSpoken) {
            showCompanionVoiceBar(true, "Preparing Fish Audio voice...", true);
            enqueueSentenceSpeech(balancedSpoken);
          }
        }
      }
      if (fullAnswer) {
        CompanionState.history.push({ role: "assistant", content: fullAnswer });
      }
      if (!CompanionState.speaking && !CompanionState.speechDraining && CompanionState.speechQueue.length === 0) {
        setCompanionState("idle", "Ready");
      }
    } catch (err) {
      if (smoothPacer) smoothPacer.abort();
      showCompanionVoiceBar(false);
      if (bodyEl) bodyEl.textContent = `Sorry, I could not reach the assistant right now (${err.message}).`;
      setCompanionState("unavailable", "Assistant offline");
    } finally {
      CompanionState.busyStreaming = false;
    }
  }

  function cleanupCompanionMic() {
    if (CompanionState.vadTimer) {
      clearInterval(CompanionState.vadTimer);
      CompanionState.vadTimer = null;
    }
    if (CompanionState.vadCtx) {
      try {
        CompanionState.vadCtx.close();
      } catch (_) { }
      CompanionState.vadCtx = null;
    }
    if (CompanionState.micStream) {
      CompanionState.micStream.getTracks().forEach((t) => t.stop());
      CompanionState.micStream = null;
    }
    CompanionState.listening = false;
    updateMicVisualState();
  }

  function startCompanionVAD(stream) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      CompanionState.vadCtx = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      src.connect(analyser);
      const buf = new Uint8Array(analyser.fftSize);
      let speechDetected = false;
      let silenceMs = 0;

      CompanionState.vadTimer = setInterval(() => {
        if (!CompanionState.listening) return;
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / buf.length);
        const stage = el("onee-avatar-stage");
        if (stage) stage.style.setProperty("--onee-amp", Math.min(1, rms * 5.0).toFixed(3));
        if (rms > 0.03) {
          speechDetected = true;
          silenceMs = 0;
        } else if (speechDetected) {
          silenceMs += 150;
          if (silenceMs >= 1350 && CompanionState.mediaRecorder && CompanionState.mediaRecorder.state !== "inactive") {
            try {
              CompanionState.mediaRecorder.stop();
            } catch (_) { }
          }
        }
      }, 150);
    } catch (_) { }
  }

  async function toggleMicrophone() {
    await unlockCompanionAudio();
    if (CompanionState.paused || !isVisionViewActive()) return;
    if (typeof window.stopActiveTTS === "function") window.stopActiveTTS();

    // Barge-in: tapping mic while Onee is speaking interrupts playback & starts listening immediately!
    if (CompanionState.speaking) stopSpeaking(true);

    if (CompanionState.listening && CompanionState.mediaRecorder) {
      try {
        CompanionState.mediaRecorder.stop();
      } catch (_) { }
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
      appendCompanionMessage("assistant", "Microphone recording is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      CompanionState.micPermitted = true;
      try {
        localStorage.setItem("health_mic_permission_granted", "1");
      } catch (_) { }
      CompanionState.micStream = stream;
      CompanionState.recordedChunks = [];
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"].find(
        (m) => MediaRecorder.isTypeSupported(m)
      ) || "";
      const mr = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      CompanionState.mediaRecorder = mr;
      CompanionState.listening = true;
      showCompanionVoiceBar(true, "Listening... speak naturally (auto-sends when you pause)", true);
      setCompanionState("listening", "Listening... auto-sends when you pause");

      mr.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) CompanionState.recordedChunks.push(e.data);
      };
      mr.onstop = async () => {
        const chunks = [...CompanionState.recordedChunks];
        const recMime = mr.mimeType || mimeType || "audio/mp4";
        cleanupCompanionMic();

        const blob = new Blob(chunks, { type: recMime });
        if (blob.size < 350) {
          showCompanionVoiceBar(false);
          setCompanionState("idle", "No speech captured - tap mic and speak");
          return;
        }
        const ext = recMime.includes("mp4") ? "mp4" : recMime.includes("ogg") ? "ogg" : "webm";
        showCompanionVoiceBar(true, "Transcribing speech...", false);
        setCompanionState("thinking", "Transcribing speech...");
        try {
          const fd = new FormData();
          fd.append("file", blob, `companion.${ext}`);
          const sttRes = await fetch("/api/v1/voice/transcribe", { method: "POST", body: fd });
          showCompanionVoiceBar(false);
          if (!sttRes.ok) throw new Error(`STT HTTP ${sttRes.status}`);
          const sttData = await sttRes.json();
          const transcript = String(sttData.text || "").trim();
          if (!transcript) {
            setCompanionState("idle", "Could not hear clear speech");
            return;
          }
          await sendCompanionPrompt(transcript);
        } catch (err) {
          showCompanionVoiceBar(false);
          appendCompanionMessage("assistant", `Could not transcribe audio (${err.message}).`);
          setCompanionState("idle", "STT unavailable");
        }
      };

      mr.start(220);
      startCompanionVAD(stream);
    } catch (_) {
      cleanupCompanionMic();
      showCompanionVoiceBar(false);
      setCompanionState("idle", "Microphone permission denied");
    }
  }

  function buildNaturalProactiveCheckin(rec, item) {
    const seq = CompanionState.proactivePhraseSeq++;
    const h = new Date().getHours();
    const drowsy = String(rec.drowsiness_state || "");
    const title = item.title || "a short break";
    const dur = item.duration_minutes ? `${item.duration_minutes} minutes` : "a couple minutes";

    // If Groq LLM produced a warm natural summary (not the deterministic technical line), blend it cleanly
    const rawSummary = String(rec.reasoning_summary || "").trim();
    const isLlmNatural =
      rec.model_used &&
      rec.model_used !== "deterministic_wellness_catalog" &&
      rawSummary.length > 20 &&
      !/^Aggregated expression cue:/i.test(rawSummary);
    if (isLlmNatural) {
      return `${rawSummary} Would you like to try ${title}?`;
    }

    if (drowsy === "early_drowsiness" || drowsy === "sustained_drowsiness") {
      const eyeOpeners = [
        `Hey, I noticed your eyes could use a gentle pause. Want to try ${title} for ${dur}?`,
        `Quick check-in: screen fatigue can build up quietly. Fancy taking ${dur} for ${title}?`,
        `Your eyelids looked a bit heavy just now - want to rest your eyes with ${title}?`,
      ];
      return eyeOpeners[seq % eyeOpeners.length];
    }

    if (item.action_type === "breathing_exercise") {
      const breathOpeners = [
        h >= 21 || h < 5
          ? `Checking in softly tonight - want to slow down with ${title} for ${dur}?`
          : `Hey, want a calm reset together? ${title} only takes ${dur}.`,
        `How about we pause for an easy pace reset? I can walk you through ${title} whenever you're ready.`,
        `Taking a quiet moment can feel great - would ${title} help right now?`,
      ];
      return breathOpeners[seq % breathOpeners.length];
    }

    const generalOpeners = [
      `Hey there! Ready for a quick posture and hydration pause with ${title}?`,
      `Good moment to look away from the screen briefly - shall we try ${title} for ${dur}?`,
      `Quick check-in: your shoulders and mind deserve a breather. Up for ${title}?`,
      `How are you feeling right now? If you want a light reset, we could do ${title}.`,
    ];
    return generalOpeners[seq % generalOpeners.length];
  }

  function handleProactiveRecommendation(rec) {
    if (!rec || !rec.workflow_run_id) return;
    if (CompanionState.spokenRunIds.has(rec.workflow_run_id)) return;
    if (!rec.interruption_allowed || !(rec.recommendations || []).length) return;
    if (CompanionState.paused || CompanionState.busyStreaming || CompanionState.listening) return;

    const now = Date.now();
    if (now - CompanionState.lastProactiveSpokenAt < 90000) return;

    // Pick a non-repetitive suggestion when possible (cool down identical action types for 4 min)
    const items = rec.recommendations || [];
    const chosen =
      items.find((it) => {
        const key = it.action_type || it.title;
        const lastAt = CompanionState.lastProactiveByAction.get(key) || 0;
        return now - lastAt >= 240000;
      }) || null;

    CompanionState.spokenRunIds.add(rec.workflow_run_id);
    if (!chosen) return;

    const chosenKey = chosen.action_type || chosen.title;
    CompanionState.lastProactiveByAction.set(chosenKey, now);
    CompanionState.lastProactiveSpokenAt = now;

    const spoken = buildNaturalProactiveCheckin(rec, chosen);

    appendCompanionMessage(
      "assistant",
      spoken,
      "Dynamic wellness check-in (say yes to start, or ask me anything)."
    );
    renderFollowupChips([
      `Let's try ${chosen.title}`,
      "How do my current wellness cues look?",
      "Not right now",
    ]);
    setCompanionState("suggestion", "Wellness check-in", "bounce");

    if (CompanionState.proactiveVoice && !CompanionState.quietMode) {
      enqueueSentenceSpeech(spoken);
    }
  }

  function wireCompanionEvents() {
    const form = el("onee-chat-form");
    const input = el("onee-chat-input");
    if (form && input) {
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        const val = input.value.trim();
        if (!val) return;
        input.value = "";
        sendCompanionPrompt(val);
      });
    }

    el("btn-onee-mic")?.addEventListener("click", () => toggleMicrophone());
    el("btn-onee-stop-speak")?.addEventListener("click", () => stopSpeaking(false));
    el("btn-onee-cancel-voice")?.addEventListener("click", () => {
      if (CompanionState.listening && CompanionState.mediaRecorder) {
        try {
          CompanionState.recordedChunks = [];
          CompanionState.mediaRecorder.stop();
        } catch (_) {}
      } else {
        stopSpeaking(false);
      }
      showCompanionVoiceBar(false);
    });

    el("btn-onee-unlock-audio")?.addEventListener("click", async () => {
      await unlockCompanionAudio();
      el("btn-onee-unlock-audio")?.classList.add("hidden");
      const pending = CompanionState.pendingAudioSentences.splice(0);
      pending.forEach((s) => enqueueSentenceSpeech(s));
    });

    const swProactive = el("v-onee-proactive-voice");
    if (swProactive) {
      CompanionState.proactiveVoice = true;
      swProactive.checked = true;
      swProactive.addEventListener("change", () => {
        unlockCompanionAudio();
        CompanionState.proactiveVoice = swProactive.checked;
        if (CompanionState.proactiveVoice && isVisionViewActive() && !CompanionState.quietMode && !CompanionState.speaking && !CompanionState.busyStreaming) {
          const greet = getTimeGreeting();
          setCompanionState("greeting", "Greeting...", "bounce");
          enqueueSentenceSpeech(greet);
        } else if (!CompanionState.proactiveVoice) {
          stopSpeaking(false);
        }
      });
    }

    installGlobalAudioUnlock();
    syncMicPermissionOnLoad();

    const swQuiet = el("v-onee-quiet-mode");
    if (swQuiet) {
      swQuiet.addEventListener("change", () => {
        CompanionState.quietMode = swQuiet.checked;
        if (CompanionState.quietMode) stopSpeaking(false);
      });
    }

    const btnPause = el("btn-onee-pause");
    if (btnPause) {
      btnPause.addEventListener("click", () => {
        CompanionState.paused = !CompanionState.paused;
        btnPause.textContent = CompanionState.paused ? "Resume" : "Pause";
        if (CompanionState.paused) {
          stopSpeaking(true);
          setCompanionState("paused", "Companion paused");
        } else {
          setCompanionState("idle", "Idle · Ready to talk");
        }
      });
    }

    // Delegated listener for dynamic contextual follow-up chips
    el("onee-quick-row")?.addEventListener("click", (e) => {
      const chip = e.target.closest(".onee-quick-chip");
      if (chip && chip.dataset.prompt) {
        sendCompanionPrompt(chip.dataset.prompt);
      }
    });
  }

  window.OneeCompanion = {
    init: function () {
      if (!CompanionState.initialized) {
        CompanionState.initialized = true;
        wireCompanionEvents();
        seedInitialGreeting();
      }
      mountOneeAvatar();
      syncMicPermissionOnLoad();
      if (typeof CompanionState.avatarInstance?.resume === "function") {
        try { CompanionState.avatarInstance.resume(); } catch (_) { }
      }
    },
    onViewActivated: function () {
      this.init();
      const swProactive = el("v-onee-proactive-voice");
      if (swProactive && CompanionState.proactiveVoice) {
        swProactive.checked = true;
      }
      if (typeof CompanionState.avatarInstance?.resume === "function") {
        try {
          CompanionState.avatarInstance.resume();
          CompanionState.avatarInstance.poke?.("nod");
        } catch (_) { }
      }
    },
    onViewDeactivated: function () {
      stopSpeaking(false);
      if (CompanionState.listening && CompanionState.mediaRecorder) {
        try {
          CompanionState.recordedChunks = [];
          CompanionState.mediaRecorder.stop();
        } catch (_) { }
      }
      if (typeof CompanionState.avatarInstance?.pause === "function") {
        try { CompanionState.avatarInstance.pause(); } catch (_) { }
      }
    },
    setState: setCompanionState,
    onProactiveRecommendation: handleProactiveRecommendation,
    stopSpeaking: () => stopSpeaking(false),
    sendPrompt: sendCompanionPrompt,
  };
})();
