const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const composerWrap = document.getElementById("composer-wrap");
const inputEl = document.getElementById("chat-input");
const voiceBtn = document.getElementById("voice-btn");
const voiceLabel = document.getElementById("voice-label");
const sendBtn = document.getElementById("send-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const statusPill = document.getElementById("status-pill");
const statusText = document.getElementById("status-text");

// Virtual Face Mode elements
const modeToggle = document.getElementById("mode-toggle");
const faceStage = document.getElementById("face-stage");
const faceAvatar = document.getElementById("face-avatar");
const faceMouth = document.getElementById("face-mouth");
const faceMouthOpen = document.getElementById("face-mouth-open");
const faceMouthCavity = document.getElementById("face-mouth-cavity");
const faceMouthTongue = document.getElementById("face-mouth-tongue");
const faceStatus = document.getElementById("face-status");
const faceTranscript = document.getElementById("face-transcript");
const faceSubtitle = document.getElementById("face-subtitle");
const faceSources = document.getElementById("face-sources");
const faceTalkBtn = document.getElementById("face-talk-btn");
const faceTalkLabel = document.getElementById("face-talk-label");
const faceStopAudioBtn = document.getElementById("face-stop-audio-btn");
const faceStarters = document.getElementById("face-starters");

// Smart API base resolution: prefers same-origin /v1 proxy (Docker/Nginx/production)
// and automatically falls back to http://127.0.0.1:8000 for local startup.sh runs.
const isLoopback =
  window.location.protocol === "file:" ||
  window.location.hostname === "localhost" ||
  window.location.hostname === "127.0.0.1";

let apiBase =
  (typeof window.NSBM_API_BASE === "string" && window.NSBM_API_BASE.replace(/\/+$/, "")) ||
  (window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "");

function endpoint(path) {
  return `${apiBase}${path}`;
}

const STARTER_PROMPTS = [
  "What modules are in Plymouth BSc Artificial Intelligence?",
  "VU BIT Cyber Security IELTS & Melbourne transfer",
  "Entry requirements for Faculty of Computing degrees",
  "Where is NSBM located and what is the admissions hotline?",
];

const FACE_STARTER_PILLS = [
  { label: "Plymouth AI modules", prompt: "What modules are in Plymouth BSc Artificial Intelligence?" },
  { label: "Plymouth vs UGC Data Science", prompt: "Compare Plymouth Data Science vs UGC Data Science" },
  { label: "Entry requirements", prompt: "Entry requirements for Faculty of Computing degrees" },
  { label: "Campus & hotline", prompt: "Where is NSBM located and what is the admissions hotline?" },
];

const KIOSK_IDLE_MS =
  typeof window.NSBM_KIOSK_IDLE_MS === "number" && window.NSBM_KIOSK_IDLE_MS > 0
    ? window.NSBM_KIOSK_IDLE_MS
    : 90000;

let sessionId = null;
let mediaRecorder = null;
let mediaStream = null;
let audioChunks = [];
let recTimer = null;
let recSeconds = 0;
let isBusy = false;
let activeAudio = null;
let activeAudioUrl = null;
let activeAudioBtn = null;
let activeFaceCallback = null;
let speechTimer = null;
let lipSyncAudioCtx = null;
let lipSyncRaf = null;
let lipSyncSource = null;
let lipSyncAnalyser = null;
let lipSyncSmooth = 0;
let kioskIdleTimer = null;
let faceHasConversation = false;

function setStatus(state, label) {
  if (!statusPill || !statusText) return;
  statusPill.className = `status-pill ${state}`;
  statusText.textContent = label;
}

async function checkApiHealth() {
  const candidates = apiBase
    ? [apiBase]
    : isLoopback
      ? ["", "http://127.0.0.1:8000"]
      : [""];

  for (const base of candidates) {
    try {
      const resp = await fetch(`${base}/v1/health`, { method: "GET" });
      if (resp.ok) {
        apiBase = base;
        setStatus("online", "Online");
        return;
      }
    } catch {
      // Try next candidate
    }
  }
  if (!apiBase && isLoopback && window.location.port === "8080") {
    apiBase = "http://127.0.0.1:8000";
  }
  setStatus("offline", "Offline");
}

function setBusy(busy) {
  isBusy = busy;
  if (inputEl) inputEl.disabled = busy;
  if (sendBtn) sendBtn.disabled = busy;
  if (voiceBtn && (!mediaRecorder || mediaRecorder.state !== "recording")) {
    voiceBtn.disabled = busy;
  }
  if (faceTalkBtn && (!mediaRecorder || mediaRecorder.state !== "recording")) {
    faceTalkBtn.disabled = busy;
  }
  if (faceStarters) {
    faceStarters.querySelectorAll("button").forEach((btn) => {
      btn.disabled = busy;
    });
  }
}

/* ---------- Real-Time Web Audio API Lip-Sync & Kiosk Idle Reset ---------- */

function computeVoiceLevel(timeDomainBytes) {
  if (!timeDomainBytes || timeDomainBytes.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < timeDomainBytes.length; i += 1) {
    const centered = (timeDomainBytes[i] - 128) / 128;
    sumSq += centered * centered;
  }
  const rms = Math.sqrt(sumSq / timeDomainBytes.length);
  return Math.min(1, Math.max(0, (rms - 0.015) * 4.8));
}

function applyLipSyncFrame(rawLevel) {
  const level = Math.min(1, Math.max(0, Number(rawLevel) || 0));
  if (faceAvatar) {
    faceAvatar.style.setProperty("--voice-level", level.toFixed(3));
  }
  if (!faceMouth || !faceMouthOpen || !faceMouthCavity) return;

  if (level < 0.06) {
    faceMouth.setAttribute("d", "M 78 140 Q 110 160 142 140");
    faceMouth.setAttribute("opacity", "1");
    faceMouthOpen.setAttribute("opacity", "0");
    return;
  }

  const smileCurve = (152 + level * 6).toFixed(1);
  faceMouth.setAttribute("d", `M 82 140 Q 110 ${smileCurve} 138 140`);
  faceMouth.setAttribute("opacity", "0.25");
  faceMouthOpen.setAttribute("opacity", "1");
  faceMouthCavity.setAttribute("rx", (16 + level * 9).toFixed(1));
  faceMouthCavity.setAttribute("ry", (3.5 + level * 15.5).toFixed(1));
  if (faceMouthTongue) {
    faceMouthTongue.setAttribute("cy", (148 + level * 7).toFixed(1));
    faceMouthTongue.setAttribute("rx", (9 + level * 6).toFixed(1));
    faceMouthTongue.setAttribute("ry", (2 + level * 4.5).toFixed(1));
  }
}

function stopLipSync() {
  if (lipSyncRaf) {
    cancelAnimationFrame(lipSyncRaf);
    lipSyncRaf = null;
  }
  if (lipSyncSource) {
    try {
      lipSyncSource.disconnect();
    } catch {
      // Ignore disconnect errors on already-closed nodes
    }
    lipSyncSource = null;
  }
  if (lipSyncAnalyser) {
    try {
      lipSyncAnalyser.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    lipSyncAnalyser = null;
  }
  lipSyncSmooth = 0;
  if (faceAvatar) {
    faceAvatar.classList.remove("lipsync-active");
  }
  applyLipSyncFrame(0);
}

function attachAudioLipSync(audio) {
  stopLipSync();
  if (!modeToggle?.checked || !faceAvatar) return;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx || typeof requestAnimationFrame !== "function") return;

  try {
    if (!lipSyncAudioCtx || lipSyncAudioCtx.state === "closed") {
      lipSyncAudioCtx = new AudioCtx();
    }
    if (lipSyncAudioCtx.state === "suspended") {
      lipSyncAudioCtx.resume().catch(() => {});
    }
    const source = lipSyncAudioCtx.createMediaElementSource(audio);
    const analyser = lipSyncAudioCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.45;
    source.connect(analyser);
    analyser.connect(lipSyncAudioCtx.destination);

    lipSyncSource = source;
    lipSyncAnalyser = analyser;
    faceAvatar.classList.add("lipsync-active");

    const samples = new Uint8Array(analyser.fftSize);
    const tick = () => {
      if (!lipSyncAnalyser || activeAudio !== audio) {
        stopLipSync();
        return;
      }
      lipSyncAnalyser.getByteTimeDomainData(samples);
      const target = computeVoiceLevel(samples);
      lipSyncSmooth = lipSyncSmooth * 0.45 + target * 0.55;
      applyLipSyncFrame(lipSyncSmooth);
      lipSyncRaf = requestAnimationFrame(tick);
    };
    lipSyncRaf = requestAnimationFrame(tick);
  } catch {
    stopLipSync();
  }
}

function clearKioskIdleTimer() {
  if (kioskIdleTimer) {
    clearTimeout(kioskIdleTimer);
    kioskIdleTimer = null;
  }
}

function scheduleKioskIdleReset() {
  clearKioskIdleTimer();
  if (!modeToggle?.checked || !faceHasConversation || isBusy || activeAudio || speechTimer) {
    return;
  }
  kioskIdleTimer = setTimeout(() => {
    kioskIdleTimer = null;
    if (!modeToggle?.checked || isBusy || activeAudio || speechTimer) return;
    sessionId = null;
    stopActiveAudio();
    renderWelcome();
    resetFaceStage("Ready for next visitor — Tap to Speak");
  }, KIOSK_IDLE_MS);
}

function stopPlaybackOnly() {
  stopLipSync();
  if (speechTimer) {
    clearTimeout(speechTimer);
    speechTimer = null;
  }
  if (activeAudio) {
    activeAudio.onended = null;
    activeAudio.onerror = null;
    activeAudio.pause();
    activeAudio.currentTime = 0;
    activeAudio = null;
  }
  if (activeAudioUrl) {
    URL.revokeObjectURL(activeAudioUrl);
    activeAudioUrl = null;
  }
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

function stopActiveAudio() {
  stopPlaybackOnly();
  if (activeAudioBtn) {
    activeAudioBtn.classList.remove("playing");
    activeAudioBtn.disabled = false;
    activeAudioBtn.textContent = "Play audio";
    activeAudioBtn = null;
  }
  if (faceStopAudioBtn) {
    faceStopAudioBtn.hidden = true;
  }
  if (activeFaceCallback) {
    const cb = activeFaceCallback;
    activeFaceCallback = null;
    cb();
  }
}

/* ---------- XSS-Safe Markdown & Speech Text Cleanup ---------- */

function escapeHtml(raw) {
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isSafeUrl(url) {
  return /^(https?:\/\/|mailto:)/i.test(url.trim());
}

function cleanCitationNoise(text) {
  return String(text || "")
    .replace(/\s*\(\s*\[(?:doc_id|foc-[a-z0-9-]+)\](?:\s*,\s*\[(?:doc_id|foc-[a-z0-9-]+)\])*\s*\)/gi, "")
    .replace(/\s*\[(?:doc_id|foc-[a-z0-9-]+)\]/gi, "")
    .replace(/\s*\(\s*\)/g, "")
    .replace(/[ \t]+([.,;:!?])/g, "$1")
    .trim();
}

function cleanTextForSpeech(text) {
  return cleanCitationNoise(text)
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, "$1")
    .replace(/https?:\/\/\S+/g, "the official NSBM website")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/[*_`]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function formatInline(escapedText) {
  const placeholders = [];
  const stash = (html) => {
    const key = `\u0000P${placeholders.length}\u0000`;
    placeholders.push(html);
    return key;
  };

  let s = escapedText;

  // 1. Inline code
  s = s.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${code}</code>`));

  // 2. Markdown links [label](url) — supports balanced parentheses in URLs
  s = s.replace(/\[([^\]]+)\]\(([^()\s]*(?:\([^()\s]*\)[^()\s]*)*)\)/g, (_, label, url) => {
    const decodedUrl = url.replace(/&amp;/g, "&");
    if (!isSafeUrl(decodedUrl)) return label;
    return stash(
      `<a href="${escapeHtml(decodedUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );
  });

  // 3. Bare http(s) URLs (trimming trailing punctuation)
  s = s.replace(/\b(https?:\/\/[^\s<]+)/g, (match) => {
    const trimmed = match.replace(/[.,;:!?)]+$/, "");
    const trailing = match.slice(trimmed.length);
    const decodedUrl = trimmed.replace(/&amp;/g, "&");
    if (!isSafeUrl(decodedUrl)) return match;
    return (
      stash(
        `<a href="${escapeHtml(decodedUrl)}" target="_blank" rel="noopener noreferrer">${trimmed}</a>`
      ) + trailing
    );
  });

  // 4. Bare email addresses
  s = s.replace(/\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b/g, (email) =>
    stash(`<a href="mailto:${email}">${email}</a>`)
  );

  // 5. Bold and italic
  s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");

  s = s.replace(/\u0000P(\d+)\u0000/g, (_, idx) => placeholders[Number(idx)] || "");
  return s;
}

function renderMarkdown(rawText) {
  const cleaned = cleanCitationNoise(rawText);
  const lines = cleaned.replace(/\r\n?/g, "\n").split("\n");
  const html = [];
  let inUl = false;
  let inOl = false;
  let paraBuf = [];

  const flushPara = () => {
    if (paraBuf.length === 0) return;
    html.push(`<p>${paraBuf.map((l) => formatInline(escapeHtml(l))).join("<br>")}</p>`);
    paraBuf = [];
  };

  const closeLists = () => {
    if (inUl) {
      html.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      html.push("</ol>");
      inOl = false;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushPara();
      closeLists();
      continue;
    }

    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      flushPara();
      closeLists();
      html.push(`<h4>${formatInline(escapeHtml(headingMatch[1]))}</h4>`);
      continue;
    }

    const ulMatch = line.match(/^[-*•]\s+(.+)$/);
    if (ulMatch) {
      flushPara();
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        html.push("<ul>");
        inUl = true;
      }
      html.push(`<li>${formatInline(escapeHtml(ulMatch[1]))}</li>`);
      continue;
    }

    const olMatch = line.match(/^\d+[.)]\s+(.+)$/);
    if (olMatch) {
      flushPara();
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        html.push("<ol>");
        inOl = true;
      }
      html.push(`<li>${formatInline(escapeHtml(olMatch[1]))}</li>`);
      continue;
    }

    closeLists();
    paraBuf.push(line);
  }

  flushPara();
  closeLists();

  return html.join("") || `<p>${escapeHtml(cleaned)}</p>`;
}

function deduplicateCitations(citations) {
  const seen = new Set();
  const unique = [];
  for (const c of citations || []) {
    const key = c.doc_id || c.title || "";
    if (!key || seen.has(key)) continue;
    seen.add(key);
    unique.push(c);
  }
  return unique;
}

function buildSourceChips(container, citations, includeLabel = true) {
  const uniqueCitations = deduplicateCitations(citations);
  if (uniqueCitations.length === 0) return 0;

  if (includeLabel) {
    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = "Sources:";
    container.appendChild(label);
  }

  for (const cite of uniqueCitations) {
    const title = cite.title || cite.doc_id;
    const hasSafeLink = cite.source_url && isSafeUrl(cite.source_url);
    const chip = document.createElement(hasSafeLink ? "a" : "span");
    chip.className = "source-chip";
    chip.textContent = hasSafeLink ? `${title} ↗` : title;
    if (hasSafeLink) {
      chip.href = cite.source_url;
      chip.target = "_blank";
      chip.rel = "noopener noreferrer";
    }
    container.appendChild(chip);
  }
  return uniqueCitations.length;
}

/* ---------- Browser Audio Utilities (WAV Encoding & Silent-WAV Detection) ---------- */

function wavBytesHasAudio(bytes) {
  if (!bytes || bytes.length <= 44) return false;
  const stride = Math.max(2, Math.floor((bytes.length - 44) / 2000));
  for (let i = 44; i + 1 < bytes.length; i += stride) {
    const sample = (bytes[i + 1] << 8) | bytes[i];
    const signed = sample >= 0x8000 ? sample - 0x10000 : sample;
    if (Math.abs(signed) > 32) return true;
  }
  return false;
}

function wavHasAudio(audioB64) {
  if (!audioB64 || typeof audioB64 !== "string") return false;
  try {
    const binary = atob(audioB64);
    if (binary.length <= 44) return false;
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return wavBytesHasAudio(bytes);
  } catch {
    return false;
  }
}

function encodeMonoWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function convertBlobToWav(blob) {
  // Convert recorded browser WebM/Opus/MP4 audio to standard 16 kHz mono PCM WAV
  // so faster-whisper decodes reliably across Windows, macOS, and Docker without FFmpeg.
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return { blob, filename: "query.webm" };
  const audioCtx = new AudioCtx();
  try {
    const arrayBuf = await blob.arrayBuffer();
    const decoded = await audioCtx.decodeAudioData(arrayBuf);
    const targetRate = 16000;
    const channelData = decoded.getChannelData(0);
    let resampled = channelData;
    if (decoded.sampleRate !== targetRate && typeof OfflineAudioContext !== "undefined") {
      const length = Math.max(1, Math.ceil(decoded.duration * targetRate));
      const offline = new OfflineAudioContext(1, length, targetRate);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      resampled = rendered.getChannelData(0);
    }
    return { blob: encodeMonoWav(resampled, targetRate), filename: "query.wav" };
  } catch {
    return { blob, filename: "query.webm" };
  } finally {
    audioCtx.close().catch(() => {});
  }
}

function speakViaBrowserSynth(text, finish) {
  const spoken = cleanTextForSpeech(text || "");
  if (!("speechSynthesis" in window) || !spoken) {
    finish();
    return;
  }
  // Delay slightly after speechSynthesis.cancel() so Chromium/Safari don't drop the utterance
  speechTimer = setTimeout(() => {
    speechTimer = null;
    const utter = new SpeechSynthesisUtterance(spoken);
    utter.lang = "en-US";
    if (faceStopAudioBtn && modeToggle?.checked) faceStopAudioBtn.hidden = false;
    utter.onend = () => finish();
    utter.onerror = () => finish();
    window.speechSynthesis.speak(utter);
  }, 60);
}

function playAudioSource(src, isObjectUrl, fallbackText, finish) {
  const audio = new Audio(src);
  activeAudio = audio;
  if (isObjectUrl) activeAudioUrl = src;
  if (faceStopAudioBtn && modeToggle?.checked) faceStopAudioBtn.hidden = false;
  attachAudioLipSync(audio);
  const cleanupUrl = () => {
    stopLipSync();
    if (isObjectUrl && activeAudioUrl === src) {
      URL.revokeObjectURL(src);
      activeAudioUrl = null;
    }
  };
  audio.onended = () => {
    activeAudio = null;
    cleanupUrl();
    finish();
  };
  audio.onerror = () => {
    activeAudio = null;
    cleanupUrl();
    speakViaBrowserSynth(fallbackText, finish);
  };
  audio.play().catch(() => {
    activeAudio = null;
    cleanupUrl();
    speakViaBrowserSynth(fallbackText, finish);
  });
}

function playVoiceReply(data, onEnd, preserveBtn = false) {
  if (preserveBtn) {
    stopPlaybackOnly();
  } else {
    stopActiveAudio();
  }
  const finish = () => {
    activeFaceCallback = null;
    if (faceStopAudioBtn) faceStopAudioBtn.hidden = true;
    onEnd?.();
  };
  activeFaceCallback = onEnd || null;

  if (data.audio_blob instanceof Blob) {
    const objUrl = URL.createObjectURL(data.audio_blob);
    playAudioSource(objUrl, true, data.reply || "", finish);
    return;
  }

  if (data.audio_b64 && wavHasAudio(data.audio_b64)) {
    playAudioSource(`data:audio/wav;base64,${data.audio_b64}`, false, data.reply || "", finish);
    return;
  }

  speakViaBrowserSynth(data.reply || "", finish);
}

/* ---------- Virtual Face Mode State Machine ---------- */

function setFaceState(state, statusLabel) {
  if (!faceAvatar || !faceStatus) return;
  faceAvatar.className = `face-avatar ${state}`;
  if (statusLabel) {
    faceStatus.textContent = statusLabel;
  }
  if (faceTalkBtn) {
    faceTalkBtn.classList.toggle("active", state === "listening");
    if (faceTalkLabel) {
      faceTalkLabel.textContent = state === "listening" ? "Stop Listening" : "Tap to Speak";
    }
  }
}

function resetFaceStage(statusLabel = "Ready — Tap to Speak") {
  clearKioskIdleTimer();
  stopLipSync();
  faceHasConversation = false;
  setFaceState("idle", statusLabel);
  if (faceTranscript) {
    faceTranscript.textContent = "";
    faceTranscript.hidden = true;
  }
  if (faceSubtitle) {
    faceSubtitle.textContent = "Ask me anything about the NSBM Faculty of Computing using your voice or tap a quick question below.";
  }
  if (faceSources) {
    faceSources.innerHTML = "";
    faceSources.hidden = true;
  }
  if (faceStopAudioBtn) {
    faceStopAudioBtn.hidden = true;
  }
}

function renderFaceStarters() {
  if (!faceStarters) return;
  faceStarters.innerHTML = "";
  for (const item of FACE_STARTER_PILLS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "face-starter-pill";
    btn.textContent = item.label;
    btn.addEventListener("click", () => {
      if (isBusy) return;
      askFacePrompt(item.prompt);
    });
    faceStarters.appendChild(btn);
  }
}

function presentFaceReply(data, spokenTranscript) {
  faceHasConversation = true;
  if (faceTranscript) {
    if (spokenTranscript) {
      faceTranscript.textContent = `You asked: “${spokenTranscript}”`;
      faceTranscript.hidden = false;
    } else {
      faceTranscript.hidden = true;
    }
  }
  if (faceSubtitle) {
    faceSubtitle.innerHTML = renderMarkdown(data.reply || "");
  }
  if (faceSources) {
    faceSources.innerHTML = "";
    const count = buildSourceChips(faceSources, data.citations || [], false);
    faceSources.hidden = count === 0;
  }
  setFaceState("speaking", "Speaking…");
  playVoiceReply(data, () => {
    setFaceState("idle", "Ready — Tap to Speak");
    scheduleKioskIdleReset();
  });
}

async function fetchTtsAudioBlob(text) {
  if (!text) return null;
  try {
    const resp = await fetch(endpoint("/v1/voice/tts"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!resp.ok) return null;
    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (wavBytesHasAudio(bytes)) {
      return new Blob([bytes], { type: "audio/wav" });
    }
  } catch {
    // Gracefully fall back to browser speech synthesis
  }
  return null;
}

async function askFacePrompt(prompt) {
  const trimmed = prompt.trim();
  if (!trimmed || isBusy) return;

  clearKioskIdleTimer();
  stopActiveAudio();
  faceHasConversation = true;
  if (faceTranscript) {
    faceTranscript.textContent = `You asked: “${trimmed}”`;
    faceTranscript.hidden = false;
  }
  if (faceSources) {
    faceSources.innerHTML = "";
    faceSources.hidden = true;
  }
  setFaceState("thinking", "Thinking…");
  setBusy(true);

  try {
    await healthReady;
    const resp = await fetch(endpoint("/v1/chat"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: trimmed, session_id: sessionId, channel: "kiosk" }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (faceSubtitle) {
        faceSubtitle.textContent = data?.error?.message || "Something went wrong. Please try again.";
      }
      setFaceState("idle", "Ready — Tap to Speak");
      scheduleKioskIdleReset();
      return;
    }

    setStatus("online", "Online");
    sessionId = data.session_id || sessionId;
    const audioBlob = await fetchTtsAudioBlob(data.reply || "");
    setBusy(false);
    presentFaceReply({ ...data, audio_blob: audioBlob }, trimmed);
  } catch {
    setStatus("offline", "Offline");
    if (faceSubtitle) {
      faceSubtitle.textContent = "Unable to reach the assistant API right now. Please check that the backend is running.";
    }
    setBusy(false);
    setFaceState("idle", "Ready — Tap to Speak");
    scheduleKioskIdleReset();
  } finally {
    setBusy(false);
  }
}

/* ---------- Chat UI Rendering ---------- */

function removeStarters() {
  const startersEl = document.getElementById("starter-prompts");
  if (startersEl) startersEl.remove();
}

function appendTypingIndicator() {
  const wrap = document.createElement("div");
  wrap.className = "msg bot typing";
  wrap.innerHTML =
    '<div class="bubble" aria-label="Assistant is typing"><div class="typing-dots"><span></span><span></span><span></span></div></div>';
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrap;
}

function createAudioButton(data) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "meta-btn";
  btn.textContent = "Play audio";

  btn.addEventListener("click", async () => {
    if (activeAudioBtn === btn) {
      stopActiveAudio();
      return;
    }
    stopActiveAudio();
    activeAudioBtn = btn;
    btn.classList.add("playing");

    const resetBtn = () => {
      if (activeAudioBtn === btn) {
        btn.classList.remove("playing");
        btn.disabled = false;
        btn.textContent = "Play audio";
        activeAudioBtn = null;
      }
    };

    if (!data.audio_b64 && !data.audio_blob && data.reply) {
      btn.textContent = "Loading…";
      btn.disabled = true;
      try {
        await healthReady;
        const resp = await fetch(endpoint("/v1/voice/tts"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: data.reply }),
        });
        if (resp.ok) {
          const buf = await resp.arrayBuffer();
          const bytes = new Uint8Array(buf);
          if (wavBytesHasAudio(bytes)) {
            data.audio_blob = new Blob([bytes], { type: "audio/wav" });
          }
        }
      } catch {
        // Fall back cleanly to browser SpeechSynthesis
      }
      if (activeAudioBtn !== btn) return;
      btn.disabled = false;
    }

    btn.textContent = "Stop audio";
    playVoiceReply(data, resetBtn, true);
  });

  return btn;
}

function appendMessage(role, text, options = {}) {
  const { citations = [], isError = false, audioB64 = null, degraded = false, isWelcome = false } = options;

  const wrap = document.createElement("div");
  wrap.className = `msg ${role}${isError ? " error" : ""}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "bot") {
    bubble.innerHTML = renderMarkdown(text);
  } else {
    bubble.textContent = text;
  }
  wrap.appendChild(bubble);

  if (role === "bot" && !isWelcome) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";

    buildSourceChips(meta, citations, true);

    if (degraded) {
      const tag = document.createElement("span");
      tag.className = "degraded-tag";
      tag.textContent = "Limited mode";
      meta.appendChild(tag);
    }

    if (audioB64 || !isError) {
      meta.appendChild(createAudioButton({ audio_b64: audioB64, reply: text }));
    }

    if (!isError && text && navigator.clipboard) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "meta-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(cleanCitationNoise(text));
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1500);
        } catch {
          // Ignore clipboard permission errors
        }
      });
      meta.appendChild(copyBtn);
    }

    if (meta.childElementCount > 0) {
      wrap.appendChild(meta);
    }
  }

  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrap;
}

function renderWelcome() {
  stopActiveAudio();
  messagesEl.innerHTML = "";
  appendMessage(
    "bot",
    "Welcome to the **NSBM Faculty of Computing**! Ask me about our Plymouth (UK), Victoria University (Australia), or UGC degree programmes, entry requirements, labs, or admissions contacts.",
    { isWelcome: true }
  );

  const starters = document.createElement("div");
  starters.id = "starter-prompts";
  starters.className = "starters";
  for (const prompt of STARTER_PROMPTS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "starter-chip";
    btn.textContent = prompt;
    btn.addEventListener("click", () => {
      if (isBusy) return;
      sendChatMessage(prompt);
    });
    starters.appendChild(btn);
  }
  messagesEl.appendChild(starters);
}

/* ---------- Shared Voice Capture (Chat Mic + Virtual Face Mode) ---------- */

function resetRecorderResources() {
  if (recTimer) {
    clearInterval(recTimer);
    recTimer = null;
  }
  recSeconds = 0;
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
}

async function toggleVoiceCapture({ onListening, onTick, onThinking, onResult, onError }) {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  if (isBusy) return;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    onError?.("Voice recording is not supported in this browser.");
    return;
  }

  stopActiveAudio();

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
    };

    mediaRecorder.onstop = async () => {
      resetRecorderResources();
      const rawBlob = new Blob(audioChunks, { type: mediaRecorder?.mimeType || "audio/webm" });
      if (rawBlob.size === 0) {
        onError?.("No audio was captured. Please try speaking again.");
        return;
      }

      onThinking?.();
      setBusy(true);

      try {
        await healthReady;
        const { blob, filename } = await convertBlobToWav(rawBlob);
        const fd = new FormData();
        fd.append("audio", blob, filename);
        if (sessionId) fd.append("session_id", sessionId);
        fd.append("channel", modeToggle?.checked ? "kiosk" : "web");

        const resp = await fetch(endpoint("/v1/voice/query"), { method: "POST", body: fd });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          onError?.(data?.error?.message || "Voice request failed.");
          return;
        }
        setStatus("online", "Online");
        sessionId = data.session_id || sessionId;
        onResult?.(data);
      } catch {
        setStatus("offline", "Offline");
        onError?.("Voice service is unavailable right now.");
      } finally {
        setBusy(false);
      }
    };

    mediaRecorder.start();
    recSeconds = 0;
    onListening?.();
    recTimer = setInterval(() => {
      recSeconds += 1;
      const mins = Math.floor(recSeconds / 60);
      const secs = String(recSeconds % 60).padStart(2, "0");
      onTick?.(`${mins}:${secs}`);
    }, 1000);
  } catch {
    resetRecorderResources();
    onError?.("Microphone access was denied or is unavailable.");
  }
}

/* ---------- Chat Submission ---------- */

async function sendChatMessage(message) {
  const trimmed = message.trim();
  if (!trimmed || isBusy) return;

  removeStarters();
  inputEl.value = "";
  appendMessage("user", trimmed);
  const typingEl = appendTypingIndicator();
  setBusy(true);

  await healthReady;
  try {
    const resp = await fetch(endpoint("/v1/chat"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: trimmed, session_id: sessionId, channel: "web" }),
    });
    const data = await resp.json().catch(() => ({}));
    typingEl.remove();

    if (!resp.ok) {
      appendMessage("bot", data?.error?.message || "Something went wrong. Please try again.", {
        isError: true,
      });
      return;
    }

    setStatus("online", "Online");
    sessionId = data.session_id || sessionId;
    appendMessage("bot", data.reply || "", {
      citations: data.citations || [],
      degraded: Boolean(data.degraded),
    });
  } catch {
    typingEl.remove();
    setStatus("offline", "Offline");
    appendMessage("bot", "Unable to reach the assistant API right now. Please check that the backend is running.", {
      isError: true,
    });
  } finally {
    setBusy(false);
    if (!modeToggle?.checked) inputEl.focus();
  }
}

/* ---------- Event Wiring ---------- */

if (modeToggle) {
  modeToggle.addEventListener("change", () => {
    clearKioskIdleTimer();
    stopActiveAudio();
    const faceMode = modeToggle.checked;
    messagesEl.hidden = faceMode;
    formEl.hidden = faceMode;
    if (composerWrap) composerWrap.hidden = faceMode;
    faceStage.hidden = !faceMode;
    if (faceMode) {
      setFaceState("idle", "Ready — Tap to Speak");
      scheduleKioskIdleReset();
    } else {
      inputEl.focus();
    }
  });
}

if (faceStage) {
  faceStage.addEventListener("pointerdown", () => {
    if (modeToggle?.checked && faceHasConversation && !isBusy && !activeAudio) {
      scheduleKioskIdleReset();
    }
  });
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(inputEl.value);
});

newChatBtn.addEventListener("click", () => {
  if (isBusy) return;
  sessionId = null;
  stopActiveAudio();
  renderWelcome();
  resetFaceStage();
  if (!modeToggle?.checked) inputEl.focus();
});

if (faceStopAudioBtn) {
  faceStopAudioBtn.addEventListener("click", () => {
    stopActiveAudio();
    setFaceState("idle", "Ready — Tap to Speak");
    scheduleKioskIdleReset();
  });
}

voiceBtn.addEventListener("click", () => {
  let typingEl = null;
  toggleVoiceCapture({
    onListening: () => {
      voiceBtn.classList.add("recording");
      voiceLabel.textContent = "0:00";
      voiceBtn.title = "Stop recording";
    },
    onTick: (ts) => {
      voiceLabel.textContent = ts;
    },
    onThinking: () => {
      voiceBtn.classList.remove("recording");
      voiceLabel.textContent = "Mic";
      voiceBtn.title = "Record voice question";
      removeStarters();
      typingEl = appendTypingIndicator();
    },
    onResult: (data) => {
      if (typingEl) typingEl.remove();
      if (data.transcript) appendMessage("user", data.transcript);
      appendMessage("bot", data.reply || "", {
        citations: data.citations || [],
        audioB64: data.audio_b64 || null,
        degraded: Boolean(data.degraded),
      });
      playVoiceReply(data);
    },
    onError: (msg) => {
      if (typingEl) typingEl.remove();
      voiceBtn.classList.remove("recording");
      voiceLabel.textContent = "Mic";
      voiceBtn.title = "Record voice question";
      appendMessage("bot", msg, { isError: true });
    },
  });
});

if (faceTalkBtn) {
  faceTalkBtn.addEventListener("click", () => {
    clearKioskIdleTimer();
    toggleVoiceCapture({
      onListening: () => {
        clearKioskIdleTimer();
        setFaceState("listening", "Listening… (0:00)");
      },
      onTick: (ts) => {
        if (faceStatus) faceStatus.textContent = `Listening… (${ts})`;
      },
      onThinking: () => {
        clearKioskIdleTimer();
        setFaceState("thinking", "Thinking…");
      },
      onResult: (data) => {
        presentFaceReply(data, data.transcript || "");
      },
      onError: (msg) => {
        faceHasConversation = true;
        if (faceSubtitle) {
          faceSubtitle.textContent = msg;
        }
        setFaceState("idle", "Ready — Tap to Speak");
        scheduleKioskIdleReset();
      },
    });
  });
}

/* ---------- Boot ---------- */
renderWelcome();
renderFaceStarters();
const healthReady = checkApiHealth();
inputEl.focus();
