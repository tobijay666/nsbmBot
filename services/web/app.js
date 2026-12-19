const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const voiceBtn = document.getElementById("voice-btn");
const voiceLabel = document.getElementById("voice-label");
const sendBtn = document.getElementById("send-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const statusPill = document.getElementById("status-pill");
const statusText = document.getElementById("status-text");

// Automatically use local FastAPI (:8000) when served by python -m http.server on :8080
// (or opened via file://), and same-origin Nginx /v1 proxy in Docker/production.
const isLocalDevServer =
  window.location.protocol === "file:" ||
  ((window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") &&
    window.location.port === "8080");

const API_BASE =
  (typeof window.NSBM_API_BASE === "string" && window.NSBM_API_BASE.replace(/\/+$/, "")) ||
  (isLocalDevServer ? "http://127.0.0.1:8000" : "");

const ENDPOINTS = {
  chat: `${API_BASE}/v1/chat`,
  voice: `${API_BASE}/v1/voice/query`,
  health: `${API_BASE}/v1/health`,
};

const STARTER_PROMPTS = [
  "What modules are in Plymouth BSc Artificial Intelligence?",
  "VU BIT Cyber Security IELTS & Melbourne transfer",
  "Entry requirements for Faculty of Computing degrees",
  "Where is NSBM located and what is the admissions hotline?",
];

let sessionId = null;
let mediaRecorder = null;
let mediaStream = null;
let audioChunks = [];
let recTimer = null;
let recSeconds = 0;
let isBusy = false;
let activeAudio = null;
let activeAudioBtn = null;

function setStatus(state, label) {
  statusPill.className = `status-pill ${state}`;
  statusText.textContent = label;
}

async function checkApiHealth() {
  try {
    const resp = await fetch(ENDPOINTS.health, { method: "GET" });
    if (resp.ok) {
      setStatus("online", "Online");
      return;
    }
    setStatus("offline", "Offline");
  } catch {
    setStatus("offline", "Offline");
  }
}

function setBusy(busy) {
  isBusy = busy;
  inputEl.disabled = busy;
  sendBtn.disabled = busy;
  if (!mediaRecorder || mediaRecorder.state !== "recording") {
    voiceBtn.disabled = busy;
  }
}

function stopActiveAudio() {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio.currentTime = 0;
    activeAudio = null;
  }
  if (activeAudioBtn) {
    activeAudioBtn.classList.remove("playing");
    activeAudioBtn.textContent = "Play audio";
    activeAudioBtn = null;
  }
}

/* ---------- XSS-Safe Markdown Formatter ---------- */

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
  // Strip raw prompt citation artifacts like [doc_id] or [foc-prog-...] because
  // verified clickable Sources chips are displayed neatly beneath the bubble.
  return String(text || "")
    .replace(/\s*\[(?:doc_id|foc-[a-z0-9-]+)\]/gi, "")
    .replace(/[ \t]+([.,;:!?])/g, "$1")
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

  // Restore stashed HTML tokens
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

/* ---------- Deduplicated Citations & Message Rendering ---------- */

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

function createAudioButton(audioB64, autoPlay = false) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "meta-btn";
  btn.textContent = "Play audio";

  const playAudio = () => {
    if (activeAudioBtn === btn && activeAudio && !activeAudio.paused) {
      stopActiveAudio();
      return;
    }
    stopActiveAudio();
    const audio = new Audio(`data:audio/wav;base64,${audioB64}`);
    activeAudio = audio;
    activeAudioBtn = btn;
    btn.classList.add("playing");
    btn.textContent = "Stop audio";
    audio.onended = () => stopActiveAudio();
    audio.onerror = () => stopActiveAudio();
    audio.play().catch(() => {
      stopActiveAudio();
    });
  };

  btn.addEventListener("click", playAudio);
  if (autoPlay) playAudio();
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
    const uniqueCitations = deduplicateCitations(citations);
    const meta = document.createElement("div");
    meta.className = "msg-meta";

    if (uniqueCitations.length > 0) {
      const label = document.createElement("span");
      label.className = "sources-label";
      label.textContent = "Sources:";
      meta.appendChild(label);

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
        meta.appendChild(chip);
      }
    }

    if (degraded) {
      const tag = document.createElement("span");
      tag.className = "degraded-tag";
      tag.textContent = "Limited mode";
      meta.appendChild(tag);
    }

    if (audioB64) {
      meta.appendChild(createAudioButton(audioB64, true));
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
          // Ignore clipboard permission errors in restricted contexts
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

/* ---------- Chat & Voice Requests ---------- */

async function sendChatMessage(message) {
  const trimmed = message.trim();
  if (!trimmed || isBusy) return;

  removeStarters();
  inputEl.value = "";
  appendMessage("user", trimmed);
  const typingEl = appendTypingIndicator();
  setBusy(true);

  try {
    const resp = await fetch(ENDPOINTS.chat, {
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
    inputEl.focus();
  }
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(inputEl.value);
});

newChatBtn.addEventListener("click", () => {
  if (isBusy) return;
  sessionId = null;
  renderWelcome();
  inputEl.focus();
});

function resetRecorderUi() {
  if (recTimer) {
    clearInterval(recTimer);
    recTimer = null;
  }
  recSeconds = 0;
  voiceBtn.classList.remove("recording");
  voiceLabel.textContent = "Mic";
  voiceBtn.title = "Record voice question";
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
}

voiceBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    resetRecorderUi();
    return;
  }
  if (isBusy) return;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    appendMessage("bot", "Voice recording is not supported in this browser.", { isError: true });
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
    };

    mediaRecorder.onstop = async () => {
      resetRecorderUi();
      const blob = new Blob(audioChunks, { type: "audio/webm" });
      if (blob.size === 0) return;

      removeStarters();
      const fd = new FormData();
      fd.append("audio", blob, "query.webm");
      if (sessionId) fd.append("session_id", sessionId);
      fd.append("channel", "web");

      const typingEl = appendTypingIndicator();
      setBusy(true);

      try {
        const resp = await fetch(ENDPOINTS.voice, { method: "POST", body: fd });
        const data = await resp.json().catch(() => ({}));
        typingEl.remove();

        if (!resp.ok) {
          appendMessage("bot", data?.error?.message || "Voice request failed.", { isError: true });
          return;
        }

        setStatus("online", "Online");
        sessionId = data.session_id || sessionId;
        if (data.transcript) appendMessage("user", data.transcript);
        appendMessage("bot", data.reply || "", {
          citations: data.citations || [],
          audioB64: data.audio_b64 || null,
          degraded: Boolean(data.degraded),
        });
      } catch {
        typingEl.remove();
        appendMessage("bot", "Voice service is unavailable right now.", { isError: true });
      } finally {
        setBusy(false);
        inputEl.focus();
      }
    };

    mediaRecorder.start();
    voiceBtn.classList.add("recording");
    recSeconds = 0;
    voiceLabel.textContent = "0:00";
    voiceBtn.title = "Stop recording";
    recTimer = setInterval(() => {
      recSeconds += 1;
      const mins = Math.floor(recSeconds / 60);
      const secs = String(recSeconds % 60).padStart(2, "0");
      voiceLabel.textContent = `${mins}:${secs}`;
    }, 1000);
  } catch {
    resetRecorderUi();
    appendMessage("bot", "Microphone access was denied or is unavailable.", { isError: true });
  }
});

/* ---------- Boot ---------- */
renderWelcome();
checkApiHealth();
inputEl.focus();
