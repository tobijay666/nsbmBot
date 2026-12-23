const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const voiceBtn = document.getElementById("voice-btn");

const modeToggle = document.getElementById("mode-toggle");
const faceStage = document.getElementById("face-stage");
const faceAvatar = document.getElementById("face-avatar");
const faceStatus = document.getElementById("face-status");
const faceSubtitle = document.getElementById("face-subtitle");
const faceTalkBtn = document.getElementById("face-talk-btn");

const API_BASE = window.location.port === "8080" ? "http://localhost:8000" : "";
const CHAT_URL = `${API_BASE}/v1/chat`;
const VOICE_URL = `${API_BASE}/v1/voice/query`;

let sessionId = null;
let mediaRecorder = null;
let audioChunks = [];

function appendMessage(role, text, citations = []) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrap.appendChild(bubble);

  if (citations.length > 0) {
    const cites = document.createElement("div");
    cites.className = "citations";
    cites.textContent = "Sources: " + citations.map((c) => c.title || c.doc_id).join(", ");
    wrap.appendChild(cites);
  }

  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setFaceState(state, statusText) {
  if (!faceAvatar || !faceStatus) return;
  faceAvatar.className = `face-avatar ${state}`;
  if (statusText) {
    faceStatus.textContent = statusText;
  }
  if (faceTalkBtn) {
    faceTalkBtn.classList.toggle("active", state === "listening");
    faceTalkBtn.textContent = state === "listening" ? "Stop Listening" : "Tap to Speak";
  }
}

function playVoiceReply(data, onEnd) {
  if (data.audio_b64) {
    const audio = new Audio(`data:audio/wav;base64,${data.audio_b64}`);
    audio.onended = () => onEnd?.();
    audio.onerror = () => onEnd?.();
    audio.play().catch(() => onEnd?.());
    return;
  }
  if ("speechSynthesis" in window && data.reply) {
    const utter = new SpeechSynthesisUtterance(data.reply);
    utter.onend = () => onEnd?.();
    utter.onerror = () => onEnd?.();
    window.speechSynthesis.speak(utter);
    return;
  }
  onEnd?.();
}

async function toggleVoiceCapture({ onListening, onThinking, onResult, onError }) {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (ev) => audioChunks.push(ev.data);
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      onThinking?.();

      const blob = new Blob(audioChunks, { type: "audio/webm" });
      const fd = new FormData();
      fd.append("audio", blob, "query.webm");
      if (sessionId) fd.append("session_id", sessionId);
      fd.append("channel", "web");

      try {
        const resp = await fetch(VOICE_URL, { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) {
          onError?.(data?.error?.message || "Voice request failed.");
          return;
        }
        sessionId = data.session_id;
        onResult?.(data);
      } catch {
        onError?.("Voice service unavailable.");
      }
    };
    mediaRecorder.start();
    onListening?.();
  } catch {
    onError?.("Microphone access was denied or is unavailable.");
  }
}

if (modeToggle) {
  modeToggle.addEventListener("change", () => {
    const faceMode = modeToggle.checked;
    messagesEl.hidden = faceMode;
    formEl.hidden = faceMode;
    faceStage.hidden = !faceMode;
    if (faceMode) {
      setFaceState("idle", "Ready — Tap to Speak");
    }
  });
}

formEl.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = inputEl.value.trim();
  if (!message) return;
  inputEl.value = "";
  appendMessage("user", message);

  try {
    const resp = await fetch(CHAT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId, channel: "web" }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      appendMessage("bot", data?.error?.message || "Something went wrong.");
      return;
    }
    sessionId = data.session_id;
    appendMessage("bot", data.reply, data.citations || []);
  } catch {
    appendMessage("bot", "Unable to reach the assistant API right now.");
  }
});

voiceBtn.addEventListener("click", () => {
  toggleVoiceCapture({
    onListening: () => {
      voiceBtn.textContent = "Stop";
    },
    onThinking: () => {
      voiceBtn.textContent = "Mic";
    },
    onResult: (data) => {
      if (data.transcript) appendMessage("user", data.transcript);
      appendMessage("bot", data.reply, data.citations || []);
      playVoiceReply(data);
    },
    onError: (msg) => {
      voiceBtn.textContent = "Mic";
      appendMessage("bot", msg);
    },
  });
});

if (faceTalkBtn) {
  faceTalkBtn.addEventListener("click", () => {
    toggleVoiceCapture({
      onListening: () => {
        setFaceState("listening", "Listening...");
      },
      onThinking: () => {
        setFaceState("thinking", "Thinking...");
      },
      onResult: (data) => {
        if (faceSubtitle) {
          faceSubtitle.textContent = data.reply || "";
        }
        setFaceState("speaking", "Speaking...");
        playVoiceReply(data, () => {
          setFaceState("idle", "Ready — Tap to Speak");
        });
      },
      onError: (msg) => {
        if (faceSubtitle) {
          faceSubtitle.textContent = msg;
        }
        setFaceState("idle", "Ready — Tap to Speak");
      },
    });
  });
}
