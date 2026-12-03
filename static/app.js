"use strict";

const $ = (id) => document.getElementById(id);

const state = { videoId: null, player: null, playerReady: false, busy: false };

// ---------- helpers ----------

async function api(path, body) {
  const res = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error */ }
  if (!res.ok) {
    let msg = data && data.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join("; ");
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return data;
}

function formatTime(seconds) {
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

function setButtonLoading(btn, loading, label) {
  btn.disabled = loading;
  btn.innerHTML = loading ? `<span class="spinner"></span>${label}` : label;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal, safe markdown: text is HTML-escaped first, then a small set of
// formatting (bold, italic, inline code, bullet/numbered lists, paragraphs) is applied.
function renderMarkdown(md) {
  const inline = (s) =>
    escapeHtml(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");

  const out = [];
  let list = null;
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };

  for (const raw of md.split(/\r?\n/)) {
    const line = raw.trim();
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (bullet || numbered) {
      const tag = bullet ? "ul" : "ol";
      if (list !== tag) { closeList(); out.push(`<${tag}>`); list = tag; }
      out.push(`<li>${inline((bullet || numbered)[1])}</li>`);
    } else if (!line) {
      closeList();
    } else {
      closeList();
      out.push(heading ? `<p><strong>${inline(heading[1])}</strong></p>` : `<p>${inline(line)}</p>`);
    }
  }
  closeList();
  return out.join("");
}

// ---------- player ----------

function loadPlayer(videoId) {
  if (state.player && state.playerReady) {
    state.player.cueVideoById(videoId);
    return;
  }
  const create = () => {
    state.player = new YT.Player("player", {
      videoId,
      playerVars: { rel: 0, modestbranding: 1 },
      events: { onReady: () => { state.playerReady = true; } },
    });
  };
  if (window.YT && window.YT.Player) create();
  else window.onYouTubeIframeAPIReady = create;
}

function seekTo(seconds) {
  if (state.player && state.playerReady) {
    state.player.seekTo(seconds, true);
    state.player.playVideo();
  } else {
    window.open(`https://www.youtube.com/watch?v=${state.videoId}&t=${Math.floor(seconds)}s`, "_blank");
  }
}

// ---------- chat rendering ----------

function addMessage(role, text) {
  $("empty-state")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  $("messages").appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function addTyping() {
  const el = addMessage("bot", "");
  el.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  return el;
}

function renderSources(container, sources) {
  if (!sources || !sources.length) return;
  const details = document.createElement("details");
  details.className = "sources";
  const summary = document.createElement("summary");
  summary.textContent = `Sources from the video (${sources.length})`;
  details.appendChild(summary);

  for (const src of sources) {
    const row = document.createElement("div");
    row.className = "source";
    const ts = document.createElement("button");
    ts.type = "button";
    ts.className = "ts";
    ts.textContent = formatTime(src.start);
    ts.title = "Jump to this moment";
    ts.addEventListener("click", () => seekTo(src.start));
    const p = document.createElement("p");
    p.textContent = src.text;
    row.append(ts, p);
    details.appendChild(row);
  }
  container.appendChild(details);
}

function resetChat() {
  $("messages").innerHTML = `
    <div class="empty" id="empty-state">
      <p>Video ready. Try asking:</p>
      <div class="suggestions">
        <button type="button" class="chip">Summarize the video</button>
        <button type="button" class="chip">What are the key points discussed?</button>
        <button type="button" class="chip">Who is speaking and what is their background?</button>
      </div>
    </div>`;
}

// ---------- actions ----------

async function loadVideo(event) {
  event.preventDefault();
  if (state.busy) return;
  const url = $("video-url").value.trim();
  const btn = $("load-btn");
  $("form-error").hidden = true;
  state.busy = true;
  setButtonLoading(btn, true, "Indexing…");
  try {
    const info = await api("/api/videos", { url });
    state.videoId = info.video_id;
    $("video-title").textContent = info.title || info.video_id;
    $("video-stats").textContent =
      `Transcript language: ${info.language} · ${info.chunks} chunks indexed`;
    $("intro").hidden = true;
    $("workspace").hidden = false;
    resetChat();
    loadPlayer(info.video_id);
    $("question").focus();
  } catch (err) {
    $("form-error").textContent = err.message;
    $("form-error").hidden = false;
  } finally {
    state.busy = false;
    setButtonLoading(btn, false, "Load video");
  }
}

async function ask(question) {
  question = question.trim();
  if (!question || !state.videoId || state.busy) return;
  state.busy = true;
  const btn = $("ask-btn");
  btn.disabled = true;
  addMessage("user", question);
  $("question").value = "";
  autoGrow();
  const reply = addTyping();
  try {
    const data = await api("/api/chat", { video_id: state.videoId, question });
    reply.classList.add("md");
    reply.innerHTML = renderMarkdown(data.answer);
    renderSources(reply, data.sources);
  } catch (err) {
    reply.classList.add("error");
    reply.textContent = err.message;
  } finally {
    state.busy = false;
    btn.disabled = false;
    reply.scrollIntoView({ behavior: "smooth", block: "end" });
  }
}

function autoGrow() {
  const ta = $("question");
  ta.style.height = "auto";
  ta.style.height = `${Math.min(ta.scrollHeight, 140)}px`;
}

// ---------- wiring ----------

$("video-form").addEventListener("submit", loadVideo);
$("chat-form").addEventListener("submit", (e) => { e.preventDefault(); ask($("question").value); });
$("question").addEventListener("input", autoGrow);
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ask($("question").value);
  }
});
$("messages").addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) ask(e.target.textContent);
});

api("/api/health")
  .then((h) => {
    if (!h.api_key_configured) {
      const pill = $("status-pill");
      pill.textContent = "GROQ_API_KEY not set";
      pill.hidden = false;
    }
  })
  .catch(() => {});
