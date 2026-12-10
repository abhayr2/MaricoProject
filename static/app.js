// Demo console: push-to-talk voice calls against the FastAPI backend. No build step, no dependencies.
"use strict";

const $ = (id) => document.getElementById(id);
const MAX_RECORD_MS = 25000; // Sarvam REST STT accepts up to 30 s per clip
const fmt = (n) => "₹" + Number(n || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 });
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const st = {
  selected: null, sessionId: null, ended: false, busy: false,
  audio: null, recorder: null, chunks: [], recTimer: null, recStart: 0, tickTimer: null,
  turn: 0, toolCount: 0, retailers: [], sttReady: false, poorDuringRec: false,
};

// ------------------------------------------------------------------ helpers
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch (_) { /* not JSON */ }
  if (!res.ok) {
    const msg = body && body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText;
    const err = new Error(msg); err.status = res.status; throw err;
  }
  return body;
}
function toast(msg, ms = 4000) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
function setStatus(text, busy = false) { const s = $("status"); s.textContent = text; s.classList.toggle("busy", busy); }
function setControls() {
  const live = !!st.sessionId && !st.ended;
  $("btn-start").disabled = !st.selected || (live) || st.busy;
  $("btn-end").disabled = !live || st.busy;
  $("btn-mic").disabled = !live || (st.busy && !st.recorder);
  $("text-input").disabled = !live || st.busy;
  $("btn-send").disabled = !live || st.busy;
}

// ------------------------------------------------------------------ header + queue
async function loadHealth() {
  try {
    const h = await api("/health");
    st.sttReady = h.stt_provider === "sarvam" && h.sarvam_key_set;
    const tts = h.tts_provider === "sarvam" ? `<span class="badge live">LIVE: Sarvam Bulbul</span>`
      : h.tts_provider === "edge" ? `<span class="badge dev">DEV: edge-tts (free)</span>` : `<span class="badge">TTS off</span>`;
    const stt = h.stt_provider === "sarvam"
      ? `<span class="badge ${h.sarvam_key_set ? "live" : "dev"}">STT: Sarvam ${esc(h.stt_model)}${h.sarvam_key_set ? "" : " (no key)"}</span>`
      : `<span class="badge dev">STT: typed only</span>`;
    const spend = h.sarvam_key_set ? `<span class="badge" id="spend-badge" title="Approximate Sarvam spend since the server started">Sarvam ≈ ₹${h.sarvam_usage.sarvam_inr_est.toFixed(2)}</span>` : "";
    $("badges").innerHTML = `${tts}${stt}${spend}<span class="badge" id="model-badge">Gemini: ${esc(h.gemini_model)}</span>
      <span class="badge">Data as of ${esc(h.as_of_date)}</span>`;
  } catch (e) { $("badges").innerHTML = `<span class="badge">Backend unreachable</span>`; }
}

async function loadQueue() {
  const w = $("window-filter").value;
  const q = new URLSearchParams({ limit: "40", include_dnc: $("show-dnc").checked });
  if (w) q.set("calling_window", w);
  try {
    st.retailers = await api("/retailers?" + q);
  } catch (e) { toast("Could not load queue: " + e.message); return; }
  const maxRatio = Math.max(1, ...st.retailers.filter((r) => !r.do_not_call).map((r) => r.due_ratio || 0));
  $("queue-count").textContent = `· ${st.retailers.filter((r) => !r.do_not_call).length} callable`;
  $("queue").innerHTML = st.retailers.map((r) => {
    const right = r.do_not_call ? `<span class="dnc-badge">DO NOT CALL</span>`
      : `<div>${(r.due_ratio ?? 0).toFixed(2)}× cycle</div><div class="bar"><span style="width:${Math.min(100, (100 * r.due_ratio) / maxRatio)}%"></span></div>`;
    return `<li data-id="${r.retailer_id}" class="${r.do_not_call ? "dnc" : ""} ${st.selected === r.retailer_id ? "sel" : ""}">
      <span class="name">${esc(r.retailer_name)} <span class="muted">· ${r.retailer_id}</span></span>
      <span class="meta">${esc(r.city)} · ${esc(r.language)} · ${esc(r.calling_window)}${r.do_not_call ? "" : ` · ${r.due_sku_count} items due`}</span>
      <span class="urg">${right}</span></li>`;
  }).join("") || `<li class="empty">No retailers in this window.</li>`;
}

$("queue").addEventListener("click", (ev) => {
  const li = ev.target.closest("li[data-id]");
  if (!li || (st.sessionId && !st.ended)) return;
  st.selected = li.dataset.id;
  const r = st.retailers.find((x) => x.retailer_id === st.selected);
  $("selected").innerHTML = `${esc(r.retailer_name)} <span class="muted">· ${esc(r.city)} · ${esc(r.language)}</span>` +
    (r.do_not_call ? ` <span class="dnc-badge">DO NOT CALL</span>` : "");
  document.querySelectorAll(".queue li").forEach((x) => x.classList.toggle("sel", x === li));
  setControls();
});
$("show-dnc").addEventListener("change", loadQueue);
$("window-filter").addEventListener("change", loadQueue);

// ------------------------------------------------------------------ transcript
function addMsg(role, text, pills = [], extraClass = "") {
  const box = $("transcript");
  box.querySelector(".empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role} ${extraClass}`;
  const who = role === "agent" ? "AI agent" : role === "retailer" ? "Retailer" : "";
  el.innerHTML = (who ? `<div class="who">${who}</div>` : "") + esc(text) +
    (pills.length ? `<div class="pills">${pills.join("")}</div>` : "");
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

// ------------------------------------------------------------------ audio
function stopAudio() { if (st.audio) { st.audio.pause(); st.audio = null; } }
function play(b64, mime) {
  stopAudio();
  if (!b64) return;
  st.audio = new Audio(`data:${mime || "audio/mpeg"};base64,${b64}`);
  st.audio.onended = () => { st.audio = null; if (!st.busy && !st.ended) setStatus("Your turn: click the mic to reply"); };
  setStatus("Agent speaking… (click the mic to interrupt)", true);
  st.audio.play().catch(() => setStatus("Autoplay blocked: click anywhere, then use the mic"));
}

// ------------------------------------------------------------------ call lifecycle
$("btn-start").addEventListener("click", async () => {
  if (!st.selected) return;
  st.busy = true; setControls(); setStatus("Dialling…", true);
  $("transcript").innerHTML = ""; resetState();
  try {
    const r = await api("/voice/start-call", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ retailer_id: st.selected }) });
    st.sessionId = r.session_id; st.ended = false;
    addMsg("system", `Call started · session ${r.session_id} · ${r.language}`, [], "info");
    addMsg("agent", r.reply_text, agentPills(r));
    renderState(r.state);
    play(r.audio_b64, r.audio_mime);
    if (!r.audio_b64) setStatus("Your turn (no audio: " + (r.tts_fallback_reason || "TTS off") + ")");
  } catch (e) {
    addMsg("system", (e.status === 409 ? "Call blocked by backend: " : "Could not start call: ") + e.message);
    setStatus("Idle");
  } finally { st.busy = false; setControls(); }
});

$("btn-end").addEventListener("click", async () => {
  if (!st.sessionId) return;
  stopAudio();
  try { const s = await api("/end-call", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: st.sessionId }) }); renderState(s); } catch (e) { toast(e.message); }
  endCall("Call ended from console");
});

function endCall(note) {
  st.ended = true; stopRecording(true);
  addMsg("system", note, [], "info");
  setStatus("Call ended"); setControls(); loadQueue(); loadPulse();
}

function resetState() {
  st.turn = 0; st.toolCount = 0; $("tool-count").textContent = "0";
  $("toollog").innerHTML = `<li class="empty">No tool calls yet.</li>`;
  $("receipt").innerHTML = ""; $("call-events-card").hidden = true;
}

// ------------------------------------------------------------------ push-to-talk
$("btn-mic").addEventListener("click", async () => {
  stopAudio(); // barge-in: talking over the agent stops its audio immediately
  if (st.recorder) { stopRecording(false); return; }
  if (!st.sttReady) { toast("Speech-to-text needs SARVAM_API_KEY and STT_PROVIDER=sarvam in .env. Use the text box for now."); return; }
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (e) { toast("Microphone unavailable (" + e.message + "). Use the text box."); return; }
  const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m)) || "";
  st.recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  st.chunks = [];
  st.recorder.ondataavailable = (ev) => ev.data.size && st.chunks.push(ev.data);
  st.recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    const discard = st.recorder._discard;
    const type = st.recorder.mimeType || "audio/webm";
    st.recorder = null; $("btn-mic").classList.remove("rec"); clearInterval(st.tickTimer); clearTimeout(st.recTimer);
    if (discard) return;
    const blob = new Blob(st.chunks, { type });
    // Sarvam rejects browser WebM/Opus ("audio/webm;codecs=opus"), but WAV is always accepted:
    // decode the clip and re-encode it as 16 kHz mono 16-bit WAV in the browser.
    const poor = st.poorDuringRec || $("poor-line").checked;
    toWav16k(blob)
      .then((wav) => sendTurn({ audio: wav, filename: "turn.wav", poor }))
      .catch((e) => { toast("Could not convert the recording (" + e.message + "). Use the text box."); setStatus("Try again"); });
  };
  st.recorder.start();
  st.recStart = Date.now();
  st.poorDuringRec = $("poor-line").checked;
  $("btn-mic").classList.add("rec");
  st.tickTimer = setInterval(() => setStatus(`Listening… ${((Date.now() - st.recStart) / 1000).toFixed(0)}s (click to send)`, true), 250);
  st.recTimer = setTimeout(() => stopRecording(false), MAX_RECORD_MS);
  setControls();
});

async function toWav16k(blob) {
  const RATE = 16000;
  const raw = await blob.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  let decoded;
  try { decoded = await ctx.decodeAudioData(raw); } finally { ctx.close(); }
  const frames = Math.max(1, Math.ceil(decoded.duration * RATE));
  const off = new OfflineAudioContext(1, frames, RATE);       // resample + downmix to mono
  const src = off.createBufferSource();
  src.buffer = decoded; src.connect(off.destination); src.start();
  const pcm = (await off.startRendering()).getChannelData(0);
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const x = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

function stopRecording(discard) {
  if (!st.recorder) return;
  st.recorder._discard = discard;
  if (st.recorder.state !== "inactive") st.recorder.stop();
}

// Turning the switch on at any point during a recording marks that whole turn as a poor line.
$("poor-line").addEventListener("change", () => { if (st.recorder && $("poor-line").checked) st.poorDuringRec = true; });

$("text-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const text = $("text-input").value.trim();
  if (!text) return;
  $("text-input").value = "";
  stopAudio();
  sendTurn({ text });
});

async function sendTurn({ audio, filename, text, poor }) {
  if (!st.sessionId || st.ended) return;
  st.busy = true; setControls();
  setStatus(audio ? "Transcribing…" : "Thinking…", true);
  const fd = new FormData();
  fd.append("session_id", st.sessionId);
  fd.append("simulate_poor_line", (poor ?? $("poor-line").checked) ? "true" : "false");
  if (audio) fd.append("audio", audio, filename); else fd.append("text_override", text);
  const pending = addMsg("retailer", audio ? "…" : text);
  try {
    const r = await api("/voice/turn", { method: "POST", body: fd });
    st.turn += 1;
    const pills = [];
    if (r.detected_language) pills.push(`<span class="pill">${esc(r.detected_language)}</span>`);
    if (r.asr_confidence !== null && r.asr_confidence !== undefined)
      pills.push(`<span class="pill ${r.low_confidence ? "low" : ""}" title="${esc(r.asr_confidence_source)}">ASR ${Number(r.asr_confidence).toFixed(2)}${r.low_confidence ? " · low" : ""}</span>`);
    else pills.push(`<span class="pill">typed</span>`);
    pending.innerHTML = `<div class="who">Retailer</div>${esc(r.transcript || "(nothing heard)")}<div class="pills">${pills.join("")}</div>`;
    if (r.low_confidence) pending.classList.add("lowconf");
    addMsg("agent", r.reply_text, agentPills(r));
    logTools(r.tool_calls);
    renderState(r.state, r.receipt);
    if (r.gemini_model) $("model-badge").textContent = "Gemini: " + r.gemini_model;
    if (r.sarvam_usage && $("spend-badge")) $("spend-badge").textContent = `Sarvam ≈ ₹${r.sarvam_usage.sarvam_inr_est.toFixed(2)}`;
    loadPulse();
    if (r.call_ended) {
      play(r.audio_b64, r.audio_mime);
      endCall(`Call ended · outcome ${r.outcome || "—"}`);
    } else {
      play(r.audio_b64, r.audio_mime);
      if (!r.audio_b64) setStatus("Your turn");
    }
  } catch (e) {
    pending.remove();
    addMsg("system", "Turn failed: " + e.message);
    setStatus("Try again");
  } finally { st.busy = false; setControls(); }
}

function agentPills(r) {
  const p = [];
  if (r.tts_voice) p.push(`<span class="pill">${esc(r.tts_provider)} · ${esc(r.tts_voice)}</span>`);
  if (r.tts_provider === "none") p.push(`<span class="pill" title="${esc(r.tts_fallback_reason || "")}">no audio</span>`);
  else if (r.tts_fallback_reason) p.push(`<span class="pill low" title="${esc(r.tts_fallback_reason)}">TTS fallback</span>`);
  return p;
}

// ------------------------------------------------------------------ right panel
function renderState(s, receipt) {
  if (!s) return;
  const iv = s.identity_verified === true ? ["good", "Identity verified"] : s.identity_verified === false ? ["bad", "Wrong person"] : ["warn", "Identity not verified"];
  const rb = s.readback_done ? ["good", "Read-back done"] : s.cart.lines.length ? ["warn", "Read-back pending"] : ["", "Read-back —"];
  const out = s.outcome ? [s.outcome === "ORDER_PLACED" ? "good" : s.outcome === "DNC" ? "bad" : "", `Outcome: ${s.outcome}`] : null;
  $("context-chips").innerHTML = [
    `<span class="chip">${esc(s.retailer?.name || s.retailer_id)} · ${s.retailer_id}</span>`,
    `<span class="chip">Distributor ${s.distributor_id}</span>`,
    `<span class="chip ${iv[0]}">${iv[1]}</span>`, `<span class="chip ${rb[0]}">${rb[1]}</span>`,
    out ? `<span class="chip ${out[0]}">${out[1]}</span>` : "",
  ].join("");

  const lines = s.cart.lines;
  const prev = renderState._prev || {};
  $("cart-body").innerHTML = lines.length ? lines.map((l) => `<tr class="${prev[l.sku_id] !== l.quantity ? "flash" : ""}">
      <td>${l.sku_id}</td><td>${esc(l.product_name)} <span class="muted">${esc(l.pack_size)}</span></td>
      <td class="num">${l.quantity} <span class="muted">${esc(l.selling_unit)}</span></td><td class="num">${fmt(l.unit_billing_price_inr)}</td>
      <td class="num">${fmt(l.retailer_margin_per_unit_inr)}</td><td class="num">${fmt(l.line_total_inr)}</td></tr>`).join("")
    : `<tr><td colspan="6" class="empty">${s.final_order ? "Order placed (see receipt)." : "No items yet."}</td></tr>`;
  renderState._prev = Object.fromEntries(lines.map((l) => [l.sku_id, l.quantity]));
  $("grand-total").textContent = fmt(s.final_order ? s.final_order.total_billing_value_inr : s.cart.grand_total_inr);
  if (s.final_order && !lines.length) {
    $("cart-body").innerHTML = s.final_order.items.map((l) => `<tr><td>${l.sku_id}</td><td>${esc(l.product_name)} <span class="muted">${esc(l.pack_size)}</span></td>
      <td class="num">${l.quantity}</td><td class="num">${fmt(l.unit_billing_price_inr)}</td><td class="num">${fmt(l.retailer_margin_per_unit_inr)}</td><td class="num">${fmt(l.line_total_inr)}</td></tr>`).join("");
  }

  const ev = s.crm_events || [];
  $("call-events-card").hidden = !ev.length;
  $("call-events").innerHTML = ev.map((e) => `<li><span class="etype">${e.event_type}</span>${esc(e.notes || "")}${e.callback_time ? ` · <b>${esc(e.callback_time)}</b>` : ""}</li>`).join("");

  if (receipt) {
    $("receipt").innerHTML = `<div class="receipt"><div class="wa-head"><span>WhatsApp · to ${esc(receipt.to)}</span><span>${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span></div>
      <div class="bubble">${esc(receipt.text).replace(/\*(.+?)\*/g, "<b>$1</b>")}</div><div class="sim">Simulated message: nothing is actually sent (synthetic contact ID).</div></div>`;
  }
}

function logTools(calls) {
  if (!calls || !calls.length) return;
  const log = $("toollog");
  log.querySelector(".empty")?.remove();
  for (const c of calls) {
    st.toolCount += 1;
    const ok = c.result && c.result.ok !== false;
    const li = document.createElement("li");
    li.innerHTML = `<div class="tl-head"><span class="tname">${esc(c.name)}</span>
      <span class="tstat ${ok ? "" : "err"}">${ok ? "OK" : esc(c.result.error || "ERROR")}</span><span class="turn">turn ${st.turn}</span></div>
      ${!ok && c.result.message ? `<div class="muted" style="font-size:12px;margin-top:4px">${esc(c.result.message)}</div>` : ""}
      <details><summary>input / output</summary><pre>${esc(JSON.stringify(c.args, null, 2))}</pre><pre>${esc(JSON.stringify(c.result, null, 2))}</pre></details>`;
    log.appendChild(li);
  }
  $("tool-count").textContent = st.toolCount;
}

// ------------------------------------------------------------------ market pulse
async function loadPulse() {
  let p;
  try { p = await api("/market-pulse"); } catch (_) { return; }
  const s = p.summary;
  $("pulse-tiles").innerHTML = [
    [s.orders, "orders captured"], [fmt(s.order_value_inr), "order value"],
    [fmt(s.lost_sales_value_inr), "lost to stock-outs", "bad"], [s.calls_with_outcome, "calls completed"],
  ].map(([v, l, c]) => `<div class="tile ${c || ""}"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
  const list = (title, items, fn) => `<div class="card"><h3>${title} <span class="muted">(${items.length})</span></h3>
    <ul>${items.slice(0, 8).map(fn).join("") || `<li class="muted">None yet</li>`}</ul></div>`;
  $("pulse-lists").innerHTML =
    list("Stock-outs / lost sales", p.lost_sales, (x) => `<li><b>${esc(x.product)}</b>${esc(x.retailer)} · wanted ${x.requested_qty ?? "?"}, had ${x.available_qty}${x.lost_value_inr ? ` · <b style="display:inline;color:var(--bad)">${fmt(x.lost_value_inr)}</b>` : ""}</li>`) +
    list("Competitor activity", p.competitor_insights, (x) => `<li><b>${esc(x.retailer)}</b>${esc(x.notes)}</li>`) +
    list("Complaints & escalations", p.complaints_escalations, (x) => `<li><b>${esc(x.type)} · ${esc(x.retailer)}</b>${esc(x.notes)}</li>`) +
    list("Callbacks", p.callbacks, (x) => `<li><b>${esc(x.retailer)}</b>${esc(x.callback_time || "")} · ${esc(x.notes)}</li>`) +
    list("Do-not-call updates", p.dnc_updates, (x) => `<li><b>${esc(x.retailer)}</b>${esc(x.notes)}</li>`) +
    list("Discount requests", p.discount_requests, (x) => `<li><b>${esc(x.retailer)}</b>${esc(x.notes)}</li>`);
}

// ------------------------------------------------------------------ tabs + boot
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + t.dataset.tab));
  if (t.dataset.tab === "pulse") loadPulse();
}));

loadHealth(); loadQueue(); loadPulse(); setControls();
