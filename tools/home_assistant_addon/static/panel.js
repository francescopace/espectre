/* SPDX-License-Identifier: GPL-3.0-only */
"use strict";

const $ = (id) => document.getElementById(id);
let csrf = "", connectTask = null, reconnectTimer = null, pageActive = true;
let streamSocket = null;
const base = new URL(location.pathname.endsWith("/") ? location.pathname : `${location.pathname}/`, location.origin);

async function api(path, body) {
  const response = await fetch(new URL(`api/${path}`, base), {
    method: body ? "POST" : "GET",
    headers: body ? {"Content-Type": "application/json", "X-ESPectre-CSRF": csrf} : {},
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
    signal: AbortSignal.timeout(45000),
  });
  if (!response.ok) {
    let message = `Home Assistant unavailable (${response.status}).`;
    if (response.headers.get("content-type")?.includes("application/json")) {
      message = (await response.json()).error || message;
    }
    throw Object.assign(new Error(message), {status: response.status});
  }
  return response.json();
}

function notice(message, error = false) {
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
}

function showGeneratorError(generator) {
  const banner = $("generator-error");
  const message = generator?.error || "";
  if (banner.textContent !== message) {
    banner.textContent = message;
    banner.hidden = !message;
  }
}

function noticeFailure(error, fallback) {
  // Ingress rejects an expired session cookie. Home Assistant normally renews it only on page load.
  const expired = error.status === 401;
  notice(expired ? "Home Assistant session expired. Reload the page." : fallback, true);
}

function scheduleStream(delay = 0) {
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  if (!pageActive || document.hidden) {
    const socket = streamSocket;
    streamSocket = null;
    socket?.close();
    return;
  }
  if (!streamSocket && !connectTask) reconnectTimer = setTimeout(connectStream, delay);
}

function connectStream() {
  if (!pageActive || document.hidden || connectTask || streamSocket) return;
  connectTask = openStream().catch(error => {
    noticeFailure(error, "Connection lost. Reconnecting…");
  }).finally(() => {
    connectTask = null;
    scheduleStream(2000);
  });
}

async function openStream() {
  await loadStatus();
  if (!pageActive || document.hidden) return;
  const url = new URL("api/stream", base);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(url);
  streamSocket = socket;
  socket.onopen = () => {
    if (streamSocket === socket) socket.send(JSON.stringify({csrf}));
  };
  socket.onmessage = event => {
    if (streamSocket !== socket) return;
    const data = JSON.parse(event.data);
    showGeneratorError(data.generator);
    if (data.devices) {
      window.espectreManager?.samples(data.devices);
      notice(data.error || "", Boolean(data.error));
    }
  };
  socket.onclose = () => {
    if (streamSocket !== socket) return;
    streamSocket = null;
    window.espectreManager?.offline();
    notice("Connection lost. Reconnecting…", true);
    scheduleStream(2000);
  };
  socket.onerror = () => socket.close();
}

async function loadStatus() {
  const status = await api("status");
  csrf = status.csrf;
  showGeneratorError(status.generator);
}

// Use the HA route's installed slug, including local/repository prefixes.
try {
  const slug = window.parent.location.pathname.split("/").filter(Boolean).pop();
  if (/^[a-zA-Z0-9_-]+_espectre_traffic_generator$/.test(slug || "")) {
    $("addon-settings").href = `/config/app/${encodeURIComponent(slug)}/config`;
  }
} catch {
  // Standalone previews or cross-origin embeds keep the Apps overview link.
}
document.addEventListener("visibilitychange", () => scheduleStream());
window.addEventListener("pagehide", () => { pageActive = false; scheduleStream(); });
window.addEventListener("pageshow", () => { pageActive = true; scheduleStream(); });
scheduleStream();
