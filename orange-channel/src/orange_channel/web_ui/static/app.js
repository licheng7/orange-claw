const config = window.ORANGE_WEB_UI_CONFIG || {};
const gatewayUrl = trimTrailingSlash(config.gatewayUrl || "http://127.0.0.1:8080");
const autoGenerateUserId = config.autoGenerateUserId !== false;

const USER_ID_KEY = "orange.web.user_id";
const SESSION_ID_KEY = "orange.web.session_id";
const DEVICE_USER_ID_PATTERN = /^device-[0-9a-f]{32}$/;
const ONLY_ATTACHMENT_PROMPT = "请解析附件内容。";
const MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024;
// Mirrors the gateway SUPPORTED_MIME_TYPES whitelist (orange_gateway/attachments.py). Extensions
// map to the canonical MIME the gateway validates against, since browsers leave file.type empty
// for some types (e.g. .md).
const ATTACHMENT_MIME_BY_EXTENSION = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  bmp: "image/bmp",
  pdf: "application/pdf",
  doc: "application/msword",
  docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  xls: "application/vnd.ms-excel",
  xlsx: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  md: "text/markdown",
  markdown: "text/markdown",
  txt: "text/plain",
};

const statusEl = document.querySelector("#connection-status");
const connectButton = document.querySelector("#connect-button");
const newSessionButton = document.querySelector("#new-session-button");
const messagesEl = document.querySelector("#messages");
const progressEl = document.querySelector("#progress-status");
const form = document.querySelector("#composer");
const input = document.querySelector("#message-input");
const tenantInput = document.querySelector("#tenant-id");
const userInput = document.querySelector("#user-id");
const sessionInput = document.querySelector("#session-id");
const attachInput = document.querySelector("#attachment-input");
const attachButton = document.querySelector("#attach-button");
const attachmentBar = document.querySelector("#attachment-bar");
const attachmentNameEl = document.querySelector("#attachment-name");
const attachmentClearButton = document.querySelector("#attachment-clear");
const stopButton = document.querySelector("#stop-button");

const SSE_EVENTS = [
  "started",
  "delta",
  "trace",
  "reasoning",
  "ask",
  "done",
  "error",
  "canceled",
  "queued",
  "queue_position_changed",
  "delivery_ack",
  "scheduled_task.completed",
];

let eventSource = null;
let activeAssistantMessage = null;
let activeAssistantText = "";
let pendingInterruptId = null;
let pendingAttachment = null;
let currentTraceId = null;
let chatPending = false;
// Fused thinking stream for the active turn: the DOM container and an ordered list of
// {source, text} entries where source is "reasoning" (raw model thinking) or "progress"
// (execution trace). The channel builds this queue and renders both parts together,
// separate from the final answer.
let thinkingMessage = null;
let thinkingStream = [];
const seenDeliveryKeys = new Set();

document.title = config.pageTitle || "Orange Claw Web UI";
userInput.value = resolveInitialUserId();
sessionInput.value = getOrCreateSessionId();
tenantInput.value = config.defaultTenantId || userInput.value;

connectButton.addEventListener("click", () => {
  if (eventSource) {
    disconnect();
    return;
  }
  connect();
});

newSessionButton.addEventListener("click", () => {
  startNewSession();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await submitComposer();
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && chatPending) {
    event.preventDefault();
    cancelActiveChat();
  }
});

attachButton.addEventListener("click", () => attachInput.click());
attachInput.addEventListener("change", () => {
  const file = attachInput.files && attachInput.files[0];
  if (file) {
    void stagePendingAttachment(file);
  }
  attachInput.value = "";
});
attachmentClearButton.addEventListener("click", clearPendingAttachment);
stopButton.addEventListener("click", cancelActiveChat);

[userInput, sessionInput, tenantInput].forEach((el) => {
  el.addEventListener("change", persistIdentityInputs);
});

connect();

function connect() {
  disconnect();
  const params = new URLSearchParams({
    tenant_id: tenantInput.value.trim() || "default",
    user_id: userInput.value.trim() || "default",
    session_id: sessionInput.value.trim() || "default",
  });
  eventSource = new EventSource(`${gatewayUrl}/v1/channels/langchain-web/events?${params}`);
  eventSource.onopen = () => {
    statusEl.textContent = "Connected";
    connectButton.textContent = "Disconnect";
  };
  // The gateway emits NAMED SSE events (event: delta, event: done, ...), so onmessage alone never
  // fires for them. Register an explicit listener per signal type, plus onmessage as a fallback
  // for any unnamed frame.
  for (const name of SSE_EVENTS) {
    eventSource.addEventListener(name, (event) => onSseFrame(event));
  }
  eventSource.onmessage = (event) => onSseFrame(event);
  eventSource.onerror = () => {
    statusEl.textContent = "Reconnecting";
  };
}

function disconnect() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  statusEl.textContent = "Disconnected";
  connectButton.textContent = "Connect";
}

function onSseFrame(event) {
  let parsed;
  try {
    parsed = JSON.parse(event.data);
  } catch (error) {
    return;
  }
  handleGatewayEvent(parsed);
}

async function submitComposer() {
  const content = input.value.trim();
  const attachment = pendingAttachment;
  if (!content && !attachment) {
    return;
  }
  input.value = "";
  activeAssistantMessage = null;
  activeAssistantText = "";
  resetThinkingStream();
  const messageText = content || (attachment ? ONLY_ATTACHMENT_PROMPT : "");
  const replyToInterruptId = pendingInterruptId;
  pendingInterruptId = null;
  const displayText = attachment ? `${messageText}\n📎 ${attachment.filename}` : messageText;
  appendMessage("user", displayText);
  clearPendingAttachment();
  await sendMessage(messageText, {
    attachment,
    replyToInterruptId,
  });
}

async function sendMessage(content, { attachment = null, replyToInterruptId = null } = {}) {
  currentTraceId = `web-${crypto.randomUUID()}`;
  setChatPending(true);
  const payload = {
    type: replyToInterruptId ? "interrupt.reply" : "chat.message",
    message_id: crypto.randomUUID(),
    trace_id: currentTraceId,
    tenant_id: tenantInput.value.trim() || "default",
    user_id: userInput.value.trim() || "default",
    conversation_id: sessionInput.value.trim() || "default",
    session_id: sessionInput.value.trim() || "default",
    content,
    timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
    metadata: { client: "orange-channel-web-ui" },
  };
  if (replyToInterruptId) {
    payload.reply_to_interrupt_id = replyToInterruptId;
  }
  if (attachment) {
    payload.attachments = [attachment];
  }
  try {
    const response = await fetch(`${gatewayUrl}/v1/channels/langchain-web/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      appendMessage("system", data.detail || `Gateway returned ${response.status}`);
      setChatPending(false);
      return;
    }
    // Synchronous (Kafka-disabled) mode returns the full rendered event list inline; async mode
    // returns only delivery_ack/queued and the rest arrive over SSE. handleGatewayEvent dedupes.
    for (const item of data.events || []) {
      handleGatewayEvent(item);
    }
  } catch (error) {
    appendMessage("system", `Request failed: ${error.message}`);
    setChatPending(false);
  }
}

async function cancelActiveChat() {
  if (!chatPending) {
    return;
  }
  try {
    await fetch(`${gatewayUrl}/v1/channels/langchain-web/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: userInput.value.trim() || "default",
        session_id: sessionInput.value.trim() || "default",
        trace_id: currentTraceId || "",
      }),
    });
  } catch (error) {
    appendMessage("system", `Cancel failed: ${error.message}`);
  }
}

function handleGatewayEvent(event) {
  if (!event || typeof event !== "object") {
    return;
  }
  if (isDuplicateEvent(event)) {
    return;
  }
  const type = event.event || event.type || "";
  const payload = event.payload || {};
  switch (type) {
    case "started":
      setChatPending(true);
      resetThinkingStream();
      setProgress("正在思考…");
      return;
    case "delta":
      appendDelta(payload.content || payload.text || "");
      return;
    case "trace":
      handleTrace(payload);
      return;
    case "reasoning":
      appendThinking("reasoning", payload.content || payload.text || "");
      return;
    case "ask":
      handleAsk(payload);
      return;
    case "done":
      finalizeAssistant();
      setChatPending(false);
      setProgress("");
      return;
    case "error":
      appendMessage("system", payload.message || "Agent error.");
      finalizeAssistant();
      setChatPending(false);
      setProgress("");
      return;
    case "canceled":
      appendMessage("system", "已取消。");
      finalizeAssistant();
      setChatPending(false);
      setProgress("");
      return;
    case "queued":
      setProgress(`排队中（第 ${payload.queue_position ?? 0} 位）…`);
      return;
    case "queue_position_changed":
      handleQueuePositions(payload.items || []);
      return;
    case "delivery_ack":
      return;
    case "scheduled_task.completed": {
      // A scheduled task fired and produced output while this session was online.
      const taskContent = payload.content || "定时任务已完成。";
      appendMessage("system", `⏰ 定时任务完成：${taskContent}`);
      return;
    }
    case "message":
      // Legacy/fallback shape: render as a complete assistant message.
      appendMessage("assistant", payload.content || payload.text || "");
      return;
    default:
      return;
  }
}

function appendDelta(content) {
  if (!content) {
    return;
  }
  setProgress("");
  if (!activeAssistantMessage) {
    activeAssistantMessage = appendMessage("assistant", "");
    activeAssistantText = "";
  }
  activeAssistantText += content;
  activeAssistantMessage.textContent = activeAssistantText;
  scrollMessages();
}

function finalizeAssistant() {
  if (activeAssistantMessage && activeAssistantText) {
    activeAssistantMessage.innerHTML = renderMarkdown(activeAssistantText);
  }
  activeAssistantMessage = null;
  activeAssistantText = "";
}

function handleTrace(payload) {
  const kind = String(payload.kind || "");
  if (kind === "waiting_for_model") {
    return;
  }
  const message = String(payload.message || "").trim();
  if (message) {
    setProgress(message);
    appendThinking("progress", message);
  }
}

function appendThinking(source, text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) {
    return;
  }
  thinkingStream.push({ source, text: cleaned });
  if (!thinkingMessage) {
    thinkingMessage = appendMessage("thinking", "");
  }
  thinkingMessage.replaceChildren();
  for (const entry of thinkingStream) {
    const line = document.createElement("div");
    line.className = entry.source === "reasoning" ? "thinking-reasoning" : "thinking-progress";
    line.textContent =
      entry.source === "reasoning" ? `思考> ${entry.text}` : `progress> ${entry.text}`;
    thinkingMessage.appendChild(line);
  }
  scrollMessages();
}

function resetThinkingStream() {
  thinkingMessage = null;
  thinkingStream = [];
}

function handleAsk(payload) {
  finalizeAssistant();
  pendingInterruptId = payload.interrupt_id || null;
  setChatPending(false);
  setProgress("");
  const item = appendMessage("ask", "");
  const question = document.createElement("div");
  question.className = "ask-question";
  question.textContent = payload.message || "";
  item.appendChild(question);
  const options = Array.isArray(payload.options) ? payload.options : [];
  if (options.length) {
    const list = document.createElement("div");
    list.className = "ask-options";
    options.forEach((option, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "ask-option";
      button.textContent = `${index + 1}. ${option}`;
      button.addEventListener("click", () => {
        input.value = String(option);
        form.requestSubmit();
      });
      list.appendChild(button);
    });
    item.appendChild(list);
  }
  scrollMessages();
}

function handleQueuePositions(items) {
  const mine = items.find((entry) => entry && entry.trace_id === currentTraceId);
  if (mine) {
    setProgress(`排队中（第 ${mine.queue_position ?? 0} 位）…`);
  }
}

// --- identity & session -----------------------------------------------------

function resolveInitialUserId() {
  const stored = readStorage(USER_ID_KEY);
  if (stored && DEVICE_USER_ID_PATTERN.test(stored)) {
    return stored;
  }
  if (autoGenerateUserId) {
    const generated = newDeviceUserId();
    writeStorage(USER_ID_KEY, generated);
    return generated;
  }
  return config.defaultUserId || "default";
}

function getOrCreateSessionId() {
  const stored = readStorage(SESSION_ID_KEY);
  if (stored) {
    return stored;
  }
  const created = newSessionId();
  writeStorage(SESSION_ID_KEY, created);
  return created;
}

function startNewSession() {
  const created = newSessionId();
  writeStorage(SESSION_ID_KEY, created);
  sessionInput.value = created;
  messagesEl.replaceChildren();
  activeAssistantMessage = null;
  activeAssistantText = "";
  pendingInterruptId = null;
  setChatPending(false);
  setProgress("");
  appendMessage("system", "已开启新会话。");
  if (eventSource) {
    connect();
  }
}

function persistIdentityInputs() {
  const userId = userInput.value.trim();
  if (userId) {
    writeStorage(USER_ID_KEY, userId);
  }
  const sessionId = sessionInput.value.trim();
  if (sessionId) {
    writeStorage(SESSION_ID_KEY, sessionId);
  }
  if (eventSource) {
    connect();
  }
}

function newDeviceUserId() {
  return `device-${crypto.randomUUID().replace(/-/g, "")}`;
}

function newSessionId() {
  return `web-${crypto.randomUUID()}`;
}

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch (error) {
    return null;
  }
}

function writeStorage(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch (error) {
    // Private mode / disabled storage: fall back to in-memory only.
  }
}

// --- attachments ------------------------------------------------------------

async function stagePendingAttachment(file) {
  const extension = file.name.split(".").pop().toLowerCase();
  const mimeType = ATTACHMENT_MIME_BY_EXTENSION[extension];
  if (!mimeType) {
    appendMessage("system", `Unsupported attachment type: .${extension}`);
    return;
  }
  if (file.size > MAX_ATTACHMENT_BYTES) {
    appendMessage("system", "Attachment exceeds the 10 MiB limit.");
    return;
  }
  try {
    const contentBase64 = await readFileAsBase64(file);
    pendingAttachment = {
      filename: file.name,
      mime_type: mimeType,
      size_bytes: file.size,
      content_base64: contentBase64,
    };
    attachmentNameEl.textContent = `📎 ${file.name} (${formatBytes(file.size)})`;
    attachmentBar.hidden = false;
  } catch (error) {
    appendMessage("system", `Could not read attachment: ${error.message}`);
  }
}

function clearPendingAttachment() {
  pendingAttachment = null;
  attachmentNameEl.textContent = "";
  attachmentBar.hidden = true;
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error || new Error("read error"));
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.readAsDataURL(file);
  });
}

function formatBytes(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// --- rendering helpers ------------------------------------------------------

function appendMessage(role, text) {
  const item = document.createElement("article");
  item.className = `message ${role}`;
  if (text) {
    item.textContent = text;
  }
  messagesEl.appendChild(item);
  scrollMessages();
  return item;
}

function scrollMessages() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setProgress(text) {
  if (text) {
    progressEl.textContent = text;
    progressEl.hidden = false;
  } else {
    progressEl.textContent = "";
    progressEl.hidden = true;
  }
}

function setChatPending(pending) {
  chatPending = pending;
  stopButton.disabled = !pending;
}

function isDuplicateEvent(event) {
  const type = event.event || event.type || "";
  // Delta/trace/reasoning are intentionally repeated streaming frames; never dedupe them.
  if (type === "delta" || type === "trace" || type === "reasoning" || !type) {
    return false;
  }
  const key =
    event.delivery_id ||
    `${type}:${event.trace_id || ""}:${event.message_id || ""}`;
  if (seenDeliveryKeys.has(key)) {
    return true;
  }
  seenDeliveryKeys.add(key);
  if (seenDeliveryKeys.size > 500) {
    // Bound the dedupe set so a long session does not grow it without limit.
    const oldest = seenDeliveryKeys.values().next().value;
    seenDeliveryKeys.delete(oldest);
  }
  return false;
}

// Minimal, dependency-free, XSS-safe markdown renderer: escape first, then apply a small subset
// (code blocks, inline code, bold, italic, links, unordered lists, line breaks).
function renderMarkdown(text) {
  const escaped = escapeHtml(text);
  const codeBlocks = [];
  let working = escaped.replace(/```([\s\S]*?)```/g, (match, code) => {
    const token = ` CB${codeBlocks.length} `;
    codeBlocks.push(`<pre><code>${code.replace(/^\n/, "")}</code></pre>`);
    return token;
  });
  working = working.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  working = working.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  working = working.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  working = working.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>',
  );
  working = renderLists(working);
  working = working.replace(/\n/g, "<br />");
  working = working.replace(/ CB(\d+) /g, (match, index) => codeBlocks[Number(index)]);
  return working;
}

function renderLists(text) {
  const lines = text.split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    const match = /^\s*[-*]\s+(.*)$/.exec(line);
    if (match) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${match[1]}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(line);
    }
  }
  if (inList) {
    out.push("</ul>");
  }
  // <li> already on their own lines; drop the surrounding newlines so they don't become <br>.
  return out.join("\n").replace(/\n?(<\/?ul>)\n?/g, "$1").replace(/(<\/li>)\n/g, "$1");
}

function escapeHtml(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function trimTrailingSlash(value) {
  return value.replace(/\/+$/, "");
}
