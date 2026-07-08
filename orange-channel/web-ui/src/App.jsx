import {
  ChevronDown,
  FileUp,
  HelpCircle,
  Link2Off,
  MessageSquarePlus,
  Paperclip,
  Plug,
  Send,
  Square,
  Trash2,
  X
} from "lucide-react";
import { useEffect, useMemo, useReducer, useRef, useState } from "react";

import { formatBytes, prepareAttachment } from "./attachments.js";
import { chatReducer, createInitialState, isFreeformAskOption } from "./chatReducer.js";
import { ONLY_ATTACHMENT_PROMPT, SLASH_COMMANDS, WEB_UI_SOURCE } from "./constants.js";
import { persistIdentity, resolveInitialSessionId, resolveInitialUserId } from "./identity.js";
import {
  buildCancelPayload,
  buildChatMessage,
  buildOnboardingReply,
  newTraceId
} from "./protocol.js";
import { attachmentAcceptValue, normalizeRuntimeConfig } from "./runtimeConfig.js";
import { OrangeWebSocketClient } from "./webSocketClient.js";

const QUEUE_PREVIEW_MAX_CHARS = 96;

/**
 * Render the Orange Web UI React application backed by Gateway /v1/ws.
 */
export function App() {
  const runtimeConfig = useMemo(() => normalizeRuntimeConfig(), []);
  const initialState = useMemo(
    () =>
      createInitialState({
        userId: resolveInitialUserId(runtimeConfig),
        sessionId: resolveInitialSessionId(runtimeConfig),
        pageTitle: runtimeConfig.pageTitle
      }),
    [runtimeConfig]
  );
  const [state, dispatch] = useReducer(chatReducer, initialState);
  const [composerText, setComposerText] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [helpDialogOpen, setHelpDialogOpen] = useState(false);
  const clientRef = useRef(null);
  const fileInputRef = useRef(null);
  const inputRef = useRef(null);
  const messagesRef = useRef(null);

  useEffect(() => {
    document.title = runtimeConfig.pageTitle;
  }, [runtimeConfig.pageTitle]);

  useEffect(() => {
    persistIdentity({ userId: state.userId, sessionId: state.currentSessionId });
  }, [state.userId, state.currentSessionId]);

  useEffect(() => {
    connect();
    return () => clientRef.current?.close();
    // The first connection is intentionally created once after identity resolution.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    messagesRef.current?.scrollTo?.({ top: messagesRef.current.scrollHeight });
  }, [state.messages, state.progress]);

  useEffect(() => {
    if (!helpDialogOpen) {
      return undefined;
    }
    function closeHelpDialogOnEscape(event) {
      if (event.key === "Escape") {
        setHelpDialogOpen(false);
      }
    }
    document.addEventListener("keydown", closeHelpDialogOnEscape);
    return () => document.removeEventListener("keydown", closeHelpDialogOnEscape);
  }, [helpDialogOpen]);

  const attachmentAccept = attachmentAcceptValue(runtimeConfig.attachmentMimeByExtension);
  const connected = state.connectionStatus === "connected";

  /**
   * Open or refresh the Gateway WebSocket for the current identity.
   */
  function connect(identity = { userId: state.userId, sessionId: state.currentSessionId }) {
    const client = new OrangeWebSocketClient({
      websocketUrl: runtimeConfig.websocketUrl,
      onGatewayEvent: (event) => dispatch({ type: "gateway.event", event }),
      onStatusChange: (status) => dispatch({ type: "connection.status", status })
    });
    clientRef.current?.close();
    clientRef.current = client;
    client.connect(identity);
  }

  /**
   * Send one payload over the WebSocket and render a local error on failure.
   */
  function sendWebSocketPayload(payload) {
    try {
      if (!clientRef.current) {
        throw new Error("WebSocket is not connected.");
      }
      clientRef.current.send(payload);
      return true;
    } catch (error) {
      dispatch({ type: "local.system", text: `发送失败：${error.message}` });
      return false;
    }
  }

  /**
   * Show command help as a local dialog instead of appending it to chat history.
   */
  function openHelpDialog() {
    setHelpDialogOpen(true);
  }

  /**
   * Submit the composer as onboarding, slash command, or regular chat.
   */
  async function submitComposer(overrideText = null) {
    const rawContent = overrideText ?? composerText;
    const content = rawContent.trim();
    if (!content && !state.attachment) {
      return;
    }
    if (state.activeOnboarding) {
      submitOnboardingReply(content);
      return;
    }
    if (content.startsWith("/") && !state.attachment && handleSlashCommand(content)) {
      setComposerText("");
      return;
    }
    submitChatMessage(content);
  }

  /**
   * Route active onboarding input through onboarding.reply and disallow attachments.
   */
  function submitOnboardingReply(content) {
    if (state.attachment) {
      dispatch({ type: "local.system", text: "onboarding 不支持附件输入" });
      return;
    }
    if (!content) {
      return;
    }
    const payload = buildOnboardingReply({
      content,
      activeOnboarding: state.activeOnboarding
    });
    if (sendWebSocketPayload(payload)) {
      dispatch({ type: "onboarding.submitted", content });
      setComposerText("");
    }
  }

  /**
   * Send a regular chat.message payload with optional interrupt and attachment fields.
   */
  function submitChatMessage(content) {
    const attachment = state.attachment;
    const sendContent = content || (attachment ? ONLY_ATTACHMENT_PROMPT : "");
    const displayText = attachment
      ? `${content || ONLY_ATTACHMENT_PROMPT}\n[附件: ${attachment.filename}]`
      : sendContent;
    const traceId = newTraceId();
    const payload = buildChatMessage({
      content: sendContent,
      sessionId: state.currentSessionId,
      userId: state.userId,
      traceId,
      source: WEB_UI_SOURCE,
      replyToInterruptId: state.pendingInterruptId,
      attachments: attachment ? [attachment] : []
    });
    if (sendWebSocketPayload(payload)) {
      dispatch({ type: "chat.submitted", content: sendContent, displayText, traceId });
      setComposerText("");
    }
  }

  /**
   * Execute local slash commands or forward remote commands to Gateway.
   */
  function handleSlashCommand(content) {
    const command = content.split(/\s+/, 1)[0].toLowerCase();
    if (command === "/help") {
      openHelpDialog();
      return true;
    }
    if (command === "/clear") {
      dispatch({ type: "transcript.cleared" });
      return true;
    }
    if (command === "/attach") {
      fileInputRef.current?.click();
      return true;
    }
    if (command === "/cancel") {
      void cancelActiveChat();
      return true;
    }
    if (command === "/new-session") {
      submitChatMessage("/new-session");
      return true;
    }
    if (SLASH_COMMANDS.some((item) => item.name === command)) {
      return false;
    }
    dispatch({ type: "local.system", text: `unknown command: ${command}` });
    return true;
  }

  /**
   * Request cancellation over the active WebSocket so Stop uses the chat ingress path.
   */
  async function cancelActiveChat() {
    if (!state.chatPending || state.cancelPending) {
      dispatch({ type: "local.system", text: "当前没有正在执行的消息" });
      return;
    }
    const cancelTraceId = newTraceId();
    dispatch({ type: "chat.cancel_requested", traceId: cancelTraceId });
    const sent = sendWebSocketPayload(
      buildCancelPayload({
        sessionId: state.currentSessionId,
        userId: state.userId,
        traceId: cancelTraceId,
        targetTraceId: state.currentTraceId,
        source: WEB_UI_SOURCE
      })
    );
    if (!sent) {
      dispatch({ type: "chat.cancel_finished" });
    }
  }

  /**
   * Validate and stage the first selected or dropped attachment.
   */
  async function stageFile(file) {
    if (state.activeOnboarding) {
      dispatch({ type: "local.system", text: "onboarding 不支持附件输入" });
      return;
    }
    try {
      dispatch({
        type: "attachment.staged",
        attachment: await prepareAttachment(file, runtimeConfig)
      });
    } catch (error) {
      dispatch({ type: "local.system", text: error.message });
    }
  }

  /**
   * Keep identity edits synchronized and reconnect the socket with the new identity.
   */
  function updateIdentity(nextIdentity, { reconnect = false } = {}) {
    const userId = nextIdentity.userId ?? state.userId;
    const sessionId = nextIdentity.sessionId ?? state.currentSessionId;
    if (nextIdentity.userId !== undefined) {
      dispatch({ type: "identity.user_changed", userId });
    }
    if (nextIdentity.sessionId !== undefined) {
      dispatch({ type: "identity.session_changed", sessionId });
    }
    if (reconnect) {
      connect({ userId, sessionId });
    }
  }

  return (
    <main
      className={`shell ${dragActive ? "drag-active" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragActive(false);
        const file = event.dataTransfer.files?.[0];
        if (file) {
          void stageFile(file);
        }
      }}
    >
      <header className="topbar">
        <div className="brand-block">
          <h1>Orange Claw</h1>
          <StatusBadge status={state.connectionStatus} />
        </div>
        <div className="topbar-actions">
          <IconButton label="New session" onClick={() => void submitComposer("/new-session")}>
            <MessageSquarePlus size={18} />
          </IconButton>
          <IconButton label={connected ? "Disconnect" : "Connect"} onClick={() => (connected ? clientRef.current?.close() : connect())}>
            {connected ? <Link2Off size={18} /> : <Plug size={18} />}
          </IconButton>
        </div>
      </header>

      <section className="identity" aria-label="Channel identity">
        <label>
          User
          <input
            value={state.userId}
            onChange={(event) => updateIdentity({ userId: event.target.value.trim() })}
            onBlur={(event) =>
              updateIdentity({ userId: event.target.value.trim() }, { reconnect: true })
            }
          />
        </label>
        <label>
          Session
          <input
            value={state.currentSessionId}
            onChange={(event) => updateIdentity({ sessionId: event.target.value.trim() })}
            onBlur={(event) =>
              updateIdentity({ sessionId: event.target.value.trim() }, { reconnect: true })
            }
          />
        </label>
        <label>
          Gateway
          <input value={runtimeConfig.gatewayUrl} readOnly />
        </label>
      </section>

      <section ref={messagesRef} className="messages" aria-live="polite">
        {state.messages.map((message) => (
          <MessageItem
            key={message.id}
            message={message}
            onChoice={(option) => {
              if (isFreeformAskOption(option)) {
                setComposerText("");
                inputRef.current?.focus();
                return;
              }
              void submitComposer(option);
            }}
          />
        ))}
      </section>

      {state.pendingQueue.length ? <WaitingQueue items={state.pendingQueue} /> : null}

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          void submitComposer();
        }}
      >
        <div className="composer-main">
          <textarea
            ref={inputRef}
            value={composerText}
            placeholder="输入消息"
            rows={3}
            onChange={(event) => setComposerText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void submitComposer();
              }
              if (event.key === "Escape") {
                event.preventDefault();
                void cancelActiveChat();
              }
            }}
          />
          {state.attachment ? (
            <div className="attachment-bar">
              <span className="attachment-chip">
                <Paperclip size={14} />
                {state.attachment.filename} ({formatBytes(state.attachment.size_bytes)})
              </span>
              <IconButton
                label="Clear attachment"
                variant="ghost"
                onClick={() => dispatch({ type: "attachment.cleared" })}
              >
                <X size={16} />
              </IconButton>
            </div>
          ) : null}
        </div>
        <div className="composer-footer">
          <div className="composer-spacer" aria-hidden="true" />
          <div className="composer-actions">
            <input
              ref={fileInputRef}
              type="file"
              hidden
              accept={attachmentAccept}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) {
                  void stageFile(file);
                }
                event.target.value = "";
              }}
            />
            <IconButton label="Attach" onClick={() => fileInputRef.current?.click()}>
              <FileUp size={18} />
            </IconButton>
            <IconButton label="Help" onClick={openHelpDialog}>
              <HelpCircle size={18} />
            </IconButton>
            <IconButton label="Clear" onClick={() => dispatch({ type: "transcript.cleared" })}>
              <Trash2 size={18} />
            </IconButton>
            <IconButton
              label="Stop"
              variant="danger"
              disabled={!state.chatPending || state.cancelPending}
              onClick={() => void cancelActiveChat()}
            >
              <Square size={18} />
            </IconButton>
            <button className="send-button" type="submit" aria-label="Send">
              <Send size={18} />
            </button>
          </div>
        </div>
      </form>
      {helpDialogOpen ? (
        <HelpDialog commands={SLASH_COMMANDS} onClose={() => setHelpDialogOpen(false)} />
      ) : null}
    </main>
  );
}

function StatusBadge({ status }) {
  return <span className={`status-badge ${status}`}>{status}</span>;
}

function IconButton({ label, children, disabled = false, variant = "secondary", onClick }) {
  return (
    <button
      type="button"
      className={`icon-button ${variant}`}
      disabled={disabled}
      aria-label={label}
      title={label}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

/**
 * Render queued inputs separately with a compact collapsed preview.
 */
export function WaitingQueue({ items }) {
  const firstItem = items[0];
  const firstText = formatQueuePreviewText(firstItem?.text);

  return (
    <details className="waiting-queue">
      <summary aria-label={`等待队列，${items.length} 条排队消息，点击展开或收起`}>
        <span className="queue-summary-main">
          <span className="queue-summary-title">
            <ChevronDown className="queue-toggle-icon" size={16} aria-hidden="true" />
            <span>等待队列</span>
            <span className="queue-count">{items.length}/10</span>
          </span>
          <span className="queue-preview" title={String(firstItem?.text || "")}>
            首条：{firstText}
          </span>
        </span>
        <span className="queue-toggle-copy" aria-hidden="true">
          <span className="queue-expand-copy">点击展开</span>
          <span className="queue-collapse-copy">点击收起</span>
        </span>
      </summary>
      <ol>
        {items.map((item, index) => (
          <li key={item.traceId || `${item.text}-${index}`}>
            <span className="queue-position">
              {item.queuePosition ? `#${item.queuePosition}` : `#${index + 1}`}
            </span>
            <span className="queue-text">{item.text}</span>
          </li>
        ))}
      </ol>
    </details>
  );
}

/**
 * Normalize queued input into a single-line preview for the collapsed row.
 */
export function formatQueuePreviewText(text, maxChars = QUEUE_PREVIEW_MAX_CHARS) {
  const normalized = String(text || "").replace(/\s+/g, " ").trim();
  if (!normalized) {
    return "空输入";
  }
  const limit = Math.max(4, maxChars);
  if (normalized.length <= limit) {
    return normalized;
  }
  return `${normalized.slice(0, limit - 3).trimEnd()}...`;
}

/**
 * Render slash command help in an isolated modal layer outside the transcript.
 */
export function HelpDialog({ commands, onClose }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <section
        className="help-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="help-dialog-title"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="dialog-header">
          <h2 id="help-dialog-title">可用命令</h2>
          <IconButton label="Close help" variant="ghost" onClick={onClose}>
            <X size={18} />
          </IconButton>
        </header>
        <ul className="help-command-list">
          {commands.map((command) => (
            <li key={command.name}>
              <code>{command.name}</code>
              <span>{command.description}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

function MessageItem({ message, onChoice }) {
  return (
    <article className={`message ${message.role}`}>
      <div className="message-text">{message.text}</div>
      {message.role === "thinking" && message.plan?.length ? (
        <PlanChecklist items={message.plan} total={message.total} />
      ) : null}
      {message.role === "ask" && message.options?.length ? (
        <div className="ask-options">
          {message.options.map((option, index) => (
            <button key={`${option}-${index}`} type="button" onClick={() => onChoice(option)}>
              {option}
            </button>
          ))}
        </div>
      ) : null}
    </article>
  );
}

/**
 * Render a compact execution plan snapshot streamed from DeepAgents write_todos.
 */
export function PlanChecklist({ items, total }) {
  const visibleTotal = Number.isFinite(Number(total)) ? Number(total) : items.length;
  const hiddenCount = Math.max(0, visibleTotal - items.length);
  return (
    <ol className="plan-checklist" aria-label="执行计划">
      {items.map((item, index) => (
        <li className={`plan-item ${item.status}`} key={`${item.status}-${item.content}-${index}`}>
          <span className="plan-status">{planStatusLabel(item.status)}</span>
          <span className="plan-content">{item.content}</span>
        </li>
      ))}
      {hiddenCount ? (
        <li className="plan-item more">
          <span className="plan-status">more</span>
          <span className="plan-content">另 {hiddenCount} 项</span>
        </li>
      ) : null}
    </ol>
  );
}

/**
 * Return a short stable label for one plan item status.
 */
function planStatusLabel(status) {
  if (status === "completed") {
    return "done";
  }
  if (status === "in_progress") {
    return "doing";
  }
  return "todo";
}
