import { FREEFORM_ASK_OPTION, slashHelpText } from "./constants.js";

const TERMINAL_EVENTS = new Set([
  "chat.done",
  "chat.error",
  "chat.notice",
  "chat.canceled",
  "chat.ask",
  "scheduled_task.completed"
]);
const MAX_VISIBLE_CHAT_TURNS = 10;
const MAX_VISIBLE_QUEUE_ITEMS = 10;
const THINKING_PREFIX = "progress> ";

/**
 * Build the initial reducer state after identity is resolved.
 */
export function createInitialState({ userId, sessionId, pageTitle }) {
  return {
    pageTitle,
    connectionStatus: "disconnected",
    userId,
    currentSessionId: sessionId,
    messages: [],
    nextMessageId: 1,
    progress: "",
    pendingQueue: [],
    activeTraceId: null,
    activeAssistantId: null,
    activeAssistantTraceId: null,
    activeAssistantText: "",
    chatPending: false,
    cancelPending: false,
    cancelTraceId: null,
    currentTraceId: null,
    pendingInterruptId: null,
    activeOnboarding: null,
    attachment: null,
    terminalTraceIds: []
  };
}

/**
 * Apply UI, WebSocket, and Gateway events to the Web UI chat state.
 */
export function chatReducer(state, action) {
  switch (action.type) {
    case "connection.status":
      return { ...state, connectionStatus: action.status };
    case "identity.user_changed":
      return { ...state, userId: action.userId || "default" };
    case "identity.session_changed":
      return { ...state, currentSessionId: action.sessionId || "default" };
    case "attachment.staged":
      return { ...state, attachment: action.attachment };
    case "attachment.cleared":
      return { ...state, attachment: null };
    case "local.system":
      return appendMessage(state, { role: "system", text: action.text });
    case "local.help":
      return appendMessage(state, { role: "system", text: slashHelpText() });
    case "transcript.cleared":
      return {
        ...state,
        messages: [],
        activeAssistantId: null,
        activeAssistantTraceId: null,
        activeAssistantText: "",
        activeTraceId: null,
        pendingQueue: [],
        progress: "",
        terminalTraceIds: []
      };
    case "chat.submitted":
      return beginChatSubmission(state, action);
    case "onboarding.submitted":
      return appendMessage(state, { role: "user", text: action.content });
    case "chat.cancel_requested":
      return { ...state, cancelPending: true, cancelTraceId: action.traceId || null };
    case "chat.cancel_finished":
      return { ...state, cancelPending: false, cancelTraceId: null };
    case "gateway.event":
      return applyGatewayEvent(state, action.event);
    default:
      return state;
  }
}

/**
 * Return true when the pending ask should leave input free-form instead of sending.
 */
export function isFreeformAskOption(option) {
  return String(option) === FREEFORM_ASK_OPTION;
}

function beginChatSubmission(state, action) {
  const queueItem = pendingQueueItemFromSubmission(action);
  if (state.activeTraceId || state.chatPending) {
    return {
      ...state,
      pendingQueue: enqueuePendingSubmission(state.pendingQueue, queueItem),
      cancelPending: false,
      pendingInterruptId: null,
      attachment: null
    };
  }
  const submitted = ensureTurnVisibleForTrace(state, queueItem.traceId, queueItem.text);
  return {
    ...submitted,
    chatPending: true,
    cancelPending: false,
    currentTraceId: queueItem.traceId,
    activeTraceId: queueItem.traceId,
    pendingInterruptId: null,
    activeAssistantId: null,
    activeAssistantTraceId: null,
    activeAssistantText: "",
    progress: "",
    attachment: null
  };
}

function applyGatewayEvent(state, event) {
  if (!event || typeof event !== "object") {
    return state;
  }
  const type = event.type || event.event || "";
  let next = syncSessionState(state, event);
  if (TERMINAL_EVENTS.has(type)) {
    next = rememberTerminalTrace(next, event);
  }
  switch (type) {
    case "chat.dequeued":
      return activateQueuedTurn(next, event);
    case "chat.started":
      return activateQueuedTurn(next, event);
    case "chat.delta":
      return appendAssistantDelta(next, String(event.content || event.text || ""), event);
    case "chat.reasoning":
      return appendThinking(next, String(event.content || event.text || ""), event);
    case "chat.trace":
      return handleTrace(next, event);
    case "chat.done":
      return finishChat(next, event);
    case "chat.error":
      return finishWithSystem(next, event.message || "Agent error.", event);
    case "chat.notice":
      return finishWithSystem(next, event.message || "回答已完成，无需取消。", event);
    case "chat.canceled":
      return finishWithSystem(next, "已取消。", event);
    case "chat.ask":
      return handleAsk(next, event);
    case "chat.queued":
      return updateQueuedTurnPosition(next, event);
    case "queue.position_changed":
    case "queue_position_changed":
      return handleQueuePosition(next, event);
    case "scheduled_task.completed":
      return appendMessage(finishChat(next, event), {
        role: "system",
        text: event.content || "定时任务已完成。"
      });
    case "session.created":
      return handleSessionCreated(next, event);
    case "onboarding.started":
      return appendMessage(next, {
        role: "assistant",
        text: event.message || "初始化开始。"
      });
    case "onboarding.ask":
      return handleOnboardingAsk(next, event);
    case "onboarding.completed":
      return appendMessage(
        {
          ...next,
          activeOnboarding: null,
          chatPending: false,
          cancelPending: false
        },
        { role: "assistant", text: event.message || "初始化完成。" }
      );
    case "onboarding.error":
      return appendMessage(
        { ...next, chatPending: false, cancelPending: false },
        { role: "system", text: event.message || "Onboarding error." }
      );
    default:
      return next;
  }
}

/**
 * Append model output to the assistant bubble and clear transient progress for that trace.
 */
function appendAssistantDelta(state, content, event) {
  if (!content) {
    return state;
  }
  const traceId = eventTraceId(event, state.activeTraceId || state.currentTraceId);
  let next = clearThinkingForTrace(ensureTurnVisibleForTrace(state, traceId), traceId);
  let assistantId =
    next.activeAssistantTraceId === traceId ? next.activeAssistantId : findAssistantId(next, traceId);
  if (assistantId === null) {
    next = appendMessage(next, { role: "assistant", text: "", traceId });
    assistantId = next.nextMessageId - 1;
  }
  const previousText =
    next.activeAssistantTraceId === traceId
      ? next.activeAssistantText
      : next.messages.find((message) => message.id === assistantId)?.text || "";
  const activeText = `${previousText}${content}`;
  return {
    ...next,
    progress: "",
    activeTraceId: traceId,
    currentTraceId: traceId,
    activeAssistantId: assistantId,
    activeAssistantTraceId: traceId,
    activeAssistantText: activeText,
    messages: next.messages.map((message) =>
      message.id === assistantId ? { ...message, text: activeText } : message
    )
  };
}

/**
 * Show the latest model reasoning chunk while ignoring orphaned or finished traces.
 */
function appendThinking(state, text, event) {
  const cleaned = text.trim();
  if (!cleaned) {
    return state;
  }
  const traceId = eventTraceId(event, state.activeTraceId);
  if (!traceId) {
    return state;
  }
  if (isTerminalTrace(state, traceId)) {
    return clearThinkingForTrace(state, traceId);
  }
  return replaceThinkingMessage(state, cleaned, traceId);
}

/**
 * Show the latest runtime trace line while ignoring orphaned or finished traces.
 */
function handleTrace(state, event) {
  if (event.kind === "waiting_for_model") {
    return state;
  }
  const message = String(event.message || "").trim();
  const plan = event.kind === "plan_update" ? normalizePlanTodos(event.todos) : [];
  if (!message && !plan.length) {
    return state;
  }
  const traceId = eventTraceId(event, state.activeTraceId);
  if (!traceId) {
    return state;
  }
  if (isTerminalTrace(state, traceId)) {
    return clearThinkingForTrace(state, traceId);
  }
  return replaceThinkingMessage(state, message || "执行计划已更新", traceId, {
    plan,
    total: Number.isFinite(Number(event.total)) ? Number(event.total) : plan.length
  });
}

/**
 * Render an interrupt prompt and clear transient progress for that trace.
 */
function handleAsk(state, event) {
  const traceId = eventTraceId(event, state.activeTraceId);
  const next = clearThinkingForTrace(state, traceId);
  return appendMessage(
    {
      ...next,
      chatPending: false,
      cancelPending: false,
      progress: "",
      activeTraceId: null,
      currentTraceId: null,
      pendingInterruptId: event.interrupt_id || null,
      activeAssistantId: null,
      activeAssistantTraceId: null,
      activeAssistantText: ""
    },
    {
      role: "ask",
      text: event.message || "",
      options: Array.isArray(event.options) ? event.options : [],
      interruptId: event.interrupt_id || null,
      kind: event.kind || "question"
    }
  );
}

function handleOnboardingAsk(state, event) {
  return appendMessage(
    {
      ...state,
      activeOnboarding: {
        sessionId: event.session_id || state.currentSessionId,
        userId: event.user_id || state.userId,
        onboardingId: event.onboarding_id || "",
        step: event.step || ""
      },
      chatPending: false,
      cancelPending: false
    },
    { role: "onboarding", text: event.message || "" }
  );
}

function handleQueuePosition(state, event) {
  const items = Array.isArray(event.items) ? event.items : [];
  const positionsByTrace = new Map(
    items
      .filter((item) => typeof item?.trace_id === "string")
      .map((item) => [item.trace_id, Number(item.queue_position) || 0])
  );
  return {
    ...state,
    pendingQueue: state.pendingQueue
      .map((item) => ({
        ...item,
        queuePosition: positionsByTrace.get(item.traceId) ?? item.queuePosition
      }))
      .sort(comparePendingQueueItems)
  };
}

function handleSessionCreated(state, event) {
  return appendMessage(
    {
      ...state,
      currentSessionId: event.session_id || state.currentSessionId,
      messages: [],
      activeAssistantId: null,
      activeAssistantTraceId: null,
      activeAssistantText: "",
      activeTraceId: null,
      chatPending: false,
      cancelPending: false,
      progress: "",
        pendingQueue: [],
        pendingInterruptId: null,
        activeOnboarding: null,
        attachment: null,
        cancelTraceId: null,
        terminalTraceIds: []
      },
    { role: "system", text: `已开启新会话：${event.session_id || state.currentSessionId}` }
  );
}

/**
 * Mark a chat trace as finished and remove any transient progress line it owns.
 */
function finishChat(state, event = {}) {
  const traceId = eventTraceId(event, state.activeTraceId);
  const next = clearThinkingForTrace(state, traceId);
  if (traceId && state.activeTraceId && traceId !== state.activeTraceId) {
    const matchedCancelTrace = state.cancelPending && traceId === state.cancelTraceId;
    return {
      ...next,
      cancelPending: matchedCancelTrace ? false : state.cancelPending,
      cancelTraceId: matchedCancelTrace ? null : state.cancelTraceId,
      pendingQueue: removePendingTrace(next.pendingQueue, traceId)
    };
  }
  return {
    ...next,
    chatPending: false,
    cancelPending: false,
    cancelTraceId: null,
    progress: "",
    activeTraceId: null,
    currentTraceId: null,
    activeAssistantId: null,
    activeAssistantTraceId: null,
    activeAssistantText: ""
  };
}

function finishWithSystem(state, text, event = {}) {
  return appendMessage(finishChat(state, event), {
    role: "system",
    text: String(text)
  });
}

function syncSessionState(state, event) {
  if (typeof event.session_id !== "string" || !event.session_id.trim()) {
    return state;
  }
  return { ...state, currentSessionId: event.session_id.trim() };
}

function rememberTerminalTrace(state, event) {
  if (typeof event.trace_id !== "string" || !event.trace_id.trim()) {
    return state;
  }
  return {
    ...state,
    terminalTraceIds: [...state.terminalTraceIds, event.trace_id.trim()].slice(-50)
  };
}

/**
 * Append one visible transcript item and trim completed history to recent turns.
 */
function appendMessage(state, message) {
  const id = state.nextMessageId;
  const messages = trimMessagesToRecentTurns([...state.messages, { id, ...message }]);
  return {
    ...state,
    nextMessageId: id + 1,
    messages
  };
}

/**
 * Replace the prior thinking transcript item for one trace with the latest line.
 */
function replaceThinkingMessage(state, text, traceId, extras = {}) {
  const next = ensureTurnVisibleForTrace(state, traceId);
  return appendMessage(
    {
      ...next,
      messages: next.messages.filter(
        (message) => message.role !== "thinking" || message.traceId !== traceId
      )
    },
    { role: "thinking", text: `${THINKING_PREFIX}${text}`, traceId, ...extras }
  );
}

/**
 * Normalize public todo snapshots from chat.trace plan_update events for display.
 */
function normalizePlanTodos(rawTodos) {
  if (!Array.isArray(rawTodos)) {
    return [];
  }
  return rawTodos
    .map((item) => {
      if (!item || typeof item !== "object") {
        return null;
      }
      const content = String(item.content || "").trim();
      if (!content) {
        return null;
      }
      const status = ["pending", "in_progress", "completed"].includes(item.status)
        ? item.status
        : "pending";
      return { content, status };
    })
    .filter(Boolean);
}

/**
 * Remove the transient thinking/progress transcript item for one trace.
 */
function clearThinkingForTrace(state, traceId) {
  if (!traceId) {
    return state;
  }
  const messages = state.messages.filter(
    (message) => message.role !== "thinking" || message.traceId !== traceId
  );
  if (messages.length === state.messages.length) {
    return state;
  }
  return { ...state, messages };
}

/**
 * Return true when a trace has already received a terminal event.
 */
function isTerminalTrace(state, traceId) {
  return Boolean(traceId && state.terminalTraceIds.includes(traceId));
}

/**
 * Return the normalized trace identifier from an event or fallback value.
 */
function eventTraceId(event, fallback = null) {
  if (typeof event?.trace_id === "string" && event.trace_id.trim()) {
    return event.trace_id.trim();
  }
  return fallback;
}

/**
 * Create the local queue entry used before Gateway dequeues a submitted input.
 */
function pendingQueueItemFromSubmission(action) {
  return {
    traceId: action.traceId || "",
    text: action.displayText || action.content || "",
    queuePosition: null
  };
}

/**
 * Keep at most the newest visible queued inputs and de-duplicate by trace.
 */
function enqueuePendingSubmission(queue, item) {
  const next = queue.filter((queued) => queued.traceId !== item.traceId);
  next.push(item);
  return next.slice(-MAX_VISIBLE_QUEUE_ITEMS);
}

/**
 * Remove one trace from the local waiting queue.
 */
function removePendingTrace(queue, traceId) {
  return queue.filter((item) => item.traceId !== traceId);
}

/**
 * Activate a trace once Gateway reports that it started or left the queue.
 */
function activateQueuedTurn(state, event) {
  const traceId = eventTraceId(event, state.activeTraceId || state.currentTraceId);
  const queuedItem = state.pendingQueue.find((item) => item.traceId === traceId);
  const next = ensureTurnVisibleForTrace(state, traceId, queuedItem?.text);
  return {
    ...replaceThinkingMessage(next, "正在思考...", traceId),
    pendingQueue: removePendingTrace(next.pendingQueue, traceId),
    chatPending: true,
    cancelPending: false,
    cancelTraceId: null,
    activeTraceId: traceId,
    currentTraceId: traceId,
    activeAssistantId: null,
    activeAssistantTraceId: null,
    activeAssistantText: "",
    progress: ""
  };
}

/**
 * Update the local queue entry for a queued acknowledgement.
 */
function updateQueuedTurnPosition(state, event) {
  const traceId = eventTraceId(event);
  if (!traceId) {
    return state;
  }
  return {
    ...state,
    pendingQueue: state.pendingQueue
      .map((item) =>
        item.traceId === traceId
          ? { ...item, queuePosition: Number(event.queue_position) || 0 }
          : item
      )
      .sort(comparePendingQueueItems)
  };
}

/**
 * Ensure the submitted user message for one trace is visible in the transcript.
 */
function ensureTurnVisibleForTrace(state, traceId, text = "") {
  if (
    !traceId ||
    state.messages.some((message) => message.role === "user" && message.traceId === traceId)
  ) {
    return state;
  }
  return appendMessage(state, {
    role: "user",
    text: text || "排队消息",
    traceId
  });
}

/**
 * Return the assistant message currently associated with a trace.
 */
function findAssistantId(state, traceId) {
  for (let index = state.messages.length - 1; index >= 0; index -= 1) {
    const message = state.messages[index];
    if (message.role === "assistant" && message.traceId === traceId) {
      return message.id;
    }
  }
  return null;
}

/**
 * Order known queue positions ahead of entries that have not been acknowledged yet.
 */
function comparePendingQueueItems(left, right) {
  const leftPosition = left.queuePosition || Number.POSITIVE_INFINITY;
  const rightPosition = right.queuePosition || Number.POSITIVE_INFINITY;
  if (leftPosition === rightPosition) {
    return 0;
  }
  return leftPosition - rightPosition;
}

/**
 * Keep only messages from the most recent chat turns on the current page.
 */
function trimMessagesToRecentTurns(messages) {
  let remainingUsers = MAX_VISIBLE_CHAT_TURNS;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role !== "user") {
      continue;
    }
    remainingUsers -= 1;
    if (remainingUsers === 0) {
      return messages.slice(index);
    }
  }
  return messages;
}
