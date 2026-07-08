import { WEB_UI_SOURCE } from "./constants.js";

/**
 * Return a diagnostic trace ID for one browser-submitted chat turn.
 */
export function newTraceId() {
  return `oc-${crypto.randomUUID()}`;
}

/**
 * Build the Gateway client.hello payload sent immediately after WebSocket open.
 */
export function buildClientHello({ sessionId, userId, source = WEB_UI_SOURCE }) {
  return {
    type: "client.hello",
    session_id: sessionId || "default",
    user_id: userId || "default",
    source,
    terminal: browserClientMetadata()
  };
}

/**
 * Build a Gateway chat.message payload aligned with orange-channel TUI.
 */
export function buildChatMessage({
  content,
  sessionId,
  userId,
  traceId = newTraceId(),
  source = WEB_UI_SOURCE,
  replyToInterruptId = null,
  attachments = []
}) {
  const payload = {
    type: "chat.message",
    session_id: sessionId || "default",
    user_id: userId || "default",
    trace_id: traceId,
    content,
    source,
    timezone: localTimezoneName(),
    terminal: browserClientMetadata()
  };
  if (replyToInterruptId) {
    payload.reply_to_interrupt_id = replyToInterruptId;
  }
  if (attachments.length > 0) {
    payload.attachments = attachments;
  }
  return payload;
}

/**
 * Build the onboarding.reply payload used while Gateway onboarding is active.
 */
export function buildOnboardingReply({ content, activeOnboarding }) {
  return {
    type: "onboarding.reply",
    session_id: activeOnboarding.sessionId,
    user_id: activeOnboarding.userId,
    onboarding_id: activeOnboarding.onboardingId,
    step: activeOnboarding.step,
    content
  };
}

/**
 * Build a WebSocket chat.cancel payload using the Web UI source-specific queue key.
 */
export function buildCancelPayload({
  sessionId,
  userId,
  traceId = newTraceId(),
  targetTraceId = null,
  source = WEB_UI_SOURCE
}) {
  const payload = {
    type: "chat.cancel",
    session_id: sessionId || "default",
    user_id: userId || "default",
    trace_id: traceId,
    source
  };
  if (targetTraceId) {
    payload.target_trace_id = targetTraceId;
  }
  return payload;
}

/**
 * Return browser metadata stored by Gateway as terminal_info.terminal.
 */
export function browserClientMetadata() {
  return {
    client: "orange-channel-web-ui",
    platform: navigator.platform || "web",
    user_agent: navigator.userAgent || ""
  };
}

/**
 * Return the browser timezone, falling back to UTC when unavailable.
 */
export function localTimezoneName() {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
}
