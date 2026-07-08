import { describe, expect, it, vi } from "vitest";

import { WEB_UI_SOURCE } from "./constants.js";
import {
  buildCancelPayload,
  buildChatMessage,
  buildClientHello,
  buildOnboardingReply
} from "./protocol.js";
import { deriveWebSocketUrl } from "./runtimeConfig.js";

describe("protocol builders", () => {
  it("builds client.hello with the fixed Web UI source", () => {
    const payload = buildClientHello({ sessionId: "session-1", userId: "user-1" });

    expect(payload).toMatchObject({
      type: "client.hello",
      session_id: "session-1",
      user_id: "user-1",
      source: WEB_UI_SOURCE
    });
    expect(payload.terminal.client).toBe("orange-channel-web-ui");
  });

  it("builds chat.message with interrupt and attachment fields", () => {
    const formatter = vi.spyOn(Intl, "DateTimeFormat").mockReturnValue({
      resolvedOptions: () => ({ timeZone: "Asia/Shanghai" })
    });
    const attachment = {
      filename: "note.txt",
      mime_type: "text/plain",
      size_bytes: 5,
      content_base64: "aGVsbG8="
    };

    const payload = buildChatMessage({
      content: "hello",
      sessionId: "session-1",
      userId: "user-1",
      traceId: "trace-1",
      replyToInterruptId: "interrupt-1",
      attachments: [attachment]
    });

    expect(payload).toMatchObject({
      type: "chat.message",
      session_id: "session-1",
      user_id: "user-1",
      trace_id: "trace-1",
      content: "hello",
      source: WEB_UI_SOURCE,
      timezone: "Asia/Shanghai",
      reply_to_interrupt_id: "interrupt-1",
      attachments: [attachment]
    });
    formatter.mockRestore();
  });

  it("builds onboarding.reply from active onboarding state", () => {
    const payload = buildOnboardingReply({
      content: "yes",
      activeOnboarding: {
        sessionId: "session-1",
        userId: "user-1",
        onboardingId: "onboarding:user-1",
        step: "greeting"
      }
    });

    expect(payload).toEqual({
      type: "onboarding.reply",
      session_id: "session-1",
      user_id: "user-1",
      onboarding_id: "onboarding:user-1",
      step: "greeting",
      content: "yes"
    });
  });

  it("builds cancel payload with web-ui source and derives ws URLs", () => {
    expect(
      buildCancelPayload({
        sessionId: "session-1",
        userId: "user-1",
        traceId: "cancel-trace-1",
        targetTraceId: "trace-1"
      })
    ).toEqual({
      type: "chat.cancel",
      session_id: "session-1",
      user_id: "user-1",
      trace_id: "cancel-trace-1",
      target_trace_id: "trace-1",
      source: WEB_UI_SOURCE
    });
    expect(deriveWebSocketUrl("https://gateway.test:8443")).toBe("wss://gateway.test:8443/v1/ws");
  });
});
