import { describe, expect, it } from "vitest";

import { FREEFORM_ASK_OPTION } from "./constants.js";
import { chatReducer, createInitialState, isFreeformAskOption } from "./chatReducer.js";

function initial() {
  return createInitialState({
    userId: "user-1",
    sessionId: "session-1",
    pageTitle: "Orange"
  });
}

describe("chatReducer", () => {
  it("streams chat deltas into one assistant message and finishes the turn", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "hello",
      displayText: "hello",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", content: "Echo" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", content: ": hello" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.done", session_id: "session-1", trace_id: "trace-1" }
    });

    expect(state.chatPending).toBe(false);
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "Echo: hello" });
  });

  it("stores chat.ask interrupt details and recognizes freeform options", () => {
    const state = chatReducer(initial(), {
      type: "gateway.event",
      event: {
        type: "chat.ask",
        session_id: "session-1",
        interrupt_id: "interrupt-1",
        kind: "choice",
        message: "Pick one",
        options: ["A", FREEFORM_ASK_OPTION]
      }
    });

    expect(state.pendingInterruptId).toBe("interrupt-1");
    expect(state.messages[0]).toMatchObject({
      role: "ask",
      text: "Pick one",
      options: ["A", FREEFORM_ASK_OPTION]
    });
    expect(isFreeformAskOption(FREEFORM_ASK_OPTION)).toBe(true);
  });

  it("tracks onboarding asks and clears active onboarding on completion", () => {
    let state = chatReducer(initial(), {
      type: "gateway.event",
      event: {
        type: "onboarding.ask",
        session_id: "session-2",
        user_id: "user-1",
        onboarding_id: "onboarding:user-1",
        step: "greeting",
        message: "Start?"
      }
    });

    expect(state.currentSessionId).toBe("session-2");
    expect(state.activeOnboarding).toMatchObject({
      sessionId: "session-2",
      onboardingId: "onboarding:user-1",
      step: "greeting"
    });

    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "onboarding.completed",
        session_id: "session-2",
        onboarding_id: "onboarding:user-1",
        message: "done"
      }
    });

    expect(state.activeOnboarding).toBeNull();
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "done" });
  });

  it("syncs session.created and clears the local transcript", () => {
    let state = chatReducer(initial(), {
      type: "local.system",
      text: "old"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "session.created",
        session_id: "new-session-1",
        user_id: "user-1"
      }
    });

    expect(state.currentSessionId).toBe("new-session-1");
    expect(state.messages).toHaveLength(1);
    expect(state.messages[0]).toMatchObject({
      role: "system",
      text: "已开启新会话：new-session-1"
    });
  });

  it("keeps only the latest thinking message in the transcript", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "hello",
      displayText: "hello",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.trace", session_id: "session-1", message: "检索记忆" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.reasoning", session_id: "session-1", content: "准备回答" }
    });

    const thinkingMessages = state.messages.filter((message) => message.role === "thinking");
    expect(thinkingMessages).toHaveLength(1);
    expect(thinkingMessages[0].text).toBe("progress> 准备回答");
    expect(thinkingMessages[0].traceId).toBe("trace-1");
    expect(state.progress).toBe("");
  });

  it("stores plan update todos on the thinking message", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "hello",
      displayText: "hello",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.trace",
        kind: "plan_update",
        session_id: "session-1",
        trace_id: "trace-1",
        message: "执行计划更新：进行中：Inspect files",
        todos: [
          { content: "Inspect files", status: "in_progress" },
          { content: "Patch tests", status: "pending" }
        ],
        total: 2
      }
    });

    const thinkingMessages = state.messages.filter((message) => message.role === "thinking");
    expect(thinkingMessages).toHaveLength(1);
    expect(thinkingMessages[0]).toMatchObject({
      text: "progress> 执行计划更新：进行中：Inspect files",
      traceId: "trace-1",
      total: 2,
      plan: [
        { content: "Inspect files", status: "in_progress" },
        { content: "Patch tests", status: "pending" }
      ]
    });
  });

  it("removes thinking progress when final output starts", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "hello",
      displayText: "hello",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.trace",
        session_id: "session-1",
        trace_id: "trace-1",
        message: "正在核对当前任务契约"
      }
    });

    expect(state.messages.filter((message) => message.role === "thinking")).toHaveLength(1);

    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", trace_id: "trace-1", content: "最终回复" }
    });

    expect(state.messages.filter((message) => message.role === "thinking")).toHaveLength(0);
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "最终回复" });

    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.done", session_id: "session-1", trace_id: "trace-1" }
    });

    expect(state.messages.filter((message) => message.role === "thinking")).toHaveLength(0);
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "最终回复" });
  });

  it("ignores late progress events after a trace has finished", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "hello",
      displayText: "hello",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.trace",
        session_id: "session-1",
        trace_id: "trace-1",
        message: "正在核对当前任务契约"
      }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", trace_id: "trace-1", content: "最终回复" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.done", session_id: "session-1", trace_id: "trace-1" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.trace",
        session_id: "session-1",
        trace_id: "trace-1",
        message: "正在核对当前任务契约"
      }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.reasoning",
        session_id: "session-1",
        trace_id: "trace-1",
        content: "继续核对"
      }
    });

    expect(state.messages.filter((message) => message.role === "thinking")).toHaveLength(0);
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "最终回复" });
  });

  it("keeps active thinking and replies attached to the first submitted input", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "first",
      displayText: "first",
      traceId: "trace-1"
    });
    state = chatReducer(state, {
      type: "chat.submitted",
      content: "second",
      displayText: "second",
      traceId: "trace-2"
    });

    expect(state.messages.map((message) => message.text)).toEqual(["first"]);
    expect(state.pendingQueue).toMatchObject([{ traceId: "trace-2", text: "second" }]);

    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.trace", session_id: "session-1", trace_id: "trace-1", message: "调用核心 Agent" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", trace_id: "trace-1", content: "answer 1" }
    });

    expect(state.messages.map((message) => [message.role, message.text, message.traceId])).toEqual([
      ["user", "first", "trace-1"],
      ["assistant", "answer 1", "trace-1"]
    ]);

    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.done", session_id: "session-1", trace_id: "trace-1" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.dequeued", session_id: "session-1", trace_id: "trace-2" }
    });
    state = chatReducer(state, {
      type: "gateway.event",
      event: { type: "chat.delta", session_id: "session-1", trace_id: "trace-2", content: "answer 2" }
    });

    expect(state.pendingQueue).toHaveLength(0);
    expect(state.messages.map((message) => [message.role, message.text, message.traceId])).toEqual([
      ["user", "first", "trace-1"],
      ["assistant", "answer 1", "trace-1"],
      ["user", "second", "trace-2"],
      ["assistant", "answer 2", "trace-2"]
    ]);
  });

  it("keeps at most ten visible waiting queue inputs", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "active",
      displayText: "active",
      traceId: "trace-active"
    });
    for (let index = 1; index <= 12; index += 1) {
      state = chatReducer(state, {
        type: "chat.submitted",
        content: `queued ${index}`,
        displayText: `queued ${index}`,
        traceId: `trace-${index}`
      });
    }

    expect(state.pendingQueue).toHaveLength(10);
    expect(state.pendingQueue[0]).toMatchObject({ traceId: "trace-3", text: "queued 3" });
    expect(state.pendingQueue.at(-1)).toMatchObject({ traceId: "trace-12", text: "queued 12" });
  });

  it("clears cancel pending when a late cancel notice uses a control trace", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "active",
      displayText: "active",
      traceId: "trace-active"
    });
    state = chatReducer(state, { type: "chat.cancel_requested", traceId: "trace-cancel" });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.notice",
        session_id: "session-1",
        trace_id: "trace-cancel",
        message: "回答已完成，无需取消。"
      }
    });

    expect(state.chatPending).toBe(true);
    expect(state.activeTraceId).toBe("trace-active");
    expect(state.cancelPending).toBe(false);
    expect(state.cancelTraceId).toBeNull();
    expect(state.messages.at(-1)).toMatchObject({
      role: "system",
      text: "回答已完成，无需取消。"
    });
  });

  it("keeps cancel pending for unrelated non-control terminal traces", () => {
    let state = chatReducer(initial(), {
      type: "chat.submitted",
      content: "active",
      displayText: "active",
      traceId: "trace-active"
    });
    state = chatReducer(state, { type: "chat.cancel_requested", traceId: "trace-cancel" });
    state = chatReducer(state, {
      type: "gateway.event",
      event: {
        type: "chat.done",
        session_id: "session-1",
        trace_id: "trace-other"
      }
    });

    expect(state.chatPending).toBe(true);
    expect(state.activeTraceId).toBe("trace-active");
    expect(state.cancelPending).toBe(true);
    expect(state.cancelTraceId).toBe("trace-cancel");
  });

  it("trims the transcript to the latest ten chat turns", () => {
    let state = initial();
    for (let index = 1; index <= 12; index += 1) {
      state = chatReducer(state, {
        type: "chat.submitted",
        content: `user ${index}`,
        displayText: `user ${index}`,
        traceId: `trace-${index}`
      });
      state = chatReducer(state, {
        type: "gateway.event",
        event: {
          type: "chat.delta",
          session_id: "session-1",
          content: `assistant ${index}`
        }
      });
      state = chatReducer(state, {
        type: "gateway.event",
        event: { type: "chat.done", session_id: "session-1", trace_id: `trace-${index}` }
      });
    }

    expect(state.messages).toHaveLength(20);
    expect(state.messages[0]).toMatchObject({ role: "user", text: "user 3" });
    expect(state.messages.at(-1)).toMatchObject({ role: "assistant", text: "assistant 12" });
    expect(state.messages.some((message) => message.text === "user 1")).toBe(false);
    expect(state.messages.some((message) => message.text === "assistant 2")).toBe(false);
  });
});
