import { describe, expect, it, vi } from "vitest";

import { OrangeWebSocketClient } from "./webSocketClient.js";

class FakeSocket {
  constructor() {
    this.readyState = WebSocket.CONNECTING;
    this.sent = [];
    this.handlers = {};
  }

  addEventListener(name, handler) {
    this.handlers[name] = handler;
  }

  send(payload) {
    this.sent.push(JSON.parse(payload));
  }

  close() {
    this.readyState = WebSocket.CLOSED;
  }

  emit(name, event = {}) {
    this.handlers[name]?.(event);
  }
}

describe("OrangeWebSocketClient", () => {
  it("sends client.hello after the socket opens", () => {
    const fakeSocket = new FakeSocket();
    const onGatewayEvent = vi.fn();
    const statuses = [];
    const client = new OrangeWebSocketClient({
      websocketUrl: "ws://gateway.test/v1/ws",
      socketFactory: () => fakeSocket,
      onGatewayEvent,
      onStatusChange: (status) => statuses.push(status)
    });

    client.connect({ sessionId: "session-1", userId: "user-1" });
    fakeSocket.readyState = WebSocket.OPEN;
    fakeSocket.emit("open");

    expect(statuses).toContain("connected");
    expect(fakeSocket.sent[0]).toMatchObject({
      type: "client.hello",
      session_id: "session-1",
      user_id: "user-1",
      source: "web-ui"
    });
  });

  it("parses gateway messages and forwards objects to the reducer", () => {
    const fakeSocket = new FakeSocket();
    const onGatewayEvent = vi.fn();
    const client = new OrangeWebSocketClient({
      websocketUrl: "ws://gateway.test/v1/ws",
      socketFactory: () => fakeSocket,
      onGatewayEvent,
      onStatusChange: vi.fn()
    });

    client.connect({ sessionId: "session-1", userId: "user-1" });
    fakeSocket.emit("message", { data: JSON.stringify({ type: "chat.done" }) });

    expect(onGatewayEvent).toHaveBeenCalledWith({ type: "chat.done" });
  });
});
