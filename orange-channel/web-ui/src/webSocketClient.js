import { buildClientHello } from "./protocol.js";

/**
 * Small WebSocket wrapper that owns hello registration and reconnect timing.
 */
export class OrangeWebSocketClient {
  constructor({
    websocketUrl,
    socketFactory = (url) => new WebSocket(url),
    reconnectDelayMs = 1200,
    onGatewayEvent,
    onStatusChange
  }) {
    this.websocketUrl = websocketUrl;
    this.socketFactory = socketFactory;
    this.reconnectDelayMs = reconnectDelayMs;
    this.onGatewayEvent = onGatewayEvent;
    this.onStatusChange = onStatusChange;
    this.socket = null;
    this.identity = null;
    this.reconnectTimer = null;
    this.intentionalClose = false;
  }

  /**
   * Open a socket for the supplied identity and send client.hello on open.
   */
  connect(identity) {
    this.close({ reconnect: false });
    this.identity = identity;
    this.intentionalClose = false;
    this._setStatus("connecting");
    this.socket = this.socketFactory(this.websocketUrl);
    this.socket.addEventListener("open", () => this._handleOpen());
    this.socket.addEventListener("message", (event) => this._handleMessage(event));
    this.socket.addEventListener("error", () => this._setStatus("reconnecting"));
    this.socket.addEventListener("close", () => this._handleClose());
  }

  /**
   * Send one JSON payload through the active socket.
   */
  send(payload) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket is not connected.");
    }
    this.socket.send(JSON.stringify(payload));
  }

  /**
   * Close the socket and optionally prevent automatic reconnect.
   */
  close({ reconnect = false } = {}) {
    this.intentionalClose = !reconnect;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.socket !== null) {
      this.socket.close();
      this.socket = null;
    }
    if (!reconnect) {
      this._setStatus("disconnected");
    }
  }

  /**
   * Return whether the underlying socket is open.
   */
  isConnected() {
    return this.socket?.readyState === WebSocket.OPEN;
  }

  _handleOpen() {
    this._setStatus("connected");
    this.send(
      buildClientHello({
        sessionId: this.identity.sessionId,
        userId: this.identity.userId
      })
    );
  }

  _handleMessage(event) {
    try {
      this.onGatewayEvent(JSON.parse(event.data));
    } catch {
      this.onGatewayEvent({
        type: "chat.error",
        session_id: this.identity?.sessionId || "default",
        message: "Gateway returned invalid JSON."
      });
    }
  }

  _handleClose() {
    this.socket = null;
    if (this.intentionalClose || this.identity === null) {
      this._setStatus("disconnected");
      return;
    }
    this._setStatus("reconnecting");
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect(this.identity);
    }, this.reconnectDelayMs);
  }

  _setStatus(status) {
    this.onStatusChange(status);
  }
}
