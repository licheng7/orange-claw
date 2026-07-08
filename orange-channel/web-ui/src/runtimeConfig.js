import { DEFAULT_GATEWAY_URL, WEB_UI_SOURCE } from "./constants.js";

/**
 * Normalize server-provided runtime config into the shape used by React code.
 */
export function normalizeRuntimeConfig(rawConfig = globalThis.window?.ORANGE_WEB_UI_CONFIG || {}) {
  const gatewayUrl = trimTrailingSlash(rawConfig.gatewayUrl || DEFAULT_GATEWAY_URL);
  const attachmentMimeByExtension = normalizeExtensionMap(
    rawConfig.attachmentMimeByExtension || {}
  );
  return {
    gatewayUrl,
    websocketUrl: deriveWebSocketUrl(gatewayUrl),
    source: WEB_UI_SOURCE,
    defaultTenantId: rawConfig.defaultTenantId || "default",
    defaultUserId: rawConfig.defaultUserId || "default",
    defaultSessionId: rawConfig.defaultSessionId || "default",
    autoGenerateUserId: rawConfig.autoGenerateUserId !== false,
    pageTitle: rawConfig.pageTitle || "Orange Claw Web UI",
    maxAttachmentBytes: Number(rawConfig.maxAttachmentBytes || 10 * 1024 * 1024),
    attachmentMimeByExtension
  };
}

/**
 * Convert a Gateway HTTP base URL into the /v1/ws WebSocket endpoint.
 */
export function deriveWebSocketUrl(gatewayUrl) {
  const url = new URL("/v1/ws", gatewayUrl);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

/**
 * Return an input accept string from a normalized extension-to-MIME mapping.
 */
export function attachmentAcceptValue(attachmentMimeByExtension) {
  return Object.keys(attachmentMimeByExtension).sort().join(",");
}

/**
 * Remove trailing slashes while preserving a complete URL root.
 */
export function trimTrailingSlash(value) {
  return String(value).replace(/\/+$/, "");
}

/**
 * Normalize extension keys to lower-case values with a leading dot.
 */
export function normalizeExtensionMap(rawMap) {
  return Object.fromEntries(
    Object.entries(rawMap)
      .map(([extension, mimeType]) => {
        const normalized = String(extension).trim().toLowerCase();
        const key = normalized.startsWith(".") ? normalized : `.${normalized}`;
        return [key, String(mimeType).trim()];
      })
      .filter(([extension, mimeType]) => extension.length > 1 && mimeType)
      .sort(([left], [right]) => left.localeCompare(right))
  );
}
