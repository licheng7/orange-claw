import { DEVICE_USER_ID_PATTERN, SESSION_ID_KEY, USER_ID_KEY } from "./constants.js";

/**
 * Resolve the browser user ID, generating a TUI-compatible device ID when enabled.
 */
export function resolveInitialUserId({ defaultUserId, autoGenerateUserId }, storage = localStorage) {
  const stored = readStorage(storage, USER_ID_KEY);
  if (stored && DEVICE_USER_ID_PATTERN.test(stored)) {
    return stored;
  }
  if (!autoGenerateUserId) {
    return defaultUserId || "default";
  }
  const generated = newDeviceUserId();
  writeStorage(storage, USER_ID_KEY, generated);
  return generated;
}

/**
 * Resolve the browser session ID without inventing a Gateway session locally.
 */
export function resolveInitialSessionId({ defaultSessionId }, storage = localStorage) {
  return readStorage(storage, SESSION_ID_KEY) || defaultSessionId || "default";
}

/**
 * Persist user and session IDs after user edits or Gateway session sync.
 */
export function persistIdentity({ userId, sessionId }, storage = localStorage) {
  if (userId) {
    writeStorage(storage, USER_ID_KEY, userId);
  }
  if (sessionId) {
    writeStorage(storage, SESSION_ID_KEY, sessionId);
  }
}

/**
 * Return a browser-generated device user ID with the same format as the TUI.
 */
export function newDeviceUserId() {
  return `device-${crypto.randomUUID().replace(/-/g, "")}`;
}

function readStorage(storage, key) {
  try {
    return storage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(storage, key, value) {
  try {
    storage.setItem(key, value);
  } catch {
    return;
  }
}
