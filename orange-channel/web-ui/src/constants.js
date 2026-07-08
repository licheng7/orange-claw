export const WEB_UI_SOURCE = "web-ui";
export const USER_ID_KEY = "orange.web.user_id";
export const SESSION_ID_KEY = "orange.web.session_id";
export const DEVICE_USER_ID_PATTERN = /^device-[0-9a-f]{32}$/;
export const ONLY_ATTACHMENT_PROMPT = "请解析附件内容。";
export const FREEFORM_ASK_OPTION = "其他，我自己输入";
export const DEFAULT_GATEWAY_URL = "http://127.0.0.1:8080";

export const SLASH_COMMANDS = [
  { name: "/new-session", description: "Start a fresh gateway session.", remote: true },
  { name: "/attach", description: "Attach one file for the next message." },
  { name: "/clear", description: "Clear the local transcript." },
  { name: "/help", description: "Show available commands." },
  { name: "/cancel", description: "Cancel the running agent message." }
];

/**
 * Return the slash command help text shared by reducer tests and the React UI.
 */
export function slashHelpText() {
  const nameWidth = Math.max(...SLASH_COMMANDS.map((command) => command.name.length));
  return [
    "Available commands:",
    ...SLASH_COMMANDS.map(
      (command) => `${command.name.padEnd(nameWidth)}  ${command.description}`
    )
  ].join("\n");
}
