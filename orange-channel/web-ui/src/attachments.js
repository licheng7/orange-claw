/**
 * Validate and encode one browser file into the Gateway attachment wire format.
 */
export async function prepareAttachment(file, runtimeConfig) {
  const validation = validateAttachmentFile(file, runtimeConfig);
  if (!validation.ok) {
    throw new Error(validation.error);
  }
  return {
    filename: file.name,
    mime_type: validation.mimeType,
    size_bytes: file.size,
    content_base64: await readFileAsBase64(file)
  };
}

/**
 * Return whether a file matches the shared extension/MIME and size constraints.
 */
export function validateAttachmentFile(file, runtimeConfig) {
  const extension = extensionForFilename(file.name);
  const mimeType = runtimeConfig.attachmentMimeByExtension[extension];
  if (!mimeType) {
    return { ok: false, error: `暂不支持该文件类型：${extension || "无扩展名"}` };
  }
  if (file.size > runtimeConfig.maxAttachmentBytes) {
    return { ok: false, error: "附件不能超过 10 MiB。" };
  }
  return { ok: true, mimeType };
}

/**
 * Return a lower-case extension including the leading dot.
 */
export function extensionForFilename(filename) {
  const index = String(filename).lastIndexOf(".");
  if (index < 0) {
    return "";
  }
  return String(filename).slice(index).toLowerCase();
}

/**
 * Format a byte count with compact binary units for attachment chips.
 */
export function formatBytes(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error || new Error("read error"));
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.readAsDataURL(file);
  });
}
