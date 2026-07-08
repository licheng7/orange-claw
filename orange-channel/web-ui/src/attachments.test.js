import { describe, expect, it } from "vitest";

import { extensionForFilename, validateAttachmentFile } from "./attachments.js";

const runtimeConfig = {
  maxAttachmentBytes: 100,
  attachmentMimeByExtension: {
    ".html": "text/html",
    ".txt": "text/plain"
  }
};

describe("attachment validation", () => {
  it("accepts shared html extension whitelist entries", () => {
    const file = new File(["<html></html>"], "index.html", { type: "text/html" });

    expect(validateAttachmentFile(file, runtimeConfig)).toEqual({
      ok: true,
      mimeType: "text/html"
    });
  });

  it("rejects unsupported extensions and oversize files", () => {
    expect(extensionForFilename("archive.tar.gz")).toBe(".gz");
    expect(
      validateAttachmentFile(new File(["hello"], "note.exe"), runtimeConfig)
    ).toMatchObject({ ok: false });
    expect(
      validateAttachmentFile(new File(["x".repeat(101)], "note.txt"), runtimeConfig)
    ).toMatchObject({ ok: false, error: "附件不能超过 10 MiB。" });
  });
});
