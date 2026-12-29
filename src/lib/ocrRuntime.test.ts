import { describe, expect, it } from "vitest";
import { describeRuntime, type OcrRuntime } from "@/lib/ocrRuntime";

const runtime = (state: OcrRuntime["state"]): OcrRuntime => ({
  state,
  server: "Google Cloud",
  model: "gemma",
  choices: ["gemma", "qwen"],
  last_reply_at: null,
});

describe("describeRuntime", () => {
  it("names the reader in use", () => {
    expect(describeRuntime(runtime("running")).label).toBe("Gemma");
    expect(describeRuntime({ ...runtime("running"), model: "qwen" }).label).toBe("Qwen");
    expect(describeRuntime(runtime("off")).label).toBe("OCR");
  });

  it("does not claim Gemma is reading when PaddleOCR stands in", () => {
    const badge = describeRuntime(runtime("unavailable"));
    expect(badge.label).toBe("OCR (Gemma down)");
    expect(badge.tone).toBe("warning");
  });

  it("says when the backend is unreachable", () => {
    expect(describeRuntime(null).label).toBe("Offline");
  });
});
