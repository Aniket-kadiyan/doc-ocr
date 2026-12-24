import { getOcrApiUrl } from "@/lib/paddleOcrClient";
import { fetchWithRequestId } from "@/lib/requestDiagnostics";

/** `GET /ocr/runtime`: see `vlm_reader.runtime_status` in the backend. */
export interface OcrRuntime {
  state: "off" | "standby" | "starting" | "running" | "unavailable";
  server: string | null;
  /** Epoch seconds of the model's last answer. */
  last_reply_at: number | null;
}

export interface RuntimeBadge {
  label: string;
  detail: string;
  tone: "good" | "neutral" | "warning" | "error";
}

/** What the badge says. `null` means the backend did not answer. */
export function describeRuntime(runtime: OcrRuntime | null): RuntimeBadge {
  if (!runtime) {
    return {
      label: "Offline",
      detail: "The OCR server is not responding, so drawings cannot be scanned.",
      tone: "error",
    };
  }
  const server = runtime.server ?? "its server";
  switch (runtime.state) {
    case "running":
      return {
        label: "Qwen",
        detail: `Qwen on ${server} answered its last request. It reads the values in scans.`,
        tone: "good",
      };
    case "starting":
      return {
        label: "Qwen starting",
        detail: `Qwen on ${server} is starting. This takes about four minutes, and the scan waits for it.`,
        tone: "warning",
      };
    case "standby":
      return {
        label: "Qwen ready",
        detail: `Qwen on ${server} is set up but has not read anything since the OCR server started. The next scan will use it.`,
        tone: "neutral",
      };
    case "unavailable":
      return {
        label: "OCR (Qwen down)",
        detail: `Qwen on ${server} did not start or its last request failed. PaddleOCR reads the values instead.`,
        tone: "warning",
      };
    default:
      return {
        label: "OCR",
        detail: "PaddleOCR reads the values in scans. Qwen is switched off.",
        tone: "neutral",
      };
  }
}

export async function fetchOcrRuntime(): Promise<OcrRuntime | null> {
  try {
    const response = await fetchWithRequestId(
      `${getOcrApiUrl()}/ocr/runtime`,
      { method: "GET", signal: AbortSignal.timeout(8_000) },
      { operation: "runtime.read" }
    );
    return response.ok ? ((await response.json()) as OcrRuntime) : null;
  } catch {
    return null;
  }
}
