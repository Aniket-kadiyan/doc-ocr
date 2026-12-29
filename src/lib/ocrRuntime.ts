import { getOcrApiUrl } from "@/lib/paddleOcrClient";
import { fetchWithRequestId } from "@/lib/requestDiagnostics";

/** `GET /ocr/runtime`: see `vlm_reader.runtime_status` in the backend. */
export interface OcrRuntime {
  state: "off" | "standby" | "starting" | "running" | "unavailable";
  server: string | null;
  /** The model scans read with; null when PaddleOCR reads by configuration. */
  model: string | null;
  /** Models the server can switch between; empty when it holds one. */
  choices: string[];
  /** Epoch seconds of the model's last answer. */
  last_reply_at: number | null;
}

export interface RuntimeBadge {
  label: string;
  detail: string;
  tone: "good" | "neutral" | "warning" | "error";
}

export const modelName = (model: string | null) =>
  model ? model.charAt(0).toUpperCase() + model.slice(1) : "The model";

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
  const model = modelName(runtime.model);
  switch (runtime.state) {
    case "running":
      return {
        label: model,
        detail: `${model} on ${server} answered its last request. It reads the values in scans.`,
        tone: "good",
      };
    case "starting":
      return {
        label: `${model} starting`,
        detail: `${model} on ${server} is starting. This takes about four minutes, and the scan waits for it.`,
        tone: "warning",
      };
    case "standby":
      return {
        label: `${model} ready`,
        detail: `${model} on ${server} is set up but has not read anything since the OCR server started. The next scan will use it.`,
        tone: "neutral",
      };
    case "unavailable":
      return {
        label: `OCR (${model} down)`,
        detail: `${model} on ${server} did not start or its last request failed. PaddleOCR reads the values instead.`,
        tone: "warning",
      };
    default:
      return {
        label: "OCR",
        detail: "PaddleOCR reads the values in scans. The model is switched off.",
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

/** Switches the server to another model. Throws with the backend's reason. */
export async function chooseOcrModel(model: string): Promise<OcrRuntime> {
  const response = await fetchWithRequestId(
    `${getOcrApiUrl()}/ocr/runtime/model`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    },
    { operation: "runtime.model" }
  );
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.detail ?? "Could not switch the model.");
  return body as OcrRuntime;
}
