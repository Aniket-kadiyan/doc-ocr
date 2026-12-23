import type { BBox, OCRResult } from "@/types/annotation";
import {
  cropRegion,
  cropRegionWithSurroundings,
  CROP_PAD_PX,
} from "@/lib/canvasUtils";
import { fixEngineeringSymbols } from "@/lib/engineeringSymbols";
import { getTitleKeywords } from "@/lib/titleKeywords";
import { isOcrDebugDumpEnabled, isOcrDebugDumpForce } from "@/lib/ocrDebugDump";
import { mergeSymbolHints } from "@/lib/visualSymbols";
import type {
  ReferencePointsResult,
  ReferenceReadRequest,
} from "@/types/referencePoint";
import { apiRequestError, fetchWithRequestId } from "@/lib/requestDiagnostics";

export type OcrEngine = "paddleocr" | "paddleocr+vision" | "paddleocr+compose";

export interface OcrApiHealth {
  available: boolean;
  paddleocr: boolean;
  trocr: boolean;
}

const DEFAULT_HOST = "http://localhost";
const DEFAULT_PORT = "8000";

/** Keep the deployment address while following the protocol actually serving the UI. */
export function alignApiUrlWithUiProtocol(
  apiUrl: string,
  uiProtocol?: string
): string {
  const protocol =
    uiProtocol ??
    (typeof window !== "undefined" ? window.location.protocol : "");
  if (protocol !== "http:" && protocol !== "https:") {
    return apiUrl.replace(/\/+$/, "");
  }
  try {
    const parsed = new URL(apiUrl);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      parsed.protocol = protocol;
    }
    return parsed.toString().replace(/\/+$/, "");
  } catch {
    return apiUrl.replace(/\/+$/, "");
  }
}

/**
 * Resolve the OCR backend base URL. Precedence:
 *   1. NEXT_PUBLIC_OCR_API_URL — full URL override (e.g. https://ocr.example.com)
 *   2. NEXT_PUBLIC_OCR_API_HOST + NEXT_PUBLIC_OCR_API_PORT — host/port composed
 *      (host may omit the scheme; http:// is assumed)
 *   3. http://localhost:8000
 * The returned URL never has a trailing slash.
 */
export function getOcrApiUrl(): string {
  const fullUrl = process.env.NEXT_PUBLIC_OCR_API_URL?.trim();
  if (fullUrl) return alignApiUrlWithUiProtocol(fullUrl);

  let host = (process.env.NEXT_PUBLIC_OCR_API_HOST?.trim() || DEFAULT_HOST).replace(
    /\/+$/,
    ""
  );
  if (!/^https?:\/\//i.test(host)) host = `http://${host}`;

  const port = process.env.NEXT_PUBLIC_OCR_API_PORT?.trim() || DEFAULT_PORT;
  return alignApiUrlWithUiProtocol(port ? `${host}:${port}` : host);
}

let healthCache: { at: number; health: OcrApiHealth } | null = null;

export async function checkOcrApiHealth(
  force = false
): Promise<OcrApiHealth> {
  const url = getOcrApiUrl();
  const now = Date.now();
  if (!force && healthCache && now - healthCache.at < 10_000) {
    return healthCache.health;
  }

  try {
    const res = await fetchWithRequestId(
      `${url}/health`, { method: "GET" }, { operation: "health.read" }
    );
    if (!res.ok) throw new Error("health check failed");
    const data = (await res.json()) as {
      paddleocr?: boolean;
      trocr?: boolean;
    };
    const health: OcrApiHealth = {
      available: Boolean(data.paddleocr),
      paddleocr: Boolean(data.paddleocr),
      trocr: Boolean(data.trocr),
    };
    healthCache = { at: now, health };
    return health;
  } catch {
    const health: OcrApiHealth = {
      available: false,
      paddleocr: false,
      trocr: false,
    };
    healthCache = { at: now, health };
    return health;
  }
}

interface ApiRecognizeResponse {
  text: string;
  confidence: number;
  engine: string;
  orientation?: "horizontal" | "vertical" | "rotated";
  rotation?: number;
  words?: Array<{
    text: string;
    x: number;
    y: number;
    width: number;
    height: number;
    confidence: number;
  }>;
  symbols_detected?: {
    diameter?: boolean;
    diameter_score?: number;
    plus_minus?: boolean;
    degree?: boolean;
  };
  agreement?: number;
  needs_review?: boolean;
  text_bbox?: { x: number; y: number; width: number; height: number };
  type?: string;
  /** The backend rule engine's result for the recognised text. */
  category?: string;
  subtype?: string | null;
  label?: string;
  debug_dump_dir?: string;
  debug_dump?: {
    active?: boolean;
    skipped_reason?: string | null;
    dir?: string | null;
  };
  timings_ms?: {
    pipeline_total: number;
    paddle_total: number;
    paddle_pass_count: number;
    paddle_passes: Array<{
      stage: string;
      elapsed_ms: number;
      width: number;
      height: number;
      det: boolean;
    }>;
  };
}

export interface SegmentRegion {
  /** Stable backend identity for a deduplicated whole-page detector object. */
  candidateId?: string;
  text: string;
  /**
   * What the recogniser returned before any repair or normalisation. `text`
   * is the normalised value; this is kept beside it for auditing a read.
   */
  rawText?: string;
  confidence: number;
  type?: string;
  /** Feature category from the backend GD&T rule engine (e.g. "Hole"). */
  category?: string;
  subtype?: string;
  /** Suggested balloon label from the rule engine (e.g. "4X Through Hole"). */
  label?: string;
  orientation: "horizontal" | "vertical" | "rotated";
  rotation: number;
  needsReview: boolean;
  /** False when detection succeeded but the single OCR pass was empty/invalid. */
  recognized: boolean;
  /** Whole-page acceptance rule; absent for section scans. */
  pageFilterRule?: string;
  /** Human-readable whole-page acceptance reason. */
  pageFilterReason?: string;
  /** Why this detected object needs manual confirmation. */
  reviewReason?: string;
  /** True when bounded post-detection recovery was attempted. */
  recoveryAttempted?: boolean;
  /** Region box mapped into source-canvas coordinates. */
  valueBox: BBox;
  /**
   * Tight rotated rectangle (source-canvas coords) for a slanted callout: the
   * axis-aligned {@link valueBox} is loose for diagonal text, so this carries a
   * Konva-drawable box (top-left corner + size + clockwise rotation degrees).
   */
  orientedBox?: BBox & { rotation: number };
}

export interface ApiSegmentRegion {
  candidate_id?: string;
  bbox: { x: number; y: number; width: number; height: number };
  text: string;
  /** Unmodified recogniser output; `text` is the normalised value. */
  raw_text?: string;
  confidence: number;
  type?: string;
  /** Feature category / subtype / suggested label from the GD&T rule engine.
   * The backend sends `subtype: null` when a category has none. */
  category?: string;
  subtype?: string | null;
  label?: string;
  orientation?: "horizontal" | "vertical" | "rotated";
  rotation?: number;
  /** Tight rotated rectangle in the same coordinate space as `bbox`. */
  oriented_box?: BBox & { rotation: number };
  needs_review?: boolean;
  recognized?: boolean;
  page_filter_rule?: string;
  page_filter_reason?: string;
  review_reason?: string;
  recovery_attempted?: boolean;
}

export interface ApiSegmentResponse {
  count: number;
  detected_count?: number;
  recognized_count?: number;
  eligible_count?: number;
  excluded_count?: number;
  review_count?: number;
  unread_count?: number;
  skipped_existing_count?: number;
  filter_rule_counts?: Record<string, number>;
  coordinate_space?: "scope" | "page";
  regions: ApiSegmentRegion[];
  review_candidates?: ApiSegmentRegion[];
  candidate_outcomes?: ApiCandidateOutcome[];
}

export interface ApiCandidateOutcome {
  candidate_id?: string;
  bbox: BBox;
  state: "eligible" | "excluded" | "review";
  text?: string;
  raw_text?: string;
  preliminary_text?: string;
  confidence?: number;
  recognized?: boolean;
  reason?: string;
  rule?: string;
  type?: string;
  category?: string;
  subtype?: string;
  label?: string;
  orientation?: "horizontal" | "vertical" | "rotated";
  rotation?: number;
  oriented_box?: BBox & { rotation: number };
  recovery_attempted?: boolean;
  authoritative_reread?: boolean;
}

export interface SegmentCandidateOutcome extends SegmentRegion {
  outcomeState: ApiCandidateOutcome["state"];
  rawText: string;
  preliminaryText?: string;
  outcomeReason: string;
  outcomeRule?: string;
  authoritativeReread?: boolean;
}

function mappedSegmentRegion(
  r: ApiSegmentRegion,
  valueBox: BBox,
  orientedBox?: BBox & { rotation: number }
): SegmentRegion {
  return {
    candidateId: r.candidate_id,
    // Symbol fixing is for dimension callouts (Ø, °, ±) and it collapses
    // newlines. A notes paragraph needs neither: its line breaks are what let
    // the sheet split it back into numbered points, and "fixing" prose only
    // risks turning letters into engineering symbols.
    text:
      isNoteRegion(r) || isGdtRegion(r)
        ? (r.text ?? "")
        : fixEngineeringSymbols(r.text ?? ""),
    rawText: r.raw_text,
    confidence: r.confidence ?? 0,
    type: r.type,
    category: r.category,
    subtype: r.subtype ?? undefined,
    label: r.label,
    orientation: r.orientation ?? "horizontal",
    rotation: r.rotation ?? 0,
    needsReview: r.needs_review ?? false,
    recognized: r.recognized ?? Boolean((r.text ?? "").trim()),
    pageFilterRule: r.page_filter_rule,
    pageFilterReason: r.page_filter_reason,
    reviewReason: r.review_reason,
    recoveryAttempted: r.recovery_attempted,
    valueBox,
    orientedBox,
  };
}

/** Map backend crop coordinates into the drawing's base canvas coordinates. */
export function mapSegmentRegions(
  regions: ApiSegmentRegion[],
  bbox: BBox,
  displayScale = 1
): SegmentRegion[] {
  const pad = Math.max(4, CROP_PAD_PX / displayScale);

  return regions.map((r) => {
    const mapped: BBox = {
      x: bbox.x + (r.bbox.x - CROP_PAD_PX) / displayScale,
      y: bbox.y + (r.bbox.y - CROP_PAD_PX) / displayScale,
      width: r.bbox.width / displayScale,
      height: r.bbox.height / displayScale,
    };

    const outOfBounds =
      !Number.isFinite(mapped.x) ||
      !Number.isFinite(mapped.y) ||
      !Number.isFinite(mapped.width) ||
      !Number.isFinite(mapped.height) ||
      mapped.x < bbox.x - pad ||
      mapped.y < bbox.y - pad ||
      mapped.x + mapped.width > bbox.x + bbox.width + pad ||
      mapped.y + mapped.height > bbox.y + bbox.height + pad;

    const valueBox: BBox = outOfBounds
      ? {
          x: bbox.x,
          y: bbox.y,
          width: bbox.width,
          height: bbox.height,
        }
      : mapped;

    const orientedBox =
      r.oriented_box && !outOfBounds
        ? {
            x: bbox.x + (r.oriented_box.x - CROP_PAD_PX) / displayScale,
            y: bbox.y + (r.oriented_box.y - CROP_PAD_PX) / displayScale,
            width: r.oriented_box.width / displayScale,
            height: r.oriented_box.height / displayScale,
            rotation: r.oriented_box.rotation,
          }
        : undefined;

    return mappedSegmentRegion(r, valueBox, orientedBox);
  });
}

/** Map API regions that are already expressed in full-page coordinates. */
export function mapPageSegmentRegions(
  regions: ApiSegmentRegion[],
  pageBounds: BBox,
  /**
   * Pixels of the scanned image per unit of `pageBounds`. The scan may read a
   * higher-resolution render than the one on screen, in which case the backend
   * returns page coordinates in those larger pixels and they have to come back
   * down before they are used as annotation geometry. Left at 1 the behaviour
   * is unchanged.
   */
  scale = 1
): SegmentRegion[] {
  const toBounds = (value: number) => value / scale;
  return regions.map((r) => {
    const raw: BBox = {
      x: toBounds(r.bbox.x),
      y: toBounds(r.bbox.y),
      width: toBounds(r.bbox.width),
      height: toBounds(r.bbox.height),
    };
    const finite =
      Number.isFinite(raw.x) &&
      Number.isFinite(raw.y) &&
      Number.isFinite(raw.width) &&
      Number.isFinite(raw.height) &&
      raw.width > 0 &&
      raw.height > 0;
    // A box that pokes past the page edge — a note in the corner whose
    // padded box overhangs the border by a few pixels — is cut back to the
    // page. Replacing it with the whole page, as this used to, put the
    // balloon for an edge note in the middle of the sheet.
    const direct = finite ? clampToBounds(raw, pageBounds) : null;
    const invalid = direct === null;

    const orientedBox =
      r.oriented_box && !invalid
        ? {
            x: toBounds(r.oriented_box.x),
            y: toBounds(r.oriented_box.y),
            width: toBounds(r.oriented_box.width),
            height: toBounds(r.oriented_box.height),
            rotation: r.oriented_box.rotation,
          }
        : undefined;

    return mappedSegmentRegion(r, direct ?? pageBounds, orientedBox);
  });
}

/** `box` cut back to `bounds`, or null when nothing of it lies inside. */
function clampToBounds(box: BBox, bounds: BBox): BBox | null {
  const x0 = Math.max(box.x, bounds.x);
  const y0 = Math.max(box.y, bounds.y);
  const x1 = Math.min(box.x + box.width, bounds.x + bounds.width);
  const y1 = Math.min(box.y + box.height, bounds.y + bounds.height);
  if (x1 - x0 <= 0 || y1 - y0 <= 0) return null;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** Map the detector outcome ledger through the same geometry path as rows. */
export function mapSegmentCandidateOutcomes(
  outcomes: ApiCandidateOutcome[],
  bounds: BBox,
  scale: number,
  coordinateSpace: "scope" | "page"
): SegmentCandidateOutcome[] {
  const apiRegions: ApiSegmentRegion[] = outcomes.map((outcome) => ({
    candidate_id: outcome.candidate_id,
    bbox: outcome.bbox,
    text: outcome.text ?? "",
    confidence: outcome.confidence ?? 0,
    type: outcome.type,
    category: outcome.category,
    subtype: outcome.subtype,
    label: outcome.label,
    orientation: outcome.orientation,
    rotation: outcome.rotation,
    oriented_box: outcome.oriented_box,
    needs_review: outcome.state === "review",
    recognized: outcome.recognized,
    page_filter_rule: outcome.rule,
    page_filter_reason: outcome.reason,
    review_reason: outcome.state === "review" ? outcome.reason : undefined,
    recovery_attempted: outcome.recovery_attempted,
  }));
  const mapped =
    coordinateSpace === "page"
      ? mapPageSegmentRegions(apiRegions, bounds, scale)
      : mapSegmentRegions(apiRegions, bounds, scale);

  return mapped.map((region, index) => {
    const outcome = outcomes[index];
    return {
      ...region,
      outcomeState: outcome.state,
      rawText: outcome.raw_text ?? outcome.text ?? "",
      preliminaryText: outcome.preliminary_text,
      outcomeReason: outcome.reason ?? "",
      outcomeRule: outcome.rule,
      authoritativeReread: outcome.authoritative_reread,
    };
  });
}

/**
 * Auto-segment one selection into multiple per-value reads.
 *
 * Crops + POSTs the drawn box exactly like {@link runPaddleOcr}, then maps each
 * returned region's box (received-crop pixels) back into source-canvas coords
 * using the same arithmetic as the single-value valueBox mapping below.
 */
/** A notes paragraph region, flagged as such by the backend rule engine. */
function isNoteRegion(r: { type?: string; category?: string }): boolean {
  return r.category === "General Note" || r.type === "General Note";
}

/**
 * A feature control frame read by the backend's GD&T pass. Its text is
 * ``⌖ Ø0.3 A`` — the registry glyph, then the fields — and the symbol fixer
 * must not touch it: that fixer turns a leading ⊕ into Ø, which would rewrite
 * a position control as a diameter.
 */
function isGdtRegion(r: { type?: string; category?: string }): boolean {
  return r.category === "GD&T" || r.type === "GD&T";
}

export async function runSegmentOcr(
  sourceCanvas: HTMLCanvasElement,
  bbox: BBox,
  displayScale = 1
): Promise<SegmentRegion[]> {
  const url = getOcrApiUrl();
  const crop = cropRegion(sourceCanvas, bbox, displayScale);

  const blob = await new Promise<Blob>((resolve, reject) => {
    crop.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Failed to encode crop"));
    }, "image/png");
  });

  const form = new FormData();
  form.append("file", blob, "crop.png");

  const debugDump = isOcrDebugDumpEnabled();
  const debugForce = isOcrDebugDumpForce();
  const params = new URLSearchParams();
  if (debugDump) params.set("debug_dump", "1");
  if (debugForce) params.set("debug_dump_force", "1");
  const segmentUrl = params.toString()
    ? `${url}/ocr/segment?${params}`
    : `${url}/ocr/segment`;

  const headers: Record<string, string> = {};
  if (debugDump) headers["X-Debug-Dump"] = "1";
  if (debugForce) headers["X-Debug-Dump-Force"] = "1";

  const res = await fetchWithRequestId(
    segmentUrl,
    { method: "POST", headers, body: form },
    { operation: "ocr.segment" }
  );

  if (!res.ok) {
    throw apiRequestError(res, `Segment API error: ${res.status}`, "ocr.segment");
  }

  const data = (await res.json()) as ApiSegmentResponse;

  return mapSegmentRegions(data.regions ?? [], bbox, displayScale);
}

/** The labelling rules' verdict on one piece of text. */
export interface RuleClassification {
  text: string;
  category: string;
  subtype?: string | null;
  label: string;
}

/**
 * Apply the backend labelling rules to text that was typed or corrected.
 *
 * The rule engine lives in one place, the backend; this asks it rather than
 * keeping a second copy of the rules here. Throws when the backend cannot be
 * reached, so a caller can decide what an unclassified value means.
 */
export async function classifyValues(
  texts: string[]
): Promise<RuleClassification[]> {
  if (texts.length === 0) return [];
  const res = await fetchWithRequestId(
    `${getOcrApiUrl()}/ocr/classify`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts }),
    },
    { operation: "ocr.classify" }
  );
  if (!res.ok) {
    throw apiRequestError(res, `Classify API error: ${res.status}`, "ocr.classify");
  }
  const data = (await res.json()) as { results?: RuleClassification[] };
  return data.results ?? [];
}

/** One title-block field read off the sheet for a configured keyword. */
export interface TitleField {
  keyword: string;
  label: string;
  /** "" when the keyword was not found — the sheet still gets a row for it. */
  value: string;
  confidence: number;
  /** Null when not found, so there is nothing to place a balloon on. */
  bbox: BBox | null;
}

/**
 * The PDF behind a title-field page canvas. A page with a text layer is then
 * read from that text (milliseconds, exact) instead of OCR'd (23-54 s).
 * `renderScale` is the canvas's pixels per PDF point.
 */
export interface TitleFieldSourcePdf {
  pdf: Blob;
  page: number;
  renderScale: number;
}

/**
 * Read the configured title-block keywords from a WHOLE page.
 *
 * Runs against the full page canvas rather than an Auto-Segment selection: the
 * title block sits at a fixed place on the sheet, so scanning only the drawn
 * rectangle made the result depend on where that box landed (a selection over
 * the upper sheet found the revision table's REV and missed DWG NO. at the
 * bottom). Coordinates come back in page space, so no crop mapping is needed.
 */
export async function runTitleFields(
  pageCanvas: HTMLCanvasElement,
  keywords: string[] = getTitleKeywords(),
  sourcePdf?: TitleFieldSourcePdf
): Promise<TitleField[]> {
  if (keywords.length === 0) return [];

  const blob = await new Promise<Blob>((resolve, reject) => {
    pageCanvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Failed to encode page"));
    }, "image/png");
  });

  const form = new FormData();
  form.append("file", blob, "page.png");
  form.append("keywords", keywords.join(","));
  if (sourcePdf) {
    form.append("source_pdf", sourcePdf.pdf, "drawing.pdf");
    form.append("page", String(sourcePdf.page));
    form.append("pdf_render_scale", String(sourcePdf.renderScale));
  }

  const res = await fetchWithRequestId(
    `${getOcrApiUrl()}/ocr/title-fields`,
    { method: "POST", body: form },
    { operation: "ocr.title-fields" }
  );
  if (!res.ok) {
    throw apiRequestError(
      res, `Title fields API error: ${res.status}`, "ocr.title-fields"
    );
  }

  const data = (await res.json()) as { fields?: TitleField[] };
  return data.fields ?? [];
}

/**
 * Read the sheet's coordinate reference table and locate its point names.
 *
 * `displayScale` is the submitted canvas's pixels per annotation pixel, and
 * every box comes back already divided by it — the same contract the scan job
 * uses, so the result drops straight onto the drawing. `request` asks the
 * model-backed pass to read one drawn region or one picked candidate.
 */
export async function runReferencePoints(
  pageCanvas: HTMLCanvasElement,
  displayScale = 1,
  request: ReferenceReadRequest = {}
): Promise<ReferencePointsResult> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    pageCanvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Failed to encode page"));
    }, "image/png");
  });

  const form = new FormData();
  form.append("file", blob, "page.png");
  form.append("display_scale", String(displayScale));
  // Only the model-backed pass (OCR_VLM_REFERENCE_ENABLED) reads these; the
  // region is in annotation coordinates, like every box this route returns.
  if (request.region) form.append("region", JSON.stringify(request.region));
  if (request.tableKind) form.append("table_kind", request.tableKind);
  if (request.candidateId) form.append("candidate_id", request.candidateId);
  if (request.detections?.length) {
    form.append("detections", JSON.stringify(request.detections));
  }

  const res = await fetchWithRequestId(
    `${getOcrApiUrl()}/ocr/reference-points`,
    { method: "POST", body: form },
    { operation: "ocr.reference-points" }
  );
  if (!res.ok) {
    throw apiRequestError(
      res, `Reference points API error: ${res.status}`, "ocr.reference-points"
    );
  }
  return (await res.json()) as ReferencePointsResult;
}

export async function runPaddleOcr(
  sourceCanvas: HTMLCanvasElement,
  bbox: BBox,
  displayScale = 1,
  readFrames = false
): Promise<OCRResult & { engine: OcrEngine }> {
  const url = getOcrApiUrl();
  const crop = cropRegion(sourceCanvas, bbox, displayScale);

  const blob = await new Promise<Blob>((resolve, reject) => {
    crop.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error("Failed to encode crop"));
    }, "image/png");
  });

  const form = new FormData();
  form.append("file", blob, "crop.png");
  // A feature control frame is read from the page around the box: OCR alone
  // has no ◎ and reads it as "0".
  if (readFrames) {
    const surroundings = await new Promise<Blob>((resolve, reject) => {
      cropRegionWithSurroundings(sourceCanvas, bbox, displayScale).toBlob(
        (b) => (b ? resolve(b) : reject(new Error("Failed to encode crop"))),
        "image/png"
      );
    });
    form.append("context", surroundings, "context.png");
    form.append(
      "drawn_box",
      [
        CROP_PAD_PX,
        CROP_PAD_PX,
        crop.width - 2 * CROP_PAD_PX,
        crop.height - 2 * CROP_PAD_PX,
      ].join(",")
    );
  }

  const debugDump = isOcrDebugDumpEnabled();
  const debugForce = isOcrDebugDumpForce();
  const params = new URLSearchParams();
  if (debugDump) params.set("debug_dump", "1");
  if (debugForce) params.set("debug_dump_force", "1");
  const recognizeUrl = params.toString()
    ? `${url}/ocr/recognize?${params}`
    : `${url}/ocr/recognize`;

  const headers: Record<string, string> = {};
  if (debugDump) headers["X-Debug-Dump"] = "1";
  if (debugForce) headers["X-Debug-Dump-Force"] = "1";

  const res = await fetchWithRequestId(
    recognizeUrl,
    { method: "POST", headers, body: form },
    { operation: "ocr.recognize" }
  );

  if (!res.ok) {
    throw apiRequestError(res, `OCR API error: ${res.status}`, "ocr.recognize");
  }

  const data = (await res.json()) as ApiRecognizeResponse;
  const engine = (data.engine ?? "paddleocr") as OcrEngine;
  // O1 performance telemetry. This can be removed or feature-gated after
  // optimization work has been completed.
  if (data.timings_ms && typeof window !== "undefined") {
    console.info("[ocr timing]", data.timings_ms);
  }

  const base = data.text ?? "";
  const composed = (data.engine ?? "").includes("compose");
  // A frame's text comes from the frame parser, symbols and spacing final.
  const frame = data.engine === "gdt_frame";
  const merged =
    frame || composed || /^[\s]*Ø/.test(base)
      ? base
      : mergeSymbolHints(base, data.symbols_detected ?? {});

  // Map the backend's tight text bbox (received-crop pixels) back to
  // source-canvas coordinates so the balloon can snap to the actual value.
  let valueBox: BBox | undefined;
  const tb = data.text_bbox;
  if (tb && tb.width > 0 && tb.height > 0) {
    const mapped: BBox = {
      x: bbox.x + (tb.x - CROP_PAD_PX) / displayScale,
      y: bbox.y + (tb.y - CROP_PAD_PX) / displayScale,
      width: tb.width / displayScale,
      height: tb.height / displayScale,
    };

    // If mapping goes far outside the user-drawn bbox, ignore it.
    // This prevents annotations from rendering off-canvas when bbox mapping
    // is wrong for some crop sizes / rotations.
    const pad = Math.max(4, CROP_PAD_PX / displayScale);
    const outOfBounds =
      !Number.isFinite(mapped.x) ||
      !Number.isFinite(mapped.y) ||
      !Number.isFinite(mapped.width) ||
      !Number.isFinite(mapped.height) ||
      mapped.x < bbox.x - pad ||
      mapped.y < bbox.y - pad ||
      mapped.x + mapped.width > bbox.x + bbox.width + pad ||
      mapped.y + mapped.height > bbox.y + bbox.height + pad;

    if (!outOfBounds) {
      valueBox = mapped;
    }
  }

  if (debugDump && typeof window !== "undefined") {
    const info = data.debug_dump;
    if (info?.dir) {
      console.info("[ocr debug] wrote steps →", info.dir);
    } else if (info?.skipped_reason) {
      console.warn("[ocr debug] skipped:", info.skipped_reason);
    }
  }

  return {
    text: frame ? base : fixEngineeringSymbols(merged),
    confidence: data.confidence ?? 0,
    rotation: data.rotation ?? 0,
    orientation: data.orientation ?? "horizontal",
    words: data.words ?? [],
    engine,
    agreement: data.agreement,
    needsReview: data.needs_review,
    // Kept so a balloon saved from this read carries the rule engine's
    // label; dropping them here is why manual balloons had none.
    rule: data.label || data.category
      ? { text: base, category: data.category ?? "", label: data.label ?? "" }
      : undefined,
    valueBox,
    debugDumpDir: data.debug_dump_dir ?? data.debug_dump?.dir ?? undefined,
    debugDumpSkipped: data.debug_dump?.skipped_reason ?? undefined,
  };
}
