import { describe, expect, it } from "vitest";
import {
  alignApiUrlWithUiProtocol,
  mapPageSegmentRegions,
  mapSegmentCandidateOutcomes,
  mapSegmentRegions,
  runReferencePoints,
} from "@/lib/paddleOcrClient";

describe("OCR API transport", () => {
  it("uses HTTPS when the UI actually started with HTTPS", () => {
    expect(
      alignApiUrlWithUiProtocol("http://qtracx-server:8000", "https:")
    ).toBe("https://qtracx-server:8000");
  });

  it("uses HTTP after an HTTPS startup fallback", () => {
    expect(
      alignApiUrlWithUiProtocol("https://qtracx-server:8000", "http:")
    ).toBe("http://qtracx-server:8000");
  });

  it("removes trailing slashes without changing non-browser schemes", () => {
    expect(alignApiUrlWithUiProtocol("custom://server///", "file:")).toBe(
      "custom://server"
    );
  });
});

describe("scan result coordinate mapping", () => {
  it("maps padded crop coordinates back to the base drawing", () => {
    const [mapped] = mapSegmentRegions(
      [
        {
          bbox: { x: 30, y: 40, width: 50, height: 12 },
          text: "25",
          confidence: 0.9,
        },
      ],
      { x: 100, y: 200, width: 300, height: 180 }
    );

    expect(mapped.valueBox).toEqual({
      x: 110,
      y: 220,
      width: 50,
      height: 12,
    });
  });

  it("falls back to the selected scope when backend coordinates are invalid", () => {
    const scope = { x: 100, y: 200, width: 300, height: 180 };
    const [mapped] = mapSegmentRegions(
      [
        {
          bbox: { x: 9999, y: 40, width: 50, height: 12 },
          text: "25",
          confidence: 0.9,
        },
      ],
      scope
    );

    expect(mapped.valueBox).toEqual(scope);
  });

  it("retains a detected object whose single OCR pass was unreadable", () => {
    const [mapped] = mapSegmentRegions(
      [
        {
          bbox: { x: 30, y: 40, width: 50, height: 12 },
          text: "",
          confidence: 0,
          recognized: false,
          needs_review: true,
        },
      ],
      { x: 100, y: 200, width: 300, height: 180 }
    );

    expect(mapped.text).toBe("");
    expect(mapped.recognized).toBe(false);
    expect(mapped.needsReview).toBe(true);
  });

  it("preserves the whole-page eligibility reason on accepted values", () => {
    const [mapped] = mapSegmentRegions(
      [
        {
          bbox: { x: 30, y: 40, width: 50, height: 12 },
          text: "M8",
          confidence: 0.95,
          page_filter_rule: "numeric_component",
          page_filter_reason:
            "Contains a numeric component and matches no exclusion",
        },
      ],
      { x: 100, y: 200, width: 300, height: 180 }
    );

    expect(mapped.pageFilterRule).toBe("numeric_component");
    expect(mapped.pageFilterReason).toContain("numeric component");
  });

  it("keeps full-page response coordinates without subtracting crop padding", () => {
    const [mapped] = mapPageSegmentRegions(
      [
        {
          bbox: { x: 130, y: 240, width: 50, height: 12 },
          text: "25",
          confidence: 0.9,
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 }
    );

    expect(mapped.valueBox).toEqual({
      x: 130,
      y: 240,
      width: 50,
      height: 12,
    });
  });

  it("brings a higher-resolution page scan back to viewer coordinates", () => {
    // The scan may read a 250dpi render while the viewer shows 1.5x, so the
    // backend returns page coordinates in those larger pixels. Placing them
    // unscaled put every balloon about 2.3x too far right and down, off the
    // drawing entirely.
    const scale = 250 / 72 / 1.5;
    const [mapped] = mapPageSegmentRegions(
      [
        {
          bbox: {
            x: 130 * scale,
            y: 240 * scale,
            width: 50 * scale,
            height: 12 * scale,
          },
          text: "25",
          confidence: 0.9,
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 },
      scale
    );

    expect(mapped.valueBox.x).toBeCloseTo(130, 6);
    expect(mapped.valueBox.y).toBeCloseTo(240, 6);
    expect(mapped.valueBox.width).toBeCloseTo(50, 6);
    expect(mapped.valueBox.height).toBeCloseTo(12, 6);
  });

  it("judges bounds in viewer space, not scanned-image space", () => {
    // A region beyond the page must still fall back to the page rectangle
    // once scaled; checking hi-res coordinates against hi-res bounds would
    // wrongly accept it.
    const [mapped] = mapPageSegmentRegions(
      [
        {
          // 2400/2 = 1200, past the 1000-wide page once scaled.
          bbox: { x: 2400, y: 100, width: 50, height: 12 },
          text: "25",
          confidence: 0.9,
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 },
      2
    );

    expect(mapped.valueBox).toEqual({ x: 0, y: 0, width: 1000, height: 700 });
  });

  it("cuts a box overhanging the page edge back to the page", () => {
    // A note in the bottom-left corner: its padded box reaches a few pixels
    // past the left and bottom edges. It used to be replaced by the whole
    // page, which put the balloon in the middle of the sheet.
    const [mapped] = mapPageSegmentRegions(
      [
        {
          bbox: { x: -4, y: 640, width: 300, height: 64 },
          text: "1. MATERIAL MUST BE FREE FROM CRACK.",
          confidence: 1,
          type: "General Note",
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 }
    );

    expect(mapped.valueBox).toEqual({ x: 0, y: 640, width: 296, height: 60 });
  });

  it("preserves post-scan review identity and reason", () => {
    const [mapped] = mapPageSegmentRegions(
      [
        {
          candidate_id: "C0042",
          bbox: { x: 130, y: 240, width: 50, height: 12 },
          text: "R5.0",
          confidence: 0.61,
          needs_review: true,
          review_reason: "Recovery reads did not reach a stable consensus",
          recovery_attempted: true,
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 }
    );

    expect(mapped.candidateId).toBe("C0042");
    expect(mapped.needsReview).toBe(true);
    expect(mapped.reviewReason).toContain("stable consensus");
    expect(mapped.recoveryAttempted).toBe(true);
  });

  it("maps excluded outcomes with OCR and filter evidence intact", () => {
    const [mapped] = mapSegmentCandidateOutcomes(
      [
        {
          candidate_id: "C0043",
          bbox: { x: 260, y: 480, width: 100, height: 24 },
          state: "excluded",
          text: "REV A",
          raw_text: "REV 4",
          preliminary_text: "REY 4",
          confidence: 0.74,
          recognized: true,
          reason: "Title-block text is not a drawing value",
          rule: "title_block",
          category: "Title Block",
          orientation: "horizontal",
          rotation: 0,
          authoritative_reread: true,
        },
      ],
      { x: 0, y: 0, width: 1000, height: 700 },
      2,
      "page"
    );

    expect(mapped).toMatchObject({
      candidateId: "C0043",
      outcomeState: "excluded",
      text: "REV A",
      rawText: "REV 4",
      preliminaryText: "REY 4",
      outcomeRule: "title_block",
      category: "Title Block",
      authoritativeReread: true,
      valueBox: { x: 130, y: 240, width: 50, height: 12 },
    });
  });
});

describe("reference table requests", () => {
  const canvas = {
    toBlob: (done: (blob: Blob | null) => void) =>
      done(new Blob(["png"], { type: "image/png" })),
  } as unknown as HTMLCanvasElement;

  async function sentForm(request?: Parameters<typeof runReferencePoints>[2]) {
    const calls: FormData[] = [];
    const original = globalThis.fetch;
    globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
      calls.push(init?.body as FormData);
      return new Response(
        JSON.stringify({ found: false, tableCount: 0, table: null, unmatchedSymbols: [] }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }) as typeof fetch;
    try {
      await runReferencePoints(canvas, 2, request);
    } finally {
      globalThis.fetch = original;
    }
    return calls[0];
  }

  it("sends nothing new for the automatic pass", async () => {
    const form = await sentForm();
    expect(form.get("display_scale")).toBe("2");
    expect(form.has("region")).toBe(false);
    expect(form.has("table_kind")).toBe(false);
    expect(form.has("candidate_id")).toBe(false);
  });

  it("sends a drawn region in annotation coordinates with its kind", async () => {
    const form = await sentForm({
      region: { x: 10, y: 20, width: 300, height: 120 },
      tableKind: "dimension_table",
    });
    expect(JSON.parse(String(form.get("region")))).toEqual({
      x: 10,
      y: 20,
      width: 300,
      height: 120,
    });
    expect(form.get("table_kind")).toBe("dimension_table");
  });

  it("sends a picked candidate", async () => {
    const form = await sentForm({ candidateId: "T3" });
    expect(form.get("candidate_id")).toBe("T3");
  });
});
