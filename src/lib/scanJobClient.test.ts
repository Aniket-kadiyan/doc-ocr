import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cancelScanJob,
  isScanJobCancelledError,
  runScanJob,
  ScanJobCancelledError,
} from "@/lib/scanJobClient";
import type { ScanProgress } from "@/types/scanJob";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("scan job cancellation", () => {
  it("posts to the encoded cancellation endpoint and maps its state", async () => {
    const fetchMock = vi.fn(async (
      _input: RequestInfo | URL, _init?: RequestInit
    ) => {
      void _input;
      void _init;
      return ({
      ok: true, status: 200,
      json: async () => ({
        job_id: "job/one",
        status: "cancelling",
        stage: "cancelling",
        message: "Stopping after the current OCR operation",
        percent: 72,
        completed: 3,
        total: 5,
        queue_position: 2,
        queue_depth: 4,
        jobs_ahead: 2,
        queue_wait_seconds: 18,
        estimated_queue_wait_seconds: 95,
        average_queue_wait_seconds: 41,
        average_scan_duration_seconds: 87,
        queue_wait_samples: 5,
        scan_duration_samples: 4,
        liveness: "cancelling",
        result: null,
      }),
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const progress = await cancelScanJob("job/one");

    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/\/ocr\/scan-jobs\/job%2Fone\/cancel$/),
      expect.objectContaining({
        method: "POST", cache: "no-store", headers: expect.any(Headers),
      })
    );
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(new Headers(init.headers).get("X-Request-ID")).toBeTruthy();
    expect(progress).toMatchObject({
      jobId: "job/one",
      status: "cancelling",
      stage: "cancelling",
      percent: 72,
      liveness: "cancelling",
      queuePosition: 2,
      queueDepth: 4,
      jobsAhead: 2,
      queueWaitSeconds: 18,
      estimatedQueueWaitSeconds: 95,
      averageQueueWaitSeconds: 41,
      averageScanDurationSeconds: 87,
      queueWaitSamples: 5,
      scanDurationSamples: 4,
    });
  });

  it("identifies the cancellation error used by the atomic UI path", () => {
    expect(isScanJobCancelledError(new ScanJobCancelledError())).toBe(true);
    expect(isScanJobCancelledError(new Error("ordinary failure"))).toBe(false);
  });
});

describe("scan overlay coordinates", () => {
  // The scan reads a 250dpi render while the viewer shows 1.5x, so the
  // backend measures everything in those larger pixels.
  const displayScale = 250 / 72 / 1.5;

  const canvas = {
    toBlob: (callback: (blob: Blob | null) => void) =>
      callback(new Blob(["x"], { type: "image/png" })),
  } as unknown as HTMLCanvasElement;

  const snapshot = (overlay: Record<string, unknown>) => ({
    job_id: "job-1",
    status: "succeeded",
    stage: "finalizing",
    message: "done",
    percent: 100,
    completed: 1,
    total: 1,
    liveness: "working",
    overlay,
    result: {
      coordinate_space: "page",
      regions: [],
      review_candidates: [],
    },
  });

  it("brings processing geometry back to viewer pixels", async () => {
    const overlay = {
      enabled: true,
      page_width: 2924,
      page_height: 2068,
      scope_kind: "page",
      table_masks: [{ x: 100, y: 200, width: 300, height: 400 }],
      hidden_masks: [{ x: 50, y: 60, width: 70, height: 80 }],
      panels: [
        { x: 0, y: 0, width: 954, height: 1268, id: "P1", state: "active" },
      ],
      overlaps: [{ x: 10, y: 20, width: 30, height: 40 }],
      candidates: [
        {
          id: "C1",
          bbox: { x: 1010, y: 136, width: 291, height: 61 },
          state: "eligible",
        },
      ],
    };
    const seen: ScanProgress[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => snapshot(overlay),
      }))
    );

    await runScanJob({
      sourceCanvas: canvas,
      bbox: { x: 0, y: 0, width: 1263, height: 893 },
      page: 1,
      scopeKind: "page",
      displayScale,
      onProgress: (progress) => seen.push(progress),
    });

    const mapped = seen.at(-1)?.overlay;
    expect(mapped).toBeTruthy();
    // The page it measured, stated in the same units as the geometry, is what
    // lets the viewer tell a section crop from the drawing.
    expect(mapped?.pageWidth).toBeCloseTo(2924 / displayScale, 6);
    expect(mapped?.pageHeight).toBeCloseTo(2068 / displayScale, 6);
    expect(mapped?.candidates[0].bbox.x).toBeCloseTo(1010 / displayScale, 6);
    expect(mapped?.candidates[0].bbox.width).toBeCloseTo(291 / displayScale, 6);
    expect(mapped?.panels[0].width).toBeCloseTo(954 / displayScale, 6);
    expect(mapped?.tableMasks[0].y).toBeCloseTo(200 / displayScale, 6);
    expect(mapped?.overlaps[0].height).toBeCloseTo(40 / displayScale, 6);
    expect(mapped?.hiddenMasks[0].x).toBeCloseTo(50 / displayScale, 6);
    // Panel identity survives the mapping.
    expect(mapped?.panels[0]).toMatchObject({ id: "P1", state: "active" });
  });

  it("submits the original PDF inside the queued scan job", async () => {
    const fetchMock = vi.fn(async (
      _input: RequestInfo | URL,
      _init?: RequestInit
    ) => {
      void _input;
      void _init;
      return {
        ok: true,
        status: 200,
        json: async () => snapshot({ enabled: false }),
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    await runScanJob({
      sourceCanvas: canvas,
      sourcePdf: new Blob(["%PDF-test"], { type: "application/pdf" }),
      pdfRenderScale: 250 / 72,
      bbox: { x: 0, y: 0, width: 1263, height: 893 },
      page: 1,
      scopeKind: "page",
      displayScale,
      hiddenValueBoxes: [{ x: 10, y: 20, width: 30, height: 40 }],
    });

    const request = fetchMock.mock.calls[0][1] as RequestInit;
    const submitted = request.body as FormData;
    expect(submitted).toBeInstanceOf(FormData);
    expect(submitted.get("source_pdf")).toBeInstanceOf(Blob);
    expect(submitted.get("pdf_render_scale")).toBe(String(250 / 72));
    expect(submitted.get("gdt")).toBe("true");
    expect(submitted.get("slanted")).toBe("true");
    // Hidden balloons travel in the scanned image's pixels, like the scope.
    expect(JSON.parse(String(submitted.get("hidden_value_boxes")))).toEqual([
      {
        x: 10 * displayScale,
        y: 20 * displayScale,
        width: 30 * displayScale,
        height: 40 * displayScale,
      },
    ]);
  });

  it("hands each new partial result over once while the scan runs", async () => {
    const region = {
      candidate_id: "Y0001",
      text: "1.25",
      bbox: { x: 347, y: 347, width: 69, height: 35 },
      confidence: 0.9,
    };
    const partial = {
      coordinate_space: "page",
      regions: [region],
      review_candidates: [],
      candidate_outcomes: [{ ...region, state: "eligible" }],
    };
    const running = { ...snapshot({ enabled: false }), status: "running" };
    const responses = [
      { ...running, partial_result: null },
      { ...running, partial_result: partial },
      { ...running, partial_result: partial },
      { ...snapshot({ enabled: false }), partial_result: partial },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => responses.shift(),
      }))
    );
    vi.stubGlobal("window", { setTimeout, location: { protocol: "http:" } });
    const partials: string[][] = [];

    await runScanJob({
      sourceCanvas: canvas,
      bbox: { x: 0, y: 0, width: 1263, height: 893 },
      page: 1,
      scopeKind: "page",
      displayScale,
      onPartialResult: (result) =>
        partials.push(result.regions.map((r) => r.text)),
    });

    expect(partials).toEqual([["1.25"]]);
  });

  it("normalizes impossible counts from a completed legacy scan job", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          ...snapshot({ enabled: false }),
          result: {
            coordinate_space: "page",
            regions: [],
            review_candidates: [],
            candidate_outcomes: [],
            detected_count: 2,
            recognized_count: 5,
            unread_count: -3,
            eligible_count: 0,
            excluded_count: 2,
            review_count: 0,
          },
        }),
      }))
    );

    const result = await runScanJob({
      sourceCanvas: canvas,
      bbox: { x: 0, y: 0, width: 1263, height: 893 },
      page: 1,
      scopeKind: "page",
      displayScale,
    });

    expect(result.detected).toBe(2);
    expect(result.recognized).toBe(2);
    expect(result.unread).toBe(0);
  });
});
