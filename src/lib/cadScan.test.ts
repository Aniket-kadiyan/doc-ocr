import { describe, expect, it, vi } from "vitest";
import {
  CAD_TILE_PIXELS,
  boxesInTile,
  cadDrawingBox,
  cadFitsOnePage,
  cadFrameFor,
  cadPageBox,
  cadScanTiles,
  mergedScanResults,
  runCadScan,
  tileResultOnPage,
} from "@/lib/cadScan";
import type { SegmentRegion } from "@/lib/paddleOcrClient";
import type { RunScanJobOptions, ScanJobResult } from "@/lib/scanJobClient";

const region = (text: string, x: number, y: number): SegmentRegion => ({
  text,
  confidence: 0.99,
  orientation: "horizontal",
  rotation: 0,
  needsReview: false,
  recognized: true,
  valueBox: { x, y, width: 40, height: 20 },
  orientedBox: { x, y, width: 40, height: 20, rotation: 0 },
});

const result = (regions: SegmentRegion[], detected = regions.length): ScanJobResult => ({
  regions,
  detected,
  recognized: detected,
  eligible: detected,
  excluded: 0,
  reviewRequired: 0,
  unread: 0,
  skippedExisting: 0,
  reviewCandidates: [],
  otherCandidates: [],
  filterRuleCounts: { title_block: 1 },
});

describe("CAD virtual page", () => {
  it("renders an A3 part drawing's 3.5 mm dimension text about 30 px tall", () => {
    // EPT082062: a 2100 x 1485 unit sheet with 17.5 unit dimension text.
    const frame = cadFrameFor({ minX: 0, minY: 0, maxX: 2100, maxY: 1485 }, 17.5);
    expect(frame.scale).toBeCloseTo(30 / 17.5);
    expect([frame.width, frame.height]).toEqual([3600, 2546]);
    expect(cadFitsOnePage(frame)).toBe(true);
  });

  it("does not fit a factory site plan on one page", () => {
    const frame = cadFrameFor(
      { minX: 4935903, minY: 817595, maxX: 5348069, maxY: 1182245 },
      250
    );
    expect(frame.width).toBeGreaterThan(40_000);
    expect(cadFitsOnePage(frame)).toBe(false);
  });

  it("maps page pixels to drawing coordinates and back, with y flipped", () => {
    const frame = cadFrameFor({ minX: 100, minY: 50, maxX: 300, maxY: 150 }, 2);
    // Top-left page pixel is the drawing's top-left corner.
    expect(cadDrawingBox(frame, { x: 0, y: 0, width: 15, height: 15 })).toEqual({
      minX: 100,
      maxX: 101,
      maxY: 150,
      minY: 149,
    });
    const box = { x: 120, y: 300, width: 60, height: 45 };
    const back = cadPageBox(frame, cadDrawingBox(frame, box));
    expect(back.x).toBeCloseTo(box.x);
    expect(back.y).toBeCloseTo(box.y);
    expect(back.width).toBeCloseTo(box.width);
    expect(back.height).toBeCloseTo(box.height);
  });
});

describe("CAD scan tiles", () => {
  it("scans a small area as one tile", () => {
    const scope = { x: 10, y: 20, width: 900, height: 700 };
    expect(cadScanTiles(scope)).toEqual([{ rect: scope, core: scope }]);
  });

  it("covers a large area with overlapping tiles whose cores split it exactly", () => {
    const scope = { x: 100, y: 50, width: 5000, height: 3000 };
    const tiles = cadScanTiles(scope);
    expect(tiles.length).toBeGreaterThan(1);
    for (const { rect, core } of tiles) {
      expect(rect.width).toBeLessThanOrEqual(CAD_TILE_PIXELS);
      // Every tile stays inside the scope and contains its own core.
      expect(rect.x).toBeGreaterThanOrEqual(scope.x);
      expect(rect.x + rect.width).toBeLessThanOrEqual(scope.x + scope.width);
      expect(core.x).toBeGreaterThanOrEqual(rect.x);
      expect(core.x + core.width).toBeLessThanOrEqual(rect.x + rect.width);
      expect(core.y).toBeGreaterThanOrEqual(rect.y);
      expect(core.y + core.height).toBeLessThanOrEqual(rect.y + rect.height);
    }
    // Cores tile the scope: their areas add up to it and every probe point
    // falls in exactly one.
    const area = tiles.reduce((sum, { core }) => sum + core.width * core.height, 0);
    expect(area).toBeCloseTo(scope.width * scope.height);
    for (const [px, py] of [[100, 50], [2000, 1500], [3700, 1700], [5099, 3049]]) {
      const owners = tiles.filter(
        ({ core }) => px >= core.x && px < core.x + core.width && py >= core.y && py < core.y + core.height
      );
      expect(owners).toHaveLength(1);
    }
  });

  it("keeps a value read by two overlapping tiles exactly once", () => {
    const tiles = cadScanTiles({ x: 0, y: 0, width: 3000, height: 1000 });
    expect(tiles).toHaveLength(2);
    const [left, right] = tiles;
    // A value centred at page x = 1700, inside both tiles' renders.
    const onPage = { x: 1680, y: 400 };
    const fromLeft = tileResultOnPage(result([region("12.5", onPage.x - left.rect.x, onPage.y)]), left, 0);
    const fromRight = tileResultOnPage(result([region("12.5", onPage.x - right.rect.x, onPage.y)]), right, 1);
    const kept = mergedScanResults([fromLeft, fromRight]).regions;
    expect(kept).toHaveLength(1);
    expect(kept[0].valueBox).toEqual({ x: 1680, y: 400, width: 40, height: 20 });
    expect(kept[0].orientedBox).toMatchObject({ x: 1680, y: 400 });
  });

  it("keeps candidate ids unique when every tile's job numbers from Y0001", async () => {
    const tiles = cadScanTiles({ x: 0, y: 0, width: 3000, height: 1000 });
    const withId = (x: number) => ({ ...region("7", x, 100), candidateId: "Y0001" });
    const merged = mergedScanResults([
      tileResultOnPage(result([withId(100)]), tiles[0], 0),
      tileResultOnPage(result([withId(900)]), tiles[1], 1),
    ]);
    const ids = merged.regions.map((r) => r.candidateId);
    expect(ids).toHaveLength(2);
    expect(new Set(ids).size).toBe(2);
  });

  it("adds up the counts of every tile", () => {
    const merged = mergedScanResults([result([], 3), result([], 4)]);
    expect(merged.detected).toBe(7);
    expect(merged.filterRuleCounts).toEqual({ title_block: 2 });
  });

  it("passes a tile only the balloons that reach into it, in its own pixels", () => {
    const rect = { x: 1000, y: 500, width: 2048, height: 2048 };
    expect(
      boxesInTile(
        [
          { x: 990, y: 600, width: 30, height: 10 },
          { x: 100, y: 100, width: 30, height: 10 },
        ],
        rect
      )
    ).toEqual([{ x: -10, y: 100, width: 30, height: 10 }]);
  });
});

describe("runCadScan", () => {
  // A stand-in for the GPU render: the browser canvas is not needed here.
  const fakeCanvas = (width: number, height: number) =>
    ({ width: Math.round(width), height: Math.round(height) }) as HTMLCanvasElement;

  it("scans inked tiles only and returns their values in page pixels", async () => {
    const scope = { x: 0, y: 0, width: 3000, height: 1000 };
    const scanTile = vi.fn<(options: RunScanJobOptions) => Promise<ScanJobResult>>(
      async () => result([region("Ø12", 100, 200)])
    );
    const merged = await runCadScan({
      scope,
      // The right-hand tile is blank.
      render: (rect) => ({ canvas: fakeCanvas(rect.width, rect.height), hasInk: rect.x === 0 }),
      scanTile,
      existingValueBoxes: [{ x: 50, y: 60, width: 30, height: 10 }],
    });
    expect(scanTile).toHaveBeenCalledTimes(1);
    const [options] = scanTile.mock.calls[0];
    expect(options.scopeKind).toBe("section");
    expect(options.bbox).toEqual({ x: 0, y: 0, width: 2048, height: 1000 });
    expect(options.existingValueBoxes).toEqual([{ x: 50, y: 60, width: 30, height: 10 }]);
    expect(merged.regions.map((r) => [r.text, r.valueBox.x, r.valueBox.y])).toEqual([["Ø12", 100, 200]]);
  });

  it("stops before the next tile when a CAD scan is cancelled", async () => {
    const controller = new AbortController();
    const scanTile = vi.fn(async () => {
      controller.abort();
      return result([]);
    });
    await expect(runCadScan({
      scope: { x: 0, y: 0, width: 4000, height: 1000 },
      render: () => ({ canvas: fakeCanvas(2048, 1000), hasInk: true }),
      scanTile,
      signal: controller.signal,
    })).rejects.toMatchObject({ code: "SCAN_CANCELLED" });
    expect(scanTile).toHaveBeenCalledTimes(1);
  });

  it("asks to zoom in instead of starting an hour-long scan", async () => {
    const scanTile = vi.fn<(options: RunScanJobOptions) => Promise<ScanJobResult>>();
    await expect(
      runCadScan({
        scope: { x: 0, y: 0, width: 60_000, height: 50_000 },
        render: () => ({ canvas: fakeCanvas(1, 1), hasInk: true }),
        scanTile,
      })
    ).rejects.toThrow(/zoom in/);
    expect(scanTile).not.toHaveBeenCalled();
  });
});
