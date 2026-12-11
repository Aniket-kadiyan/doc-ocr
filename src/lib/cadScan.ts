/**
 * Scanning a CAD drawing with the same detector and readers as a PDF page.
 *
 * A CAD drawing has no pages, so it is given a virtual one: its content area
 * at a scale where its text is as legible as on a scanned PDF page. Balloons
 * are stored in that page's pixels, exactly like balloons on a PDF, and the
 * CAD viewer maps them onto the drawing.
 *
 * A part drawing fits on one virtual page and is scanned as a whole page. A
 * site plan does not (one factory layout would be 63,000 px wide), so the area
 * on screen is scanned tile by tile instead, each tile rendered from the
 * drawing and sent through the ordinary scan job.
 */
import type { BBox } from "@/types/annotation";
import type { SegmentRegion } from "@/lib/paddleOcrClient";
import { ScanJobCancelledError, type RunScanJobOptions, type ScanJobResult } from "@/lib/scanJobClient";
import type { ScanProgress } from "@/types/scanJob";

/** Drawing-coordinate box, as reported by the backend. */
export interface CadBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/**
 * The virtual page: page pixel (px, py) is drawing point
 * (originX + px / scale, originY - py / scale). Page y runs down, drawing y up.
 */
export interface CadFrame {
  originX: number;
  originY: number;
  /** Page pixels per drawing unit. */
  scale: number;
  width: number;
  height: number;
}

/**
 * Text height on the virtual page. Scans are tuned on PDF pages rendered at
 * 250 dpi, where 3.5 mm dimension text is about 34 px and 2.5 mm text 25 px.
 */
export const CAD_TEXT_PIXELS = 30;
/** Long side of the virtual page when the drawing reports no text. */
const UNTEXTED_PAGE_PIXELS = 4000;
/** Largest drawing scanned as one page: an A2 sheet at 250 dpi is ~5850 px. */
export const CAD_SINGLE_PAGE_PIXELS = 6000;
export const CAD_TILE_PIXELS = 2048;
/** Tiles overlap by more than a long callout is wide, so each is read whole. */
export const CAD_TILE_OVERLAP = 384;
/** More tiles than this means minutes per tile for an hour; zoom in instead. */
export const CAD_MAX_TILES = 60;

export function cadFrameFor(
  bounds: CadBounds,
  textHeight: number | null
): CadFrame {
  const width = Math.max(bounds.maxX - bounds.minX, 1e-9);
  const height = Math.max(bounds.maxY - bounds.minY, 1e-9);
  const scale =
    textHeight && textHeight > 0
      ? CAD_TEXT_PIXELS / textHeight
      : UNTEXTED_PAGE_PIXELS / Math.max(width, height);
  return {
    originX: bounds.minX,
    originY: bounds.maxY,
    scale,
    width: Math.ceil(width * scale),
    height: Math.ceil(height * scale),
  };
}

/** Drawing-coordinate box of a page-pixel box. */
export function cadDrawingBox(frame: CadFrame, box: BBox): CadBounds {
  return {
    minX: frame.originX + box.x / frame.scale,
    maxX: frame.originX + (box.x + box.width) / frame.scale,
    maxY: frame.originY - box.y / frame.scale,
    minY: frame.originY - (box.y + box.height) / frame.scale,
  };
}

/** Page-pixel box of a drawing-coordinate box. */
export function cadPageBox(frame: CadFrame, bounds: CadBounds): BBox {
  return {
    x: (bounds.minX - frame.originX) * frame.scale,
    y: (frame.originY - bounds.maxY) * frame.scale,
    width: (bounds.maxX - bounds.minX) * frame.scale,
    height: (bounds.maxY - bounds.minY) * frame.scale,
  };
}

/** Whether the whole drawing is scanned as one page. */
export function cadFitsOnePage(frame: CadFrame): boolean {
  return (
    frame.width <= CAD_SINGLE_PAGE_PIXELS &&
    frame.height <= CAD_SINGLE_PAGE_PIXELS
  );
}

export interface CadScanTile {
  /** Page pixels rendered for this tile. */
  rect: BBox;
  /**
   * Page pixels this tile answers for. Neighbouring cores meet without
   * overlapping, so a value read by two tiles is kept from exactly one.
   */
  core: BBox;
}

/** Tiles covering ``scope`` (page pixels), in reading order. */
export function cadScanTiles(scope: BBox): CadScanTile[] {
  const starts = (from: number, length: number) => {
    if (length <= CAD_TILE_PIXELS) return [from];
    const step = CAD_TILE_PIXELS - CAD_TILE_OVERLAP;
    const count = Math.ceil((length - CAD_TILE_OVERLAP) / step);
    return Array.from({ length: count }, (_, i) =>
      Math.min(from + i * step, from + length - CAD_TILE_PIXELS)
    );
  };
  const xs = starts(scope.x, scope.width);
  const ys = starts(scope.y, scope.height);
  const tileWidth = Math.min(CAD_TILE_PIXELS, scope.width);
  const tileHeight = Math.min(CAD_TILE_PIXELS, scope.height);
  // A core runs from halfway into the overlap with the previous tile to
  // halfway into the overlap with the next; the outer edges keep the scope's.
  const cores = (positions: number[], size: number, from: number, length: number) =>
    positions.map((start, i) => {
      const low = i === 0 ? from : (start + positions[i - 1] + size) / 2;
      const high =
        i === positions.length - 1
          ? from + length
          : (positions[i + 1] + start + size) / 2;
      return [low, high] as const;
    });
  const xCores = cores(xs, tileWidth, scope.x, scope.width);
  const yCores = cores(ys, tileHeight, scope.y, scope.height);
  return ys.flatMap((y, row) =>
    xs.map((x, column) => ({
      rect: { x, y, width: tileWidth, height: tileHeight },
      core: {
        x: xCores[column][0],
        y: yCores[row][0],
        width: xCores[column][1] - xCores[column][0],
        height: yCores[row][1] - yCores[row][0],
      },
    }))
  );
}

function shifted<T extends SegmentRegion>(region: T, dx: number, dy: number): T {
  return {
    ...region,
    valueBox: { ...region.valueBox, x: region.valueBox.x + dx, y: region.valueBox.y + dy },
    orientedBox: region.orientedBox
      ? { ...region.orientedBox, x: region.orientedBox.x + dx, y: region.orientedBox.y + dy }
      : undefined,
  };
}

function centredIn(region: SegmentRegion, core: BBox): boolean {
  const cx = region.valueBox.x + region.valueBox.width / 2;
  const cy = region.valueBox.y + region.valueBox.height / 2;
  return (
    cx >= core.x && cx < core.x + core.width && cy >= core.y && cy < core.y + core.height
  );
}

/**
 * A tile's scan result in page pixels, keeping only what the tile answers
 * for (values centred in its core). Every tile is its own scan job, and
 * every job numbers its candidates from Y0001, so their ids are prefixed
 * with the tile's number to stay unique across the drawing.
 */
export function tileResultOnPage(
  result: ScanJobResult,
  tile: CadScanTile,
  tileIndex: number
): ScanJobResult {
  const onPage = <T extends SegmentRegion>(regions: T[]) =>
    regions
      .map((region) => ({
        ...shifted(region, tile.rect.x, tile.rect.y),
        candidateId: region.candidateId && `T${tileIndex + 1}-${region.candidateId}`,
      }))
      .filter((region) => centredIn(region, tile.core));
  return {
    ...result,
    regions: onPage(result.regions),
    reviewCandidates: onPage(result.reviewCandidates),
    otherCandidates: onPage(result.otherCandidates),
  };
}

/** Scan results of several tiles as one. */
export function mergedScanResults(results: ScanJobResult[]): ScanJobResult {
  const filterRuleCounts: Record<string, number> = {};
  for (const result of results) {
    for (const [rule, count] of Object.entries(result.filterRuleCounts)) {
      filterRuleCounts[rule] = (filterRuleCounts[rule] ?? 0) + count;
    }
  }
  const sum = (key: "detected" | "recognized" | "eligible" | "excluded" | "reviewRequired" | "unread" | "skippedExisting") =>
    results.reduce((total, result) => total + result[key], 0);
  return {
    regions: results.flatMap((result) => result.regions),
    detected: sum("detected"),
    recognized: sum("recognized"),
    eligible: sum("eligible"),
    excluded: sum("excluded"),
    reviewRequired: sum("reviewRequired"),
    unread: sum("unread"),
    skippedExisting: sum("skippedExisting"),
    reviewCandidates: results.flatMap((result) => result.reviewCandidates),
    otherCandidates: results.flatMap((result) => result.otherCandidates),
    filterRuleCounts,
  };
}

/** Boxes (page pixels) that reach into ``rect``, in the rect's own pixels. */
export function boxesInTile(boxes: BBox[], rect: BBox): BBox[] {
  return boxes
    .filter(
      (box) =>
        box.x < rect.x + rect.width &&
        box.x + box.width > rect.x &&
        box.y < rect.y + rect.height &&
        box.y + box.height > rect.y
    )
    .map((box) => ({ ...box, x: box.x - rect.x, y: box.y - rect.y }));
}

export interface RunCadScanOptions {
  /** Page pixels to scan. */
  scope: BBox;
  /** Renders page pixels of the drawing, black on white. */
  render: (rect: BBox) => { canvas: HTMLCanvasElement; hasInk: boolean };
  /** One ordinary scan job (``runAutoBalloonScan``). */
  scanTile: (options: RunScanJobOptions) => Promise<ScanJobResult>;
  existingValueBoxes?: BBox[];
  hiddenValueBoxes?: BBox[];
  onProgress?: (progress: ScanProgress) => void;
  timing?: RunScanJobOptions["timing"];
  signal?: AbortSignal;
}

/**
 * Scan an area too large for one page, tile by tile, and return everything
 * read in page pixels as one result. Blank tiles are skipped. Tiles are
 * scanned as sections: a tile is not a sheet, so the whole-page filters
 * (border, title block) do not apply to it.
 */
export async function runCadScan({
  scope,
  render,
  scanTile,
  existingValueBoxes = [],
  hiddenValueBoxes = [],
  onProgress,
  timing,
  signal,
}: RunCadScanOptions): Promise<ScanJobResult> {
  const tiles = cadScanTiles(scope);
  if (tiles.length > CAD_MAX_TILES) {
    throw new Error(
      `This view would be scanned in ${tiles.length} parts; zoom in until it needs ` +
        `${CAD_MAX_TILES} or fewer, then scan again.`
    );
  }
  const done: ScanJobResult[] = [];
  for (const [index, tile] of tiles.entries()) {
    if (signal?.aborted) throw new ScanJobCancelledError();
    timing?.step("render");
    const { canvas, hasInk } = render(tile.rect);
    if (!hasInk) continue;
    const label = `Part ${index + 1} of ${tiles.length}`;
    const result = await scanTile({
      sourceCanvas: canvas,
      // In page pixels, like the boxes below; displayScale maps them onto
      // the rendered canvas, which is rounded to whole pixels.
      bbox: { x: 0, y: 0, width: tile.rect.width, height: tile.rect.height },
      page: 1,
      scopeKind: "section",
      displayScale: tile.rect.width > 0 ? canvas.width / tile.rect.width : 1,
      existingValueBoxes: boxesInTile(existingValueBoxes, tile.rect),
      hiddenValueBoxes: boxesInTile(hiddenValueBoxes, tile.rect),
      onProgress: (progress) =>
        onProgress?.({
          ...progress,
          message: `${label} · ${progress.message}`,
          tileCurrent: index + 1,
          tileTotal: tiles.length,
        }),
      timing,
      signal,
    });
    if (signal?.aborted) throw new ScanJobCancelledError();
    done.push(tileResultOnPage(result, tile, index));
  }
  return mergedScanResults(done);
}
