"use client";

import dynamic from "next/dynamic";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  Stage,
  Layer,
  Group,
  Image as KonvaImage,
  Rect,
  Text,
  Transformer,
} from "react-konva";
import type Konva from "konva";
import { v4 as uuidv4 } from "uuid";
import { useAnnotationStore } from "@/store/annotationStore";
import type { CadViewerApi } from "@/components/CadViewer";
import { cadFitsOnePage, runCadScan, type CadFrame } from "@/lib/cadScan";
import { useDocumentMetadataStore } from "@/store/documentMetadataStore";
import { normalizeBBox } from "@/lib/canvasUtils";
import {
  abandonAutoBalloonScan,
  isScanJobCancelledError,
  preloadOcr,
  runAutoBalloonScan,
  runPageReferencePoints,
  runPageTitleFields,
  runOCR,
  stopAutoBalloonScan,
} from "@/lib/clientOcr";
import { filterNewScanRegions } from "@/lib/scanCandidates";
import { isNotAValue, withoutBlankBoxes } from "@/lib/scanCandidateLifecycle";
import type { ScanJobResult } from "@/lib/scanJobClient";
import {
  ignoreScanCandidate,
  mergeScanCandidates,
  normalizeReviewCandidateNumbers,
  restoreScanCandidate,
} from "@/lib/scanCandidateLifecycle";
import { BALLOON_OK_BOUNDARY_COLOR } from "@/lib/balloonStyle";
import {
  areAllValueBalloonsHidden,
  areAnyValueBalloonsVisible,
} from "@/lib/balloonVisibility";
import {
  runSectionScanQueue,
  type QueuedScanSection,
  type ScanRunOutcome,
  type SectionQueuePosition,
} from "@/lib/sectionScanQueue";
import {
  completedReferencePages,
  referenceScanNotices,
  referenceTablesAfterPageResult,
  runReferenceScanQueue,
} from "@/lib/referenceScanQueue";
import { normalizePageReferenceTables } from "@/lib/referenceValues";
import { annotationsFromRegions } from "@/lib/scanAnnotations";
import { titleFieldAnnotations } from "@/lib/labelRules";
import { useClientOcr } from "@/hooks/useClientOcr";
import {
  loadPdfDocument,
  renderPdfPage,
  loadImageFile,
  openableDrawing,
  PDF_RENDER_SCALE,
  displayRenderScale,
} from "@/lib/pdfLoader";
import { detectSourceFileKind, isCadViewerKind, isPdfKind } from "@/lib/sourceFile";
import {
  saveAnnotations,
  loadAnnotations,
  saveScanCandidates,
  loadScanCandidates,
  saveProject,
  saveProjectMetadata,
  saveProjectReferenceTables,
  saveProjectReferenceAnalyses,
  saveProjectBalloonStyle,
  saveProjectPageRotations,
  saveProjectCadFrame,
  getMostRecentProject,
  deleteProject,
} from "@/lib/db";
import {
  buildProjectBundle,
  normalizeLegacyAnnotations,
  parseProjectBundle,
  fileToDataUrl,
  dataUrlToFile,
  type ProjectSource,
} from "@/lib/project";
import { downloadFile } from "@/lib/export";
import { Balloon } from "@/components/Balloon";
import {
  ReferenceMarker,
  referenceTagSize,
} from "@/components/ReferenceMarker";
import { layoutReferenceTags } from "@/lib/referenceTagLayout";
import { ReferencePanel } from "@/components/ReferencePanel";
import {
  KIND_LABELS,
  ReferenceAnalysisPanel,
  type PendingReferenceRegion,
} from "@/components/ReferenceAnalysisPanel";
import {
  activeDimensionTable,
  correctCell,
  dismissCandidate,
  mergeReferenceAnalysis,
  normalizePageReferenceAnalyses,
  remapDetectionIds,
  replacePageAnalysis,
  selectPart,
  setActiveTable,
  setGeneralTolerance,
  setManualLink,
  transformedRegion,
  type PageReferenceAnalysis,
  type ReferenceReadKind,
} from "@/lib/referenceAnalysis";
import {
  allReferenceLinks,
  columnCellBoxes,
  foundLabelCandidates,
  letterDetectionsToJudge,
  linkDetections,
  referenceDetections,
  type ReferenceLink,
} from "@/lib/referenceLinks";
import { referenceColor } from "@/lib/referenceColors";
import { Toolbar } from "@/components/Toolbar";
import { Sidebar } from "@/components/Sidebar";
import { AnnotationPopup } from "@/components/AnnotationPopup";
import { ValueEditor } from "@/components/ValueEditor";
import { ScanProgressBanner } from "@/components/ScanProgressBanner";
import { useNotifications } from "@/components/NotificationProvider";
import { GdtOverlay } from "@/components/GdtOverlay";
import { GdtPanel } from "@/components/GdtPanel";
import {
  fetchGdtRegistry,
  recognizeGdtSymbols,
  scaleResult,
} from "@/lib/gdtClient";
import { framesForPage, overlayItems } from "@/lib/gdtSymbols";
import type { GdtPageResult, GdtRegistry } from "@/types/gdt";
import { ScanDebugOverlay } from "@/components/ScanDebugOverlay";
import { ScanReviewOverlay } from "@/components/ScanReviewOverlay";
import { SCAN_DEBUG_OVERLAY_ENABLED } from "@/lib/featureFlags";
import type { Annotation, BBox } from "@/types/annotation";
import {
  DOCUMENT_METADATA_FIELDS,
  normalizeDocumentMetadata,
  type DocumentMetadataField,
} from "@/types/documentMetadata";
import type { SegmentCandidateOutcome } from "@/lib/paddleOcrClient";
import type {
  ScanCompletionSummary,
  ScanDebugOverlay as ScanDebugOverlayModel,
  ScanProgress,
  ScanScopeKind,
} from "@/types/scanJob";
import type {
  InspectorTableKind,
  PageReferenceTable,
  ReferencePointsResult,
  ReferenceReadRequest,
} from "@/types/referencePoint";
import type { ScanCandidate } from "@/types/scanCandidate";
import type { PDFDocumentProxy } from "pdfjs-dist";
import { useBalloonStyle } from "@/components/BalloonStyleProvider";
import { DEFAULT_BALLOON_STYLE_SELECTION } from "@/types/balloonStyle";
import {
  nextClockwiseRotation,
  normalizePageRotations,
  pageRotationFor,
} from "@/lib/pageRotation";
import type { PageRotation, PageRotations } from "@/types/pageRotation";

/**
 * Scale the page is re-rendered at for scanning, independent of the viewer's
 * display scale. The display scale is chosen for a screen; OCR wants pixels.
 * Measured on the benchmark drawings, reading the displayed canvas rather than
 * a 250dpi render costs a match or two per sheet (47630 16/19 -> 15/19,
 * BS1801006.020 11/12 -> 10/12) and loses slanted callouts outright: "0.5x45°"
 * came back as "6". Coordinates map back through displayScale, which exists
 * for exactly this, so annotations still land in viewer space.
 *
 * 250dpi specifically: it is what the accuracy fixtures render at and it
 * measured best of the scales tried. 216dpi was uneven — better on two
 * drawings, worse on 56103-0182B (14/24 -> 12/24).
 */
const OCR_RENDER_SCALE = 250 / 72;

/**
 * Resolution the page is re-rendered at to look for reference points, and the
 * pixel budget that caps it.
 *
 * Far above {@link OCR_RENDER_SCALE} on purpose. A point name is printed at
 * the sheet's note size — a tenth the height of a dimension callout — and
 * recall on the benchmark drawing went from 10 of 17 markers at 576dpi to 16
 * of 17 at 720dpi, with no false positives at either. The budget is what
 * keeps a large sheet from asking the browser for a canvas it will refuse;
 * an E-size sheet comes back at a lower resolution rather than not at all.
 */
const REFERENCE_RENDER_SCALE = 10;
// Finer than the displayed canvas, coarser than the reference-point pass: a
// GD&T glyph is larger than a point name, and the whole page is read rather
// than matched against a handful of templates.
const GDT_RENDER_SCALE = 4;
const REFERENCE_MAX_PIXELS = 48_000_000;

const MIN_BOX = 8;
const DRAWING_BACKGROUND_NAME = "drawing-background";

interface AutoBalloonRunOptions {
  manageProcessing?: boolean;
  sectionPosition?: SectionQueuePosition;
}

const waitForBrowserPaint = () =>
  new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));

const legacyMigrationWarning = (orphanLabelCount: number) =>
  orphanLabelCount > 0
    ? `${orphanLabelCount} legacy label${
        orphanLabelCount === 1 ? "" : "s"
      } had no associated value and ${
        orphanLabelCount === 1 ? "was" : "were"
      } not imported.`
    : null;

/**
 * Title-block fields for the configured keywords, as annotations.
 *
 * Read from the WHOLE page, not the scan's scope: the title block sits at a
 * fixed spot on the sheet, so which fields turn up must not depend on the
 * section scanned. Shared by the scan and the vector text-layer routes.
 */
async function readTitleFieldAnnotations(
  pageCanvas: HTMLCanvasElement,
  page: number,
  createdAt: number,
  sourcePdf?: Blob
): Promise<Annotation[]> {
  try {
    // The source canvas is in annotation pixels, PDF_RENDER_SCALE per point.
    const fields = await runPageTitleFields(
      pageCanvas,
      sourcePdf
        ? { pdf: sourcePdf, page, renderScale: PDF_RENDER_SCALE }
        : undefined
    );
    return titleFieldAnnotations(
      fields,
      useAnnotationStore.getState().annotations,
      page,
      createdAt,
      uuidv4
    );
  } catch {
    // The balloons are the point of the scan; a failed title-block read must
    // not throw them away. The export still lists every configured keyword,
    // with an empty value to fill in by hand, and the export warns about it.
    return [];
  }
}

// three.js and the DXF renderer are only downloaded once a CAD drawing opens.
const CadViewer = dynamic(
  () => import("@/components/CadViewer").then((m) => ({ default: m.CadViewer })),
  { ssr: false }
);

export function DrawingViewer() {
  const { error: ocrError } = useClientOcr();
  const {
    notifyError,
    notifyInfo,
    notifySuccess,
    notifyWarning,
  } = useNotifications();
  const {
    selection: balloonStyleSelection,
    setSelection: setBalloonStyleSelection,
  } = useBalloonStyle();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const loadProjectInputRef = useRef<HTMLInputElement>(null);
  const sourceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewerScrollRef = useRef<HTMLDivElement | null>(null);
  /** Original drawing bytes, kept so a saved project can embed them. */
  const sourceFileRef = useRef<ProjectSource | null>(null);
  // The ref feeds scans; this copy is what the toolbar shows.
  const [openFileName, setOpenFileName] = useState<string | null>(null);
  // A DWG/DXF drawing shown in the CAD viewer instead of as a page image.
  const [cadFile, setCadFile] = useState<File | null>(null);
  // Its virtual page as saved with the project (null until first opened).
  const [cadStoredFrame, setCadStoredFrame] = useState<CadFrame | null>(null);
  const cadApiRef = useRef<CadViewerApi | null>(null);
  // The same, as state, for what renders from it (exports).
  const [cadApi, setCadApi] = useState<CadViewerApi | null>(null);
  // Set while a drawing is being converted, stored and rendered.
  const [openingDrawing, setOpeningDrawing] = useState<{
    fileName: string;
    converting: boolean;
  } | null>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const projectIdRef = useRef("");

  const [konvaImage, setKonvaImage] = useState<
    HTMLImageElement | HTMLCanvasElement | null
  >(null);
  /** Guards the async display render against a page flip landing after it. */
  const renderSeqRef = useRef(0);
  const renderedRasterPageRef = useRef<{
    file: File;
    page: number;
    rotation: PageRotation;
  } | null>(null);
  const [stageSize, setStageSize] = useState({ width: 800, height: 600 });
  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null);
  const [rasterFile, setRasterFile] = useState<File | null>(null);
  const [projectId, setProjectId] = useState(() => uuidv4());
  const [pageRotations, setPageRotations] = useState<PageRotations>({});
  const [isRotatingPage, setIsRotatingPage] = useState(false);
  const restoredRef = useRef(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedScanCandidateId, setSelectedScanCandidateId] = useState<
    string | null
  >(null);
  const [currentBox, setCurrentBox] = useState<BBox | null>(null);
  const [activeMetadataField, setActiveMetadataField] =
    useState<DocumentMetadataField | null>(null);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const [lastDebugDump, setLastDebugDump] = useState<string | null>(null);
  const [scanProgress, setScanProgress] = useState<ScanProgress | null>(null);
  const [scanOverlay, setScanOverlay] =
    useState<ScanDebugOverlayModel | null>(null);
  // The area the overlay is allowed to paint in: the selection for a section
  // scan, the whole drawing for a page scan. Kept beside the overlay so the
  // two are always cleared together.
  const [scanScope, setScanScope] = useState<BBox | null>(null);
  const [scanSummary, setScanSummary] =
    useState<ScanCompletionSummary | null>(null);

  useEffect(() => {
    if (!ocrError) return;

    notifyError(`OCR failed to load: ${ocrError}`, {
      id: "ocr-runtime-error",
      title: "OCR unavailable",
      durationMs: 0,
    });
  }, [notifyError, ocrError]);

  useEffect(() => {
    if (!selectionError) return;

    notifyError(selectionError, {
      id: "workspace-error",
      title: "Action could not be completed",
      action: scanOverlay
        ? {
            label: "Dismiss scan overlay",
            onClick: () => {
              setScanOverlay(null);
              setScanScope(null);
            },
          }
        : undefined,
    });
    setSelectionError(null);
  }, [notifyError, scanOverlay, selectionError]);

  useEffect(() => {
    if (!lastDebugDump) return;

    notifyInfo(`OCR debug: ${lastDebugDump}`, {
      id: "ocr-debug-output",
      title: "Diagnostic output",
    });
    setLastDebugDump(null);
  }, [lastDebugDump, notifyInfo]);
  const [scanCandidates, setScanCandidates] = useState<ScanCandidate[]>([]);
  const [reviewBalloonsVisible, setReviewBalloonsVisible] = useState(true);
  const scanCandidatesRef = useRef<ScanCandidate[]>([]);
  const candidateOrderRef = useRef(0);
  const [selectedScanSections, setSelectedScanSections] = useState<
    QueuedScanSection[]
  >([]);
  const [referenceTables, setReferenceTables] = useState<
    PageReferenceTable[]
  >([]);
  const referenceTablesRef = useRef<PageReferenceTable[]>([]);
  const [selectedReferenceSymbol, setSelectedReferenceSymbol] = useState<
    string | null
  >(null);
  const [findingReferencePoints, setFindingReferencePoints] = useState(false);
  // Model-backed reference analyses (server flag OCR_VLM_REFERENCE_ENABLED);
  // empty, and every control below hidden, while the server does not run it.
  const [referenceAnalyses, setReferenceAnalyses] = useState<
    PageReferenceAnalysis[]
  >([]);
  const referenceAnalysesRef = useRef<PageReferenceAnalysis[]>([]);
  const [focusedReferenceCandidateId, setFocusedReferenceCandidateId] =
    useState<string | null>(null);
  const [selectedReferenceLinkId, setSelectedReferenceLinkId] = useState<
    string | null
  >(null);
  const [isSelectingReferenceRegion, setIsSelectingReferenceRegion] =
    useState(false);
  const [pendingReferenceRegion, setPendingReferenceRegion] =
    useState<PendingReferenceRegion | null>(null);
  const pendingReferenceRectRef = useRef<Konva.Rect | null>(null);
  const pendingReferenceTransformerRef = useRef<Konva.Transformer | null>(null);
  // GD&T recognition is presentation-only: it never writes into the
  // annotation store, so it lives in component state beside the reference
  // table rather than in the project.
  const [gdtResult, setGdtResult] = useState<GdtPageResult | null>(null);
  const [gdtRegistry, setGdtRegistry] = useState<GdtRegistry | null>(null);
  const [gdtSelectedKey, setGdtSelectedKey] = useState<string | null>(null);
  const [findingGdtSymbols, setFindingGdtSymbols] = useState(false);
  const drawStartRef = useRef<{ x: number; y: number } | null>(null);
  const currentBoxRef = useRef<BBox | null>(null);

  const annotations = useAnnotationStore((s) => s.annotations);
  const setAnnotations = useAnnotationStore((s) => s.setAnnotations);
  const addAnnotations = useAnnotationStore((s) => s.addAnnotations);
  const updateAnnotation = useAnnotationStore((s) => s.updateAnnotation);
  const moveAnnotationToNumber = useAnnotationStore(
    (s) => s.moveAnnotationToNumber
  );
  const setAllBalloonVisibility = useAnnotationStore(
    (s) => s.setAllBalloonVisibility
  );
  const removeAnnotation = useAnnotationStore((s) => s.removeAnnotation);
  const setPending = useAnnotationStore((s) => s.setPending);
  const currentPage = useAnnotationStore((s) => s.currentPage);
  const setCurrentPage = useAnnotationStore((s) => s.setCurrentPage);
  const totalPages = useAnnotationStore((s) => s.totalPages);
  const setTotalPages = useAnnotationStore((s) => s.setTotalPages);
  const scale = useAnnotationStore((s) => s.scale);
  const setScale = useAnnotationStore((s) => s.setScale);
  const isDrawingValue = useAnnotationStore((s) => s.isDrawingValue);
  const setIsDrawingValue = useAnnotationStore((s) => s.setIsDrawingValue);
  const editingValueId = useAnnotationStore((s) => s.editingValueId);
  const setEditingValueId = useAnnotationStore((s) => s.setEditingValueId);
  const isSegmenting = useAnnotationStore((s) => s.isSegmenting);
  const setIsSegmenting = useAnnotationStore((s) => s.setIsSegmenting);
  const isProcessing = useAnnotationStore((s) => s.isProcessing);
  const setIsProcessing = useAnnotationStore((s) => s.setIsProcessing);
  const setProjectName = useAnnotationStore((s) => s.setProjectName);
  const projectName = useAnnotationStore((s) => s.projectName);
  const setStoreProjectId = useAnnotationStore((s) => s.setProjectId);
  const setPageCanvasProvider = useAnnotationStore(
    (s) => s.setPageCanvasProvider
  );
  const metadata = useDocumentMetadataStore((s) => s.metadata);
  const setDocumentMetadata = useDocumentMetadataStore((s) => s.setMetadata);
  const updateDocumentMetadataField = useDocumentMetadataStore(
    (s) => s.updateField
  );
  const resetDocumentMetadata = useDocumentMetadataStore(
    (s) => s.resetMetadata
  );
  const currentPageRotation = pageRotationFor(pageRotations, currentPage);

  const pageAnnotations = annotations.filter(
    (annotation) =>
      annotation.page === currentPage && annotation.kind !== "label"
  );
  const visiblePageAnnotations = pageAnnotations.filter(
    (annotation) => !annotation.hidden
  );
  const valueAnnotations = annotations.filter(
    (annotation) => annotation.kind !== "label"
  );
  const okBalloonsVisible = areAnyValueBalloonsVisible(annotations);
  const balloonsGloballyHidden = areAllValueBalloonsHidden(annotations);
  const pageScanCandidates = scanCandidates.filter(
    (candidate) =>
      candidate.page === currentPage && candidate.state !== "ignored"
  );
  const reviewCandidates = scanCandidates.filter(
    (candidate) => candidate.state === "review"
  );
  const pageReviewCandidates = pageScanCandidates.filter(
    (candidate) => candidate.state === "review"
  );
  const visiblePageScanCandidates = pageScanCandidates.filter(
    (candidate) =>
      candidate.state === "review"
        ? reviewBalloonsVisible
        : // Not a value: listed in the sidebar, drawn only when picked there.
          candidate.id === selectedScanCandidateId
  );
  const hasOkBalloons = valueAnnotations.length > 0;
  const hasReviewBalloons = reviewCandidates.length > 0;
  const balloonsVisible =
    okBalloonsVisible ||
    (hasReviewBalloons && reviewBalloonsVisible);
  const pageSelectedScanSections = selectedScanSections.filter(
    (section) => section.page === currentPage
  );
  const activeMetadataLabel = DOCUMENT_METADATA_FIELDS.find(
    ({ key }) => key === activeMetadataField
  )?.label;
  // Carried with their table position, because that is what fixes a point's
  // colour: the row keeps its hue whether or not its name was found.
  const referenceTable =
    referenceTables.find((table) => table.page === currentPage) ?? null;
  const pageReferenceAnalysis =
    referenceAnalyses.find((record) => record.page === currentPage) ?? null;
  const pageDimensionTable = activeDimensionTable(pageReferenceAnalysis);
  const pageReferenceDetections = pageReferenceAnalysis
    ? referenceDetections(annotations, scanCandidates, currentPage)
    : [];
  // Recomputed from the stored decisions on every render: a part change, a
  // corrected cell or a new detection re-links at once.
  const referenceLinkResult =
    pageReferenceAnalysis && pageDimensionTable
      ? linkDetections({
          table: pageDimensionTable,
          review: pageReferenceAnalysis.review,
          detections: pageReferenceDetections,
          letterEvidence: pageReferenceAnalysis.analysis.letterEvidence ?? [],
          tableRegions: pageReferenceAnalysis.analysis.candidates.map(
            (candidate) => candidate.bbox
          ),
          foundLabels: pageReferenceAnalysis.analysis.foundLabels ?? [],
        })
      : null;
  // The link picked in the panel, else the one for the box clicked on the
  // drawing: clicking a label shows its table cell.
  const clickedDetectionId = selectedScanCandidateId ?? selectedId;
  const selectedReferenceLink =
    referenceLinkResult?.links.find(
      (link) => link.id === selectedReferenceLinkId
    ) ??
    referenceLinkResult?.links.find(
      (link) => link.columnId && link.detectionId === clickedDetectionId
    ) ??
    null;
  // The selected link's whole column — every part's value — and every label
  // on the page that names the same column.
  const selectedColumnCells =
    selectedReferenceLink?.columnId && pageDimensionTable
      ? columnCellBoxes(pageDimensionTable, selectedReferenceLink.columnId)
      : [];
  const selectedColumnLabels = selectedReferenceLink?.columnId
    ? (referenceLinkResult?.links ?? []).filter(
        (link) =>
          link.columnId === selectedReferenceLink.columnId &&
          link.id !== selectedReferenceLink.id
      )
    : [];
  const showReferenceCandidates =
    pageReferenceAnalysis !== null &&
    (focusedReferenceCandidateId !== null ||
      isSelectingReferenceRegion ||
      !pageReferenceAnalysis.review.activeCandidateId ||
      !pageReferenceAnalysis.review.confirmed);
  const pageReferencePoints = referenceTable
    ? referenceTable.points.map((point, index) => ({ point, index }))
    : [];
  const selectedReferenceRow = pageReferencePoints
    .filter(({ point }) => point.symbol === selectedReferenceSymbol)
    .map(({ point, index }) => ({
      box: point.rowBox,
      color: referenceColor(index),
    }))[0];
  // Tags hold their screen size, so where they fit depends on the zoom: the
  // placement is recomputed with it rather than baked in once.
  const referenceTagPlacements = (() => {
    const anchors = pageReferencePoints.flatMap(({ point }) =>
      point.markers.map((marker, place) => ({
        id: `${point.symbol}-${place}`,
        glyph: marker.bbox,
      }))
    );
    if (anchors.length === 0) return new Map<string, { x: number; y: number }>();
    const axes = referenceTable?.points[0]?.coordinates ?? [];
    const size = referenceTagSize(axes);
    return layoutReferenceTags(anchors, {
      width: size.width / scale,
      height: size.height / scale,
      gap: 7 / scale,
      bounds: stageSize,
    });
  })();

  const replaceScanCandidates = useCallback(
    (next: ScanCandidate[]) => {
      const normalized = normalizeReviewCandidateNumbers(next);
      scanCandidatesRef.current = normalized;
      setScanCandidates(normalized);
    },
    []
  );

  const restoreScanCandidates = useCallback(
    (next: ScanCandidate[]) => {
      replaceScanCandidates(next);
      candidateOrderRef.current = next.reduce(
        (largest, candidate) => Math.max(largest, candidate.order + 1),
        0
      );
    },
    [replaceScanCandidates]
  );

  const replaceReferenceTables = useCallback(
    (next: readonly PageReferenceTable[]) => {
      const normalized = normalizePageReferenceTables(next);
      referenceTablesRef.current = normalized;
      setReferenceTables(normalized);
      return normalized;
    },
    []
  );

  const persistReferenceTables = useCallback(
    async (next: readonly PageReferenceTable[], targetProjectId: string) => {
      const normalized = replaceReferenceTables(next);
      await saveProjectReferenceTables(targetProjectId, normalized);
    },
    [replaceReferenceTables]
  );

  const replaceReferenceAnalyses = useCallback(
    (next: readonly PageReferenceAnalysis[]) => {
      const normalized = normalizePageReferenceAnalyses(next);
      referenceAnalysesRef.current = normalized;
      setReferenceAnalyses(normalized);
      return normalized;
    },
    []
  );

  const persistReferenceAnalyses = useCallback(
    async (next: readonly PageReferenceAnalysis[], targetProjectId: string) => {
      const normalized = replaceReferenceAnalyses(next);
      await saveProjectReferenceAnalyses(targetProjectId, normalized);
    },
    [replaceReferenceAnalyses]
  );

  /**
   * Put a page bitmap on the stage.
   *
   * The canvas goes to Konva as it is. Encoding it to a PNG data URL first
   * cost a multi-megabyte base64 round-trip on every page change, and at
   * display resolution it would be several times worse; Konva draws a canvas
   * as readily as an image. It also made the hand-off asynchronous, so the
   * bitmap and the stage size it belongs to were set a frame apart.
   */
  const renderCurrentPage = useCallback(
    async (
      doc: PDFDocumentProxy,
      page: number,
      rotation: PageRotation
    ) => {
      const seq = ++renderSeqRef.current;

      // Two renders of the same page, for two different jobs. The first is the
      // annotation coordinate space — every stored bbox is measured in it, and
      // it is what OCR and the scanners crop from — so its scale is fixed and
      // it goes up first, to get the sheet on screen. The second is only ever
      // looked at, so it is rendered as fine as this sheet's size allows and
      // swapped in behind it.
      const { canvas, width, height } = await renderPdfPage(
        doc,
        page,
        PDF_RENDER_SCALE,
        rotation
      );
      if (renderSeqRef.current !== seq) return;
      sourceCanvasRef.current = canvas;
      setStageSize({ width, height });
      setKonvaImage(canvas);

      const pdfPage = await doc.getPage(page);
      const unscaled = pdfPage.getViewport({
        scale: 1,
        rotation: (pdfPage.rotate + rotation) % 360,
      });
      const displayScale = displayRenderScale(unscaled.width, unscaled.height);
      if (displayScale <= PDF_RENDER_SCALE) return;
      try {
        const { canvas: display } = await renderPdfPage(
          doc,
          page,
          displayScale,
          rotation
        );
        if (renderSeqRef.current !== seq) return;
        setKonvaImage(display);
      } catch {
        // A canvas the browser refuses costs sharpness, not the drawing: the
        // coordinate-space render is already on screen and stays there.
      }
    },
    []
  );

  const renderCurrentImagePage = useCallback(
    async (file: File, page: number, rotation: PageRotation) => {
      const seq = ++renderSeqRef.current;
      const { canvas, width, height, totalPages } = await loadImageFile(
        file,
        page,
        rotation
      );
      if (renderSeqRef.current !== seq) return;
      sourceCanvasRef.current = canvas;
      renderedRasterPageRef.current = { file, page, rotation };
      setTotalPages(totalPages);
      setStageSize({ width, height });
      setKonvaImage(canvas);
    },
    [setTotalPages]
  );

  // Re-render only when the document or page changes — never on zoom. Zoom is a
  // pure display transform applied to the Stage below.
  useEffect(() => {
    if (!pdfDoc) return;
    void renderCurrentPage(pdfDoc, currentPage, currentPageRotation)
      .catch((reason) => {
        setSelectionError(
          reason instanceof Error
            ? reason.message
            : "Could not render the selected PDF page."
        );
      })
      .finally(() => setIsRotatingPage(false));
  }, [pdfDoc, currentPage, currentPageRotation, renderCurrentPage]);

  useEffect(() => {
    if (!rasterFile) return;
    const rendered = renderedRasterPageRef.current;
    if (
      rendered?.file === rasterFile &&
      rendered.page === currentPage &&
      rendered.rotation === currentPageRotation
    ) {
      setIsRotatingPage(false);
      return;
    }
    void renderCurrentImagePage(
      rasterFile,
      currentPage,
      currentPageRotation
    )
      .catch((reason) => {
        setSelectionError(
          reason instanceof Error
            ? reason.message
            : "Could not render the selected image page."
        );
      })
      .finally(() => setIsRotatingPage(false));
  }, [
    currentPage,
    currentPageRotation,
    rasterFile,
    renderCurrentImagePage,
  ]);

  useEffect(() => {
    // Overlay geometry belongs to one exact page/project and is never persisted.
    setScanOverlay(null);
    setScanScope(null);
  }, [currentPage, projectId]);

  useEffect(() => {
    // Candidate and reference data are restored/reset by each project load
    // path. Only transient selection state is cleared on an id change.
    setSelectedScanCandidateId(null);
    setSelectedScanSections([]);
    setSelectedReferenceSymbol(null);
  }, [projectId]);

  useEffect(() => {
    void preloadOcr();
  }, []);

  // A closed tab leaves its scan running on the backend, and the backend has
  // one scan worker, so other LAN users would queue behind a job nobody is
  // watching for as long as a whole page takes. Tell it on the way out.
  useEffect(() => {
    const jobId = scanProgress?.jobId;
    if (!jobId) return;
    const stop = () => abandonAutoBalloonScan(jobId);
    window.addEventListener("pagehide", stop);
    return () => window.removeEventListener("pagehide", stop);
  }, [scanProgress?.jobId]);

  useEffect(() => {
    if (annotations.length === 0) return;
    const t = setTimeout(() => {
      void saveAnnotations(projectId, annotations);
    }, 500);
    return () => clearTimeout(t);
  }, [annotations, projectId]);

  // Hand the Export menu a way to re-render any page. The ballooned PDF/PNG
  // exports draw balloons over the drawing, so they need the page bitmap
  // without owning the PDF document themselves.
  const renderPageCanvas = useCallback(
    async (page: number): Promise<HTMLCanvasElement | null> => {
      if (pdfDoc) {
        const { canvas } = await renderPdfPage(
          pdfDoc,
          page,
          PDF_RENDER_SCALE,
          pageRotationFor(pageRotations, page)
        );
        return canvas;
      }
      if (rasterFile) {
        const { canvas } = await loadImageFile(
          rasterFile,
          page,
          pageRotationFor(pageRotations, page)
        );
        return canvas;
      }
      return null;
    },
    [pageRotations, pdfDoc, rasterFile]
  );

  useEffect(() => {
    if (cadApi) {
      // Balloons on a CAD drawing are in its virtual page's pixels, so
      // exports draw them onto that page rendered from the drawing.
      const { frame } = cadApi;
      setPageCanvasProvider(async () => {
        if (!cadFitsOnePage(frame)) {
          throw new Error(
            "This CAD drawing is too large to export as one page. Plot the area you need to PDF from your CAD program instead."
          );
        }
        return cadApi.render({ x: 0, y: 0, width: frame.width, height: frame.height }).canvas;
      });
      return () => setPageCanvasProvider(null);
    }
    setPageCanvasProvider(konvaImage ? renderPageCanvas : null);
    return () => setPageCanvasProvider(null);
  }, [cadApi, konvaImage, renderPageCanvas, setPageCanvasProvider]);

  // Expose the current project id so Export can retrieve the original drawing
  // blob and create a durable backend checksheet snapshot.
  useEffect(() => {
    setStoreProjectId(projectId);
    projectIdRef.current = projectId;
  }, [projectId, setStoreProjectId]);

  // Visibility filters are workspace controls, not persisted project data.
  useEffect(() => {
    setReviewBalloonsVisible(true);
  }, [projectId]);

  useEffect(() => {
    void saveProjectBalloonStyle(projectId, balloonStyleSelection).catch(() => {
      // A fresh in-memory id may not have a project row yet. The subsequent
      // saveProject call writes the same selection.
    });
  }, [balloonStyleSelection, projectId]);

  // Render a drawing onto the stage. Shared by fresh uploads and project loads
  // so both paths render at the same scale and produce matching bbox coords.
  const loadSource = useCallback(
    async (file: File, rotations: PageRotations) => {
      const sourceKind = await detectSourceFileKind(file);
      if (isCadViewerKind(sourceKind)) {
        renderedRasterPageRef.current = null;
        setPdfDoc(null);
        setRasterFile(null);
        setKonvaImage(null);
        setTotalPages(1);
        setCurrentPage(1);
        setCadFile(file);
        return;
      }
      setCadFile(null);
      if (isPdfKind(sourceKind)) {
        const doc = await loadPdfDocument(file);
        renderedRasterPageRef.current = null;
        setRasterFile(null);
        setPdfDoc(doc);
        setTotalPages(doc.numPages);
        setCurrentPage(1);
        setScale(1);
        await renderCurrentPage(doc, 1, pageRotationFor(rotations, 1));
      } else {
        setPdfDoc(null);
        setCurrentPage(1);
        setScale(1);
        await renderCurrentImagePage(
          file,
          1,
          pageRotationFor(rotations, 1)
        );
        setRasterFile(file);
      }
    },
    [
      renderCurrentImagePage,
      renderCurrentPage,
      setCurrentPage,
      setScale,
      setTotalPages,
    ]
  );

  // On load, reopen the most recent project so its drawing and annotations come
  // back together (persisted in IndexedDB across reloads).
  const restoreLastProject = useCallback(async () => {
    const recent = await getMostRecentProject();
    if (!recent?.fileBlob) return;
    setOpeningDrawing({ fileName: recent.fileName, converting: false });
    const file = new File([recent.fileBlob], recent.fileName, {
      type: recent.mimeType ?? recent.fileBlob.type,
    });
    setBalloonStyleSelection(
      recent.balloonStyle ?? DEFAULT_BALLOON_STYLE_SELECTION
    );
    setProjectId(recent.id);
    setCadStoredFrame(recent.cadFrame ?? null);
    setProjectName(recent.name.replace(/\.[^.]+$/, ""));
    setDocumentMetadata(recent.metadata);
    const rotations = normalizePageRotations(recent.pageRotations);
    setPageRotations(rotations);
    setOpenFileName(recent.name);
    sourceFileRef.current = {
      fileName: recent.fileName,
      mimeType: file.type,
      fileType: recent.fileType,
      dataUrl: await fileToDataUrl(file),
    };
    await loadSource(file, rotations);
    const [storedAnnotations, storedCandidates] = await Promise.all([
      loadAnnotations(recent.id),
      loadScanCandidates(recent.id),
    ]);
    const migration = normalizeLegacyAnnotations(storedAnnotations);
    setAnnotations(migration.annotations);
    restoreScanCandidates(storedCandidates);
    replaceReferenceTables(recent.referenceTables ?? []);
    replaceReferenceAnalyses(recent.referenceAnalyses ?? []);
    await saveAnnotations(recent.id, migration.annotations);
    const warning = legacyMigrationWarning(migration.orphanLabelCount);
    if (warning) setSelectionError(warning);
  }, [
    loadSource,
    replaceReferenceAnalyses,
    replaceReferenceTables,
    restoreScanCandidates,
    setBalloonStyleSelection,
    setAnnotations,
    setDocumentMetadata,
    setProjectName,
  ]);

  useEffect(() => {
    if (restoredRef.current) return;
    restoredRef.current = true;
    void restoreLastProject().finally(() => setOpeningDrawing(null));
  }, [restoreLastProject]);

  const openDrawing = async (selected: File) => {
    // Detection fails for unsupported files; handleFile reports that itself.
    const kind = await detectSourceFileKind(selected).catch(() => null);
    setOpeningDrawing({
      fileName: selected.name,
      // DWG/DXF are converted inside the CAD viewer, which shows its own progress.
      converting: kind === "step",
    });
    try {
      await handleFile(selected);
    } finally {
      setOpeningDrawing(null);
    }
  };

  const handleFile = async (selected: File) => {
    const file = await openableDrawing(selected);
    const sourceKind = await detectSourceFileKind(file);
    // A new drawing is a new project — fresh id, no stale annotations.
    const id = uuidv4();
    setProjectId(id);
    setCadStoredFrame(null);
    setPageRotations({});
    setBalloonStyleSelection(DEFAULT_BALLOON_STYLE_SELECTION);
    setAnnotations([]);
    setSelectedId(null);
    replaceScanCandidates([]);
    candidateOrderRef.current = 0;
    setSelectedScanCandidateId(null);
    setSelectedScanSections([]);
    replaceReferenceTables([]);
    replaceReferenceAnalyses([]);
    setEditingValueId(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setActiveMetadataField(null);
    resetDocumentMetadata();
    setScanProgress(null);
    setScanOverlay(null);
    setScanScope(null);
    setScanSummary(null);
    setProjectName(file.name.replace(/\.[^.]+$/, ""));
    setOpenFileName(selected.name);
    const fileType = isPdfKind(sourceKind)
      ? "pdf"
      : isCadViewerKind(sourceKind)
        ? "cad"
        : "image";
    sourceFileRef.current = {
      fileName: file.name,
      mimeType: file.type,
      fileType,
      dataUrl: await fileToDataUrl(file),
    };
    await saveProject({
      id,
      name: selected.name,
      fileName: file.name,
      fileType,
      mimeType: file.type,
      fileBlob: file,
      metadata: normalizeDocumentMetadata(),
      referenceTables: [],
      balloonStyle: DEFAULT_BALLOON_STYLE_SELECTION,
      pageRotations: {},
      updatedAt: Date.now(),
    });
    await loadSource(file, {});
  };

  // Save the whole project — drawing + annotations + verification block — as one
  // portable `.docbox.json` the app can reload later.
  const handleSaveProject = () => {
    const source = sourceFileRef.current;
    if (!source || !source.dataUrl) {
      setSelectionError(
        "Can't save yet — reopen the drawing, then Save Project."
      );
      return;
    }
    const base = projectName.replace(/\s+/g, "_").toLowerCase() || "drawing";
    const json = buildProjectBundle({
      projectName,
      source,
      annotations,
      scanCandidates,
      metadata,
      referenceTables,
      referenceAnalyses,
      balloonStyle: balloonStyleSelection,
      pageRotations,
      savedAt: Date.now(),
    });
    downloadFile(json, `${base}.docbox.json`, "application/json");
  };

  // Close the current drawing: clear the canvas + annotations and forget the
  // project so it doesn't auto-restore on the next reload.
  const handleRemoveDrawing = async () => {
    const id = projectId;
    setKonvaImage(null);
    setCadFile(null);
    setCadStoredFrame(null);
    setPdfDoc(null);
    setRasterFile(null);
    renderedRasterPageRef.current = null;
    sourceCanvasRef.current = null;
    sourceFileRef.current = null;
    setOpenFileName(null);
    setPageRotations({});
    setAnnotations([]);
    setSelectedId(null);
    replaceScanCandidates([]);
    candidateOrderRef.current = 0;
    setSelectedScanCandidateId(null);
    setSelectedScanSections([]);
    replaceReferenceTables([]);
    replaceReferenceAnalyses([]);
    setEditingValueId(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setActiveMetadataField(null);
    resetDocumentMetadata();
    setPending(null);
    setSelectionError(null);
    setScanProgress(null);
    setScanSummary(null);
    setCurrentPage(1);
    setTotalPages(1);
    setProjectName("Untitled Drawing");
    setBalloonStyleSelection(DEFAULT_BALLOON_STYLE_SELECTION);
    setProjectId(uuidv4());
    await deleteProject(id);
  };

  const handleLoadProject = async (file: File) => {
    setSelectionError(null);
    setScanProgress(null);
    setScanSummary(null);
    setSelectedScanCandidateId(null);
    replaceScanCandidates([]);
    candidateOrderRef.current = 0;
    setSelectedScanSections([]);
    replaceReferenceTables([]);
    replaceReferenceAnalyses([]);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setActiveMetadataField(null);
    try {
      const bundle = parseProjectBundle(await file.text());
      const id = uuidv4();
      setBalloonStyleSelection(bundle.balloonStyle);
      setProjectId(id);
      setCadStoredFrame(null);
      sourceFileRef.current = bundle.source;
      setOpenFileName(bundle.source.fileName);
      setProjectName(bundle.projectName);
      setDocumentMetadata(bundle.metadata);
      setPageRotations(bundle.pageRotations);
      replaceReferenceTables(bundle.referenceTables);
      const srcFile = dataUrlToFile(
        bundle.source.dataUrl,
        bundle.source.fileName,
        bundle.source.mimeType
      );
      await loadSource(srcFile, bundle.pageRotations);
      setSelectedId(null);
      setEditingValueId(null);
      const migration = normalizeLegacyAnnotations(bundle.annotations);
      // Candidate ids are global Dexie primary keys. Fresh ids prevent
      // importing the same portable project twice from moving the first
      // project's candidate rows into the second one.
      const renamedCandidates = new Map<string, string>();
      const importedCandidates = bundle.scanCandidates.map((candidate) => {
        const next = `${id}:${uuidv4()}`;
        renamedCandidates.set(candidate.id, next);
        return { ...candidate, id: next };
      });
      const importedAnalyses = remapDetectionIds(
        bundle.referenceAnalysis?.pages ?? [],
        renamedCandidates
      );
      replaceReferenceAnalyses(importedAnalyses);
      setAnnotations(migration.annotations);
      restoreScanCandidates(importedCandidates);
      const warning = legacyMigrationWarning(migration.orphanLabelCount);
      if (warning) setSelectionError(warning);
      // Persist so the loaded project reopens on the next visit too.
      await saveProject({
        id,
        name: bundle.projectName,
        fileName: bundle.source.fileName,
        fileType: bundle.source.fileType,
        mimeType: bundle.source.mimeType,
        fileBlob: srcFile,
        metadata: bundle.metadata,
        referenceTables: bundle.referenceTables,
        referenceAnalyses: importedAnalyses,
        balloonStyle: bundle.balloonStyle,
        pageRotations: bundle.pageRotations,
        updatedAt: Date.now(),
      });
      await Promise.all([
        saveAnnotations(id, migration.annotations),
        saveScanCandidates(id, importedCandidates),
      ]);
    } catch (err) {
      setSelectionError(
        err instanceof Error ? err.message : "Could not open project file."
      );
    }
  };

  // Select an annotation and follow it to its page so it's actually on screen.
  const handleSelect = useCallback(
    (id: string | null) => {
      setSelectedScanCandidateId(null);
      setSelectedReferenceLinkId(null);
      if (!id) {
        setSelectedId(null);
        return;
      }
      const ann = annotations.find((a) => a.id === id);
      setSelectedId(ann?.hidden ? null : id);
      if (ann && ann.page !== currentPage) setCurrentPage(ann.page);
    },
    [annotations, currentPage, setCurrentPage]
  );

  // A click on the value rectangle opens the same editor as its sidebar row.
  const handleOpen = useCallback(
    (id: string) => {
      handleSelect(id);
      setEditingValueId(id);
    },
    [handleSelect, setEditingValueId]
  );

  // The CAD viewer has opened (or closed) its drawing. A project's virtual
  // page is fixed the first time, so its balloons never move afterwards.
  const handleCadReady = useCallback(
    (api: CadViewerApi | null) => {
      cadApiRef.current = api;
      setCadApi(api);
      if (!api || cadStoredFrame) return;
      setCadStoredFrame(api.frame);
      void saveProjectCadFrame(projectIdRef.current, api.frame).catch(() => {
        setSelectionError((current) =>
          current ?? "The CAD drawing's balloon positions could not be saved locally."
        );
      });
    },
    [cadStoredFrame]
  );

  // Clear the local selection with the deleted value so the remaining balloons
  // do not stay dimmed against an id that no longer exists.
  const handleDelete = useCallback(
    (id: string) => {
      removeAnnotation(id);
      void saveAnnotations(
        projectId,
        useAnnotationStore.getState().annotations
      );
      setSelectedId((current) => (current === id ? null : current));
      if (editingValueId === id) setEditingValueId(null);
    },
    [editingValueId, projectId, removeAnnotation, setEditingValueId]
  );

  const toggleAnnotationVisibility = useCallback(
    (id: string) => {
      const annotation = useAnnotationStore
        .getState()
        .annotations.find((candidate) => candidate.id === id);
      if (!annotation) return;

      const hidden = !annotation.hidden;
      updateAnnotation(id, { hidden });
      if (hidden) {
        setSelectedId((current) => (current === id ? null : current));
      }
      void saveAnnotations(
        projectId,
        useAnnotationStore.getState().annotations
      );
    },
    [projectId, updateAnnotation]
  );

  const handleMoveAnnotation = useCallback(
    (id: string, targetNumber: number) => {
      moveAnnotationToNumber(id, targetNumber);
      void saveAnnotations(
        projectId,
        useAnnotationStore.getState().annotations
      );
    },
    [moveAnnotationToNumber, projectId]
  );

  const handleMetadataChange = useCallback(
    (field: DocumentMetadataField, value: string) => {
      const next = {
        ...useDocumentMetadataStore.getState().metadata,
        [field]: value,
      };
      updateDocumentMetadataField(field, value);
      void saveProjectMetadata(projectId, next).catch(() => {
        setSelectionError("Could not save the document metadata locally.");
      });
    },
    [projectId, updateDocumentMetadataField]
  );

  const handleMetadataSelect = useCallback(
    (field: DocumentMetadataField) => {
      if (activeMetadataField === field) {
        setActiveMetadataField(null);
        return;
      }
      setSelectionError(null);
      setSelectedScanSections([]);
      setSelectedId(null);
      setSelectedScanCandidateId(null);
      setPending(null);
      setIsDrawingValue(false);
      setIsSegmenting(false);
      setActiveMetadataField(field);
    }, [activeMetadataField, setIsDrawingValue, setIsSegmenting, setPending]);

  const handleMetadataClear = useCallback(
    (field: DocumentMetadataField) => {
      if (activeMetadataField === field) setActiveMetadataField(null);
      handleMetadataChange(field, "");
    },
    [activeMetadataField, handleMetadataChange]
  );

  const finishMetadataBox = useCallback(
    async (bbox: BBox, field: DocumentMetadataField) => {
      if (bbox.width < MIN_BOX || bbox.height < MIN_BOX) return;
      const source = sourceCanvasRef.current;
      if (!source) {
        setActiveMetadataField(null);
        return;
      }

      setActiveMetadataField(null);
      setIsProcessing(true);
      setSelectionError(null);
      try {
        // Intentionally use the same single-value reader as Draw Value. This
        // fills metadata without creating an annotation or balloon.
        const ocrResult = await runOCR(source, bbox, 1);
        if (ocrResult.debugDumpDir) {
          setLastDebugDump(ocrResult.debugDumpDir);
        } else if (ocrResult.debugDumpSkipped) {
          setLastDebugDump(`skipped: ${ocrResult.debugDumpSkipped}`);
        }
        const detectedValue = ocrResult.text.trim().replace(/\s+/g, " ");
        if (!detectedValue) {
          setSelectionError(
            "No metadata text detected — select the field and draw a tighter box, or enter the value manually."
          );
          return;
        }
        handleMetadataChange(field, detectedValue);
      } catch (err) {
        setSelectionError(
          err instanceof Error ? err.message : "Metadata OCR failed unexpectedly"
        );
      } finally {
        setIsProcessing(false);
        setActiveMetadataField(null);
      }
    },
    [handleMetadataChange, setIsProcessing]
  );

  // Read one drawn value and open the value/tolerance confirmation popup.
  const finishBox = useCallback(
    async (bbox: BBox) => {
      if (bbox.width < MIN_BOX || bbox.height < MIN_BOX) return;
      const source = sourceCanvasRef.current;
      if (!source) {
        setIsDrawingValue(false);
        return;
      }

      setIsProcessing(true);
      setSelectionError(null);
      try {
        const ocrResult = await runOCR(source, bbox, 1, true);
        if (ocrResult.debugDumpDir) {
          setLastDebugDump(ocrResult.debugDumpDir);
        } else if (ocrResult.debugDumpSkipped) {
          setLastDebugDump(`skipped: ${ocrResult.debugDumpSkipped}`);
        }
        if (!ocrResult.text.trim()) {
          setSelectionError(
            "No text detected — type the value manually or draw a tighter box."
          );
        }
        setPending({
          bbox,
          page: currentPage,
          ocrResult,
        });
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "OCR failed unexpectedly";
        setSelectionError(message);
        setPending({
          bbox,
          page: currentPage,
          ocrResult: {
            text: "",
            confidence: 0,
            rotation: 0,
            orientation: "horizontal",
            words: [],
            engine: "paddleocr",
          },
        });
      } finally {
        setIsProcessing(false);
        setIsDrawingValue(false);
      }
    },
    [currentPage, setPending, setIsDrawingValue, setIsProcessing]
  );

  const runAutoBalloon = useCallback(
    async (
      bbox: BBox,
      scopeKind: ScanScopeKind,
      scanPage: number,
      options: AutoBalloonRunOptions = {}
    ): Promise<ScanRunOutcome> => {
      if (bbox.width < MIN_BOX || bbox.height < MIN_BOX) {
        setSelectionError("The selected scan section is too small.");
        return { status: "failed" };
      }
      // A CAD drawing that fits one page is rendered as that page and then
      // scanned exactly like an image; a larger one is scanned in tiles.
      const cadApi = cadFile ? cadApiRef.current : null;
      const cadTiled = cadApi !== null && !cadFitsOnePage(cadApi.frame);
      const source =
        cadApi && !cadTiled
          ? cadApi.render({
              x: 0,
              y: 0,
              width: cadApi.frame.width,
              height: cadApi.frame.height,
            }).canvas
          : sourceCanvasRef.current;
      if (!source && !cadTiled) {
        setSelectionError(
          cadFile
            ? "The CAD drawing is still opening. Scan again once it is shown."
            : "No drawing is available to scan."
        );
        return { status: "failed" };
      }

      // Scan a higher-resolution PDF render when available. Raster drawings
      // use their original pixels; a non-current TIFF page is decoded here.
      let scanCanvas = source;
      let scanScale = 1;
      if (pdfDoc) {
        try {
          const { canvas: hi } = await renderPdfPage(
            pdfDoc,
            scanPage,
            OCR_RENDER_SCALE,
            pageRotationFor(pageRotations, scanPage)
          );
          scanCanvas = hi;
          scanScale = OCR_RENDER_SCALE / PDF_RENDER_SCALE;
        } catch {
          scanCanvas = source;
          scanScale = 1;
        }
      } else if (rasterFile && scanPage !== currentPage) {
        scanCanvas = (
          await loadImageFile(
            rasterFile,
            scanPage,
            pageRotationFor(pageRotations, scanPage)
          )
        ).canvas;
      }

      const projectAtStart = projectIdRef.current;
      const scanRunId = uuidv4();
      const manageProcessing = options.manageProcessing ?? true;
      const sectionLabel = options.sectionPosition
        ? "Section " +
          options.sectionPosition.current +
          " of " +
          options.sectionPosition.total
        : "";
      if (manageProcessing) setIsProcessing(true);
      setSelectionError(null);
      setScanOverlay(null);
      setScanScope(bbox);
      setScanProgress({
        jobId: "",
        status: "queued",
        stage: "preparing",
        message: sectionLabel
          ? sectionLabel + " · Preparing selected area"
          : "Preparing selected area",
        percent: 0,
        completed: 0,
        total: 0,
        passCurrent: 0,
        passTotal: 0,
        tileCurrent: 0,
        tileTotal: 0,
        objectCurrent: 0,
        objectTotal: 0,
        batchCurrent: 0,
        batchTotal: 0,
        candidateCount: 0,
        operationLabel: sectionLabel,
        elapsedSeconds: 0,
        stepElapsedSeconds: 0,
        heartbeatAgeSeconds: 0,
        progressAgeSeconds: 0,
        estimatedRemainingSeconds: null,
        queuePosition: null,
        queueDepth: 0,
        jobsAhead: null,
        queueWaitSeconds: 0,
        estimatedQueueWaitSeconds: null,
        averageQueueWaitSeconds: null,
        averageScanDurationSeconds: null,
        queueWaitSamples: 0,
        scanDurationSamples: 0,
        liveness: "queued",
        overlay: null,
      });
      try {
        // Send the original PDF with the rendered page. The backend performs
        // its exact native-text pass first inside the same scan job and falls
        // back to raster OCR only when that layer is unusable. Keeping both
        // passes in one job preserves queue/ETA/cancellation semantics when
        // the enhanced PDF pass needs OCR for drawn GD&T or embedded images.
        const sourceFile = sourceFileRef.current;
        let sourcePdf: Blob | undefined;
        // Native PDF coordinates are not rotated by the backend. Once the
        // operator rotates a page, the rendered page is therefore the single
        // coordinate source of truth for this scan.
        if (
          sourceFile?.fileType === "pdf" &&
          pageRotationFor(pageRotations, scanPage) === 0
        ) {
          try {
            sourcePdf = await (await fetch(sourceFile.dataUrl)).blob();
          } catch {
            // The rendered page still provides a complete OCR fallback.
          }
        }
        // Values arrive batch by batch while the notes and GD&T passes still
        // run. Each batch becomes real balloons at once, through the same
        // filter as the final result; commits run one after another so a
        // later batch sees the balloons of the one before.
        let partialAdded = 0;
        // Balloons this scan placed early, which its GD&T frames may replace.
        const partialIds = new Set<string>();
        let partialCommits: Promise<void> = Promise.resolve();
        const commitPartial = (partial: ScanJobResult) => {
          partialCommits = partialCommits
            .then(async () => {
              if (projectIdRef.current !== projectAtStart) return;
              const accepted = filterNewScanRegions(
                partial.regions,
                useAnnotationStore.getState().annotations,
                scanPage,
                undefined,
                scopeKind
              ).accepted;
              if (accepted.length === 0) return;
              const placed = annotationsFromRegions(
                accepted,
                scanPage,
                Date.now()
              );
              addAnnotations(placed);
              for (const annotation of placed) partialIds.add(annotation.id);
              partialAdded += accepted.length;
              await saveAnnotations(
                projectAtStart,
                useAnnotationStore.getState().annotations
              );
            })
            // A failed early save is retried by the final commit, which
            // saves every balloon on the page.
            .catch(() => undefined);
        };
        const existingValueBoxes = useAnnotationStore
          .getState()
          .annotations.filter(
            (annotation) =>
              annotation.kind !== "label" && annotation.page === scanPage
          )
          .map((annotation) => annotation.bbox);
        const hiddenValueBoxes = useAnnotationStore
          .getState()
          .annotations.filter(
            (annotation) =>
              annotation.hidden &&
              annotation.kind !== "label" &&
              annotation.page === scanPage
          )
          .map((annotation) => annotation.bbox);
        const onProgress = (progress: ScanProgress) => {
          const displayedProgress = sectionLabel
            ? {
                ...progress,
                message: sectionLabel + " · " + progress.message,
                operationLabel: progress.operationLabel
                  ? sectionLabel + " · " + progress.operationLabel
                  : sectionLabel,
              }
            : progress;
          setScanProgress(displayedProgress);
          if (SCAN_DEBUG_OVERLAY_ENABLED && progress.overlay) {
            setScanOverlay(progress.overlay);
          }
        };
        const scanResult =
          cadTiled && cadApi
            ? await runCadScan({
                scope: bbox,
                render: cadApi.render,
                scanTile: runAutoBalloonScan,
                existingValueBoxes,
                hiddenValueBoxes,
                onPartialResult: commitPartial,
                onProgress,
              })
            : await runAutoBalloonScan({
                // Only a tiled CAD scan has no page canvas.
                sourceCanvas: scanCanvas as HTMLCanvasElement,
                sourcePdf,
                pdfRenderScale: PDF_RENDER_SCALE * scanScale,
                bbox,
                page: scanPage,
                scopeKind,
                displayScale: scanScale,
                existingValueBoxes,
                hiddenValueBoxes,
                onPartialResult: commitPartial,
                onProgress,
              });
        if (projectIdRef.current !== projectAtStart) {
          throw new Error(
            "The drawing changed while the scan was running. No balloons were added."
          );
        }

        await partialCommits;

        // Recheck against the live store immediately before the single batch
        // insertion so existing manual or edited balloons always win. Values
        // already committed from a partial result are skipped here as
        // existing balloons.
        const liveAnnotations = useAnnotationStore.getState().annotations;
        const filtered = filterNewScanRegions(
          scanResult.regions,
          liveAnnotations,
          scanPage,
          undefined,
          scopeKind,
          partialIds
        );
        const now = Date.now();
        const newAnnotations: Annotation[] = annotationsFromRegions(
          filtered.accepted,
          scanPage,
          now
        );
        // A frame that takes over the balloon of its own tolerance keeps that
        // balloon's id, number, method and tool; only the read changes.
        for (const { annotationId, region } of filtered.upgrades) {
          const [read] = annotationsFromRegions([region], scanPage, now);
          updateAnnotation(annotationId, {
            value: read.value,
            label: read.label,
            type: read.type,
            confidence: read.confidence,
            bbox: read.bbox,
            rotation: read.rotation,
            orientedBox: undefined,
            needsReview: read.needsReview,
            range: read.range,
            min: read.min,
            max: read.max,
          });
        }

        // Keep every unaccepted detector outcome outside the annotation store.
        // Review and filtered "Other" objects share one durable lifecycle;
        // geometry-equivalent rescans merge into an audit trail instead of
        // disappearing silently.
        const toScanCandidate = (
          candidate: SegmentCandidateOutcome
        ): ScanCandidate => ({
          id: [
            projectAtStart,
            scanPage,
            scanRunId,
            candidate.candidateId ?? uuidv4(),
          ].join(":"),
          sourceCandidateId: candidate.candidateId,
          page: scanPage,
          order: candidateOrderRef.current++,
          state: isNotAValue({
            text: candidate.text,
            confidence: candidate.confidence,
            rule: candidate.outcomeRule || candidate.pageFilterRule,
          })
            ? "other"
            : "review",
          text: candidate.text,
          rawText: candidate.rawText,
          preliminaryText: candidate.preliminaryText,
          confidence: candidate.confidence,
          recognized: candidate.recognized,
          reason:
            candidate.outcomeReason ||
            candidate.reviewReason ||
            candidate.pageFilterReason ||
            "Automatic scan did not accept this object.",
          rule: candidate.outcomeRule || candidate.pageFilterRule,
          type: candidate.type,
          category: candidate.category,
          subtype: candidate.subtype,
          label: candidate.label,
          orientation: candidate.orientation,
          rotation: candidate.rotation,
          recoveryAttempted: candidate.recoveryAttempted,
          authoritativeReread: candidate.authoritativeReread,
          valueBox: candidate.valueBox,
          orientedBox: candidate.orientedBox,
          createdAt: now,
          updatedAt: now,
        });
        const incomingCandidates = [
          ...scanResult.reviewCandidates.map(toScanCandidate),
          // Filtered detections are reviewed too: a real value can be among
          // them. Not so a box with nothing printed in it, or sure words.
          ...withoutBlankBoxes(
            scanResult.otherCandidates,
            (candidate) => candidate.outcomeRule || candidate.pageFilterRule
          ).map(toScanCandidate),
        ].sort(
          (left, right) =>
            left.valueBox.y - right.valueBox.y ||
            left.valueBox.x - right.valueBox.x
        );
        const acceptedAnnotations = [...liveAnnotations, ...newAnnotations];
        const mergedCandidates = mergeScanCandidates({
          existing: scanCandidatesRef.current,
          incoming: incomingCandidates,
          acceptedAnnotations,
        });
        const incomingCandidateIds = new Set(
          incomingCandidates.map((candidate) => candidate.id)
        );
        const addedCandidateCount = mergedCandidates.candidates.filter(
          (candidate) => incomingCandidateIds.has(candidate.id)
        ).length;
        const addedReviewCount = mergedCandidates.candidates.filter(
          (candidate) =>
            incomingCandidateIds.has(candidate.id) &&
            candidate.state === "review"
        ).length;

        // Title-block fields ("DWG NO.", "REV") are read from the WHOLE page,
        // not this scan's scope: the title block sits at a fixed spot on the
        // sheet, so which fields turn up must not depend on the section being
        // scanned. Fields already present are skipped, so running more than one
        // section — or re-scanning — never duplicates them.
        if (scopeKind === "page" && source) {
          newAnnotations.push(
            ...(await readTitleFieldAnnotations(
              source,
              scanPage,
              now,
              sourcePdf
            ))
          );
        }

        if (newAnnotations.length > 0 || filtered.upgrades.length > 0) {
          // Atomic per-section commit: save these balloons before the queue is
          // allowed to start its next section.
          addAnnotations(newAnnotations);
          await saveAnnotations(
            projectAtStart,
            useAnnotationStore.getState().annotations
          );
        }
        replaceScanCandidates(mergedCandidates.candidates);
        await saveScanCandidates(projectAtStart, mergedCandidates.candidates);
        setScanOverlay(null);
        setScanScope(null);
        const summary: ScanCompletionSummary = {
          scopeKind,
          added: partialAdded + newAnnotations.length,
          detected: scanResult.detected,
          recognized: scanResult.recognized,
          eligible: scanResult.eligible,
          // Other detections are counted under review, where they now go.
          excluded: 0,
          reviewRequired: addedReviewCount,
          unread: scanResult.unread,
          skippedExisting:
            scanResult.skippedExisting +
            Math.max(0, filtered.skippedExisting - partialAdded) +
            mergedCandidates.skippedAccepted,
          skippedDuplicates:
            filtered.skippedDuplicates +
            mergedCandidates.mergedDuplicates,
        };
        setScanSummary(summary);
        if (
          partialAdded + newAnnotations.length === 0 &&
          addedCandidateCount === 0
        ) {
          setSelectionError(
            scopeKind === "page"
              ? "No new accepted or unresolved detections were found."
              : "No values were detected in the selected section."
          );
        }
        return { status: "succeeded", summary };
      } catch (err) {
        if (isScanJobCancelledError(err)) {
          setScanOverlay(null);
          setScanScope(null);
          setSelectionError(
            options.sectionPosition
              ? sectionLabel +
                  " stopped. Earlier completed sections and values already read remain saved."
              : "Scan stopped. Values already read remain as balloons; no review candidates were added."
          );
          return { status: "cancelled" };
        } else {
          const message =
            err instanceof Error
              ? err.message
              : "Auto-balloon scan failed unexpectedly";
          setSelectionError(message);
          return { status: "failed" };
        }
      } finally {
        setScanProgress(null);
        if (manageProcessing) setIsProcessing(false);
        setIsSegmenting(false);
      }
    },
    [
      addAnnotations,
      updateAnnotation,
      replaceScanCandidates,
      setIsProcessing,
      setIsSegmenting,
      currentPage,
      pageRotations,
      pdfDoc,
      rasterFile,
      cadFile,
    ]
  );

  const stopActiveScan = useCallback(async () => {
    const active = scanProgress;
    if (
      !active?.jobId ||
      !["queued", "running"].includes(active.status)
    ) {
      return;
    }

    setScanProgress((current) =>
      current?.jobId === active.jobId
        ? {
            ...current,
            status: "cancelling",
            stage: "cancelling",
            message: "Stopping after the current OCR operation",
            operationLabel: "Cancellation requested",
            liveness: "cancelling",
          }
        : current
    );
    try {
      const updated = await stopAutoBalloonScan(active.jobId);
      setScanProgress((current) =>
        current?.jobId === active.jobId ? updated : current
      );
    } catch (err) {
      setSelectionError(
        err instanceof Error ? err.message : "Could not stop the active scan"
      );
    }
  }, [scanProgress]);

  const setOkBalloonVisibility = useCallback((visible: boolean) => {
    setSelectedId(null);
    setAllBalloonVisibility(visible);
    void saveAnnotations(
      projectId,
      useAnnotationStore.getState().annotations
    );
  }, [projectId, setAllBalloonVisibility]);

  const setReviewBalloonVisibility = useCallback(
    (visible: boolean) => {
      if (!visible) {
        const selected = scanCandidatesRef.current.find(
          (candidate) => candidate.id === selectedScanCandidateId
        );
        if (selected?.state === "review") {
          setSelectedScanCandidateId(null);
          setPending(null);
        }
      }
      setReviewBalloonsVisible(visible);
    },
    [selectedScanCandidateId, setPending]
  );

  const toggleBalloons = useCallback(() => {
    const nextVisible = !balloonsVisible;
    setOkBalloonVisibility(nextVisible);
    setReviewBalloonVisibility(nextVisible);
  }, [
    balloonsVisible,
    setOkBalloonVisibility,
    setReviewBalloonVisibility,
  ]);

  const applyCurrentPageRotation = useCallback(() => {
    if (!konvaImage || isRotatingPage) return;

    const nextRotation = nextClockwiseRotation(currentPageRotation);
    const nextRotations = { ...pageRotations };
    if (nextRotation === 0) {
      delete nextRotations[currentPage];
    } else {
      nextRotations[currentPage] = nextRotation;
    }

    // Stored geometry belongs to the exact page orientation in which it was
    // created. Do not transform old boxes: clear only this page and let the
    // user scan it again in the new working coordinate space.
    const nextAnnotations = useAnnotationStore
      .getState()
      .annotations.filter((annotation) => annotation.page !== currentPage);
    const nextCandidates = scanCandidatesRef.current.filter(
      (candidate) => candidate.page !== currentPage
    );
    const nextReferences = referenceTablesRef.current.filter(
      (table) => table.page !== currentPage
    );
    const nextAnalyses = referenceAnalysesRef.current.filter(
      (record) => record.page !== currentPage
    );

    setAnnotations(nextAnnotations);
    replaceScanCandidates(nextCandidates);
    replaceReferenceTables(nextReferences);
    replaceReferenceAnalyses(nextAnalyses);
    setSelectedId(null);
    setSelectedScanCandidateId(null);
    setSelectedReferenceSymbol(null);
    setSelectedScanSections([]);
    setActiveMetadataField(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setPending(null);
    drawStartRef.current = null;
    currentBoxRef.current = null;
    setCurrentBox(null);
    setScanOverlay(null);
    setScanScope(null);
    setScanSummary(null);
    if (gdtResult?.page === currentPage) {
      setGdtResult(null);
      setGdtSelectedKey(null);
    }

    setIsRotatingPage(true);
    setPageRotations(nextRotations);

    void Promise.all([
      saveAnnotations(projectId, nextAnnotations),
      saveScanCandidates(projectId, nextCandidates),
      saveProjectReferenceTables(projectId, nextReferences),
      saveProjectReferenceAnalyses(projectId, nextAnalyses),
      saveProjectPageRotations(projectId, nextRotations),
    ]).catch(() => {
      setSelectionError("The rotated page could not be saved locally.");
    });

    notifySuccess(`Page ${currentPage} rotated to ${nextRotation}°.`, {
      id: "page-rotation-complete",
      title: "Page rotated",
    });
  }, [
    currentPage,
    currentPageRotation,
    gdtResult?.page,
    isRotatingPage,
    konvaImage,
    notifySuccess,
    pageRotations,
    projectId,
    replaceReferenceAnalyses,
    replaceReferenceTables,
    replaceScanCandidates,
    setAnnotations,
    setIsDrawingValue,
    setIsSegmenting,
    setPending,
  ]);

  const requestCurrentPageRotation = useCallback(() => {
    if (!konvaImage || isProcessing || isRotatingPage) return;

    const hasPageResults =
      annotations.some((annotation) => annotation.page === currentPage) ||
      scanCandidates.some((candidate) => candidate.page === currentPage) ||
      referenceTables.some((table) => table.page === currentPage) ||
      gdtResult?.page === currentPage;

    if (!hasPageResults) {
      applyCurrentPageRotation();
      return;
    }

    notifyWarning(
      "Rotating changes this page's coordinate system. Accepted balloons, review candidates, references, and GD&T results on this page will be cleared. Other pages are unchanged.",
      {
        id: "page-rotation-confirmation",
        title: `Rotate page ${currentPage}?`,
        durationMs: null,
        action: {
          label: "Rotate and clear page results",
          onClick: applyCurrentPageRotation,
        },
      }
    );
  }, [
    annotations,
    applyCurrentPageRotation,
    currentPage,
    gdtResult?.page,
    isProcessing,
    isRotatingPage,
    konvaImage,
    notifyWarning,
    referenceTables,
    scanCandidates,
  ]);

  const renderReferencePage = useCallback(
    async (
      page: number
    ): Promise<{ canvas: HTMLCanvasElement; displayScale: number }> => {
      const displayedCanvas =
        page === currentPage ? sourceCanvasRef.current : null;

      if (pdfDoc) {
        const pdfPage = await pdfDoc.getPage(page);
        const rotation = pageRotationFor(pageRotations, page);
        const unscaled = pdfPage.getViewport({
          scale: 1,
          rotation: (pdfPage.rotate + rotation) % 360,
        });
        const pixelBudgetScale = Math.sqrt(
          REFERENCE_MAX_PIXELS / (unscaled.width * unscaled.height)
        );
        const renderScale = Math.min(
          REFERENCE_RENDER_SCALE,
          pixelBudgetScale
        );

        if (renderScale > PDF_RENDER_SCALE) {
          try {
            const rendered = await renderPdfPage(
              pdfDoc,
              page,
              renderScale,
              rotation
            );
            return {
              canvas: rendered.canvas,
              displayScale: renderScale / PDF_RENDER_SCALE,
            };
          } catch {
            // Fall through to the displayed or standard-resolution page.
          }
        }

        if (displayedCanvas) {
          return { canvas: displayedCanvas, displayScale: 1 };
        }
        const fallbackScale = Math.min(PDF_RENDER_SCALE, pixelBudgetScale);
        const rendered = await renderPdfPage(
          pdfDoc,
          page,
          fallbackScale,
          rotation
        );
        return {
          canvas: rendered.canvas,
          displayScale: fallbackScale / PDF_RENDER_SCALE,
        };
      }

      if (displayedCanvas) {
        return { canvas: displayedCanvas, displayScale: 1 };
      }
      if (rasterFile) {
        const rendered = await loadImageFile(
          rasterFile,
          page,
          pageRotationFor(pageRotations, page)
        );
        return { canvas: rendered.canvas, displayScale: 1 };
      }
      throw new Error("No drawing is available for reference detection.");
    },
    [currentPage, pageRotations, pdfDoc, rasterFile]
  );

  /**
   * Store one page's reference reading. An automatic read (after a scan)
   * replaces the page's coordinate table as before; a read the inspector
   * asked for — a drawn region or a picked candidate — only ever adds one,
   * so reading a dimension table never removes a coordinate table.
   */
  const applyReferenceResult = useCallback(
    async (
      page: number,
      result: ReferencePointsResult,
      kind: ReferenceReadKind,
      targetProjectId: string
    ) => {
      if (kind === "automatic" || (result.found && result.table)) {
        await persistReferenceTables(
          referenceTablesAfterPageResult(
            referenceTablesRef.current,
            page,
            result
          ),
          targetProjectId
        );
      }
      if (!result.analysis) return;
      // Labels the scan never boxed become review balloons, linked like any
      // other detection once the analysis below is stored.
      const onPage = (box: { page: number }) => box.page === page;
      const added = foundLabelCandidates({
        foundLabels: result.analysis.foundLabels ?? [],
        occupied: [
          ...useAnnotationStore.getState().annotations.filter(onPage).map((a) => a.bbox),
          ...scanCandidatesRef.current.filter(onPage).map((c) => c.valueBox),
        ],
        page,
        idPrefix: `${targetProjectId}:${page}:label:${Date.now()}`,
        firstOrder: candidateOrderRef.current,
        now: Date.now(),
      });
      if (added.length > 0) {
        candidateOrderRef.current += added.length;
        const next = [...scanCandidatesRef.current, ...added];
        replaceScanCandidates(next);
        await saveScanCandidates(targetProjectId, next);
      }
      const previous = referenceAnalysesRef.current.find(
        (record) => record.page === page
      );
      await persistReferenceAnalyses(
        replacePageAnalysis(
          referenceAnalysesRef.current,
          mergeReferenceAnalysis(previous, page, result.analysis, kind)
        ),
        targetProjectId
      );
    },
    [persistReferenceAnalyses, persistReferenceTables, replaceScanCandidates]
  );

  /** The page's letter-label detections as they stand now, for the server
   * to judge against the geometry around them. */
  const pageLetterDetections = useCallback(
    (page: number) =>
      letterDetectionsToJudge(
        referenceDetections(
          useAnnotationStore.getState().annotations,
          scanCandidatesRef.current,
          page
        )
      ),
    []
  );

  /** Read one region or candidate the inspector chose, on the current page. */
  const readReferenceTable = useCallback(
    async (request: ReferenceReadRequest, kind: ReferenceReadKind) => {
      const page = currentPage;
      const projectAtStart = projectIdRef.current;
      setFindingReferencePoints(true);
      try {
        const { canvas, displayScale } = await renderReferencePage(page);
        const result = await runPageReferencePoints(canvas, displayScale, {
          ...request,
          detections: pageLetterDetections(page),
        });
        if (projectIdRef.current !== projectAtStart) return;
        if (!result.analysis) {
          setSelectionError(
            "The OCR server is not running the model-backed reference pass (OCR_VLM_REFERENCE_ENABLED), so a table cannot be chosen by hand."
          );
          return;
        }
        await applyReferenceResult(page, result, kind, projectAtStart);
        setPendingReferenceRegion(null);
        setIsSelectingReferenceRegion(false);
      } catch (error) {
        setSelectionError(
          error instanceof Error
            ? `Reading the reference table failed: ${error.message}`
            : "Reading the reference table failed."
        );
      } finally {
        setFindingReferencePoints(false);
      }
    },
    [applyReferenceResult, currentPage, pageLetterDetections, renderReferencePage]
  );

  /** Apply an inspector decision to the current page's record and save it. */
  const updatePageAnalysis = useCallback(
    (change: (record: PageReferenceAnalysis) => PageReferenceAnalysis) => {
      const record = referenceAnalysesRef.current.find(
        (candidate) => candidate.page === currentPage
      );
      if (!record) return;
      void persistReferenceAnalyses(
        replacePageAnalysis(referenceAnalysesRef.current, change(record)),
        projectIdRef.current
      ).catch(() => {
        setSelectionError("The reference-table review could not be saved locally.");
      });
    },
    [currentPage, persistReferenceAnalyses]
  );

  /** Run reference detection after balloon results have already been saved. */
  const runAutomaticReferencePass = useCallback(
    async (pages: readonly number[]) => {
      if (pages.length === 0) return;

      const projectAtStart = projectIdRef.current;
      setSelectedReferenceSymbol(null);
      setFindingReferencePoints(true);
      try {
        const outcomes = await runReferenceScanQueue({
          pages,
          runPage: async (page) => {
            if (projectIdRef.current !== projectAtStart) {
              throw new Error("The drawing changed before reference detection.");
            }
            const { canvas, displayScale } = await renderReferencePage(page);
            const result = await runPageReferencePoints(canvas, displayScale, {
              detections: pageLetterDetections(page),
            });
            if (projectIdRef.current !== projectAtStart) {
              throw new Error("The drawing changed during reference detection.");
            }
            return result;
          },
          applyResult: async (page, result) => {
            if (projectIdRef.current !== projectAtStart) {
              throw new Error("The drawing changed before references were saved.");
            }
            await applyReferenceResult(page, result, "automatic", projectAtStart);
          },
        });

        if (projectIdRef.current !== projectAtStart) return;
        const notices = referenceScanNotices(outcomes);
        if (notices.length > 0) {
          setSelectionError((current) =>
            [...new Set([...(current ? [current] : []), ...notices])].join(" ")
          );
        }
      } finally {
        setFindingReferencePoints(false);
      }
    },
    [applyReferenceResult, pageLetterDetections, renderReferencePage]
  );

  const finishSegmentBox = useCallback(
    (bbox: BBox) => {
      if (bbox.width < MIN_BOX || bbox.height < MIN_BOX) return;
      setSelectedScanSections((current) => [
        ...current,
        { id: uuidv4(), bbox, page: currentPage },
      ]);
    },
    [currentPage]
  );

  const cancelSectionSelection = useCallback(() => {
    drawStartRef.current = null;
    currentBoxRef.current = null;
    setCurrentBox(null);
    setSelectedScanSections([]);
    setIsSegmenting(false);
  }, [setIsSegmenting]);

  const startSelectedSectionScan = useCallback(async () => {
    const sections = [...selectedScanSections];
    if (sections.length === 0) return;

    setSelectedScanSections([]);
    setActiveMetadataField(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setIsProcessing(true);
    try {
      const result = await runSectionScanQueue({
        sections,
        runSection: (section, position) =>
          runAutoBalloon(section.bbox, "section", section.page, {
            manageProcessing: false,
            sectionPosition: position,
          }),
        afterSection: async (_section, _position, aggregate) => {
          setScanSummary(aggregate);
          // Yield after the atomic insert/save so this section's balloons are
          // visibly painted before the next OCR job starts.
          await waitForBrowserPaint();
        },
      });
      if (result.completedSections > 0) {
        setScanSummary(result.summary);
        await runAutomaticReferencePass(
          completedReferencePages(sections, result.completedSections)
        );
      }
    } finally {
      setIsProcessing(false);
    }
  }, [
    runAutoBalloon,
    runAutomaticReferencePass,
    selectedScanSections,
    setIsDrawingValue,
    setIsProcessing,
    setIsSegmenting,
  ]);

  const scanWholePage = useCallback(async () => {
    const cadApi = cadFile ? cadApiRef.current : null;
    const source = sourceCanvasRef.current;
    if (!source && !cadApi) return;
    // A CAD drawing that fits one page is scanned whole, as a page; a larger
    // one (a site plan) is scanned where it is zoomed to on screen.
    const cadWhole = cadApi !== null && cadFitsOnePage(cadApi.frame);
    const scope = cadApi
      ? cadWhole
        ? { x: 0, y: 0, width: cadApi.frame.width, height: cadApi.frame.height }
        : cadApi.visibleRect()
      : { x: 0, y: 0, width: source!.width, height: source!.height };
    setSelectedScanSections([]);
    setSelectedReferenceSymbol(null);
    setActiveMetadataField(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setIsProcessing(true);
    try {
      const outcome = await runAutoBalloon(
        scope,
        cadApi && !cadWhole ? "section" : "page",
        currentPage,
        { manageProcessing: false }
      );
      // Reference points are read from a page canvas, which CAD has not.
      if (outcome.status === "succeeded" && !cadApi) {
        await runAutomaticReferencePass([currentPage]);
      }
    } finally {
      setIsProcessing(false);
    }
  }, [
    cadFile,
    currentPage,
    runAutoBalloon,
    runAutomaticReferencePass,
    setIsDrawingValue,
    setIsProcessing,
    setIsSegmenting,
  ]);

  const clearReferencePoints = useCallback(() => {
    const next = referenceTablesRef.current.filter(
      (table) => table.page !== currentPage
    );
    void persistReferenceTables(next, projectIdRef.current).catch(() => {
      setSelectionError((current) =>
        current ?? "Reference points could not be saved locally."
      );
    });
    setSelectedReferenceSymbol(null);
  }, [currentPage, persistReferenceTables]);

  /**
   * Find feature control frames and GD&T symbols on this page.
   *
   * Like the reference-point pass, and for the same reason, the sheet is
   * re-rendered finer than the displayed canvas before it is read. GD&T
   * modifiers are printed at note size — a circled Ⓜ is around 20px at a
   * typical frame height, with a 10px letter inside it — and below that the
   * recognizer correctly refuses to name them. Resolution is the cheapest
   * accuracy available here.
   *
   * These are not inspection values. They carry no tolerance of their own, no
   * balloon number and no measurement, they are not saved into the project
   * and not exported; they are shown for an operator to read and correct.
   */
  const findGdtSymbols = useCallback(async () => {
    const source = sourceCanvasRef.current;
    if (!source) return;

    setSelectionError(null);
    setSelectedScanSections([]);
    setActiveMetadataField(null);
    setIsDrawingValue(false);
    setIsSegmenting(false);
    setGdtSelectedKey(null);
    setFindingGdtSymbols(true);
    setIsProcessing(true);

    const projectAtStart = projectIdRef.current;
    const page = currentPage;
    try {
      let readCanvas = source;
      let readScale = 1;
      if (pdfDoc) {
        const base = await pdfDoc.getPage(page);
        const rotation = pageRotationFor(pageRotations, page);
        const unscaled = base.getViewport({
          scale: 1,
          rotation: (base.rotate + rotation) % 360,
        });
        const budget = Math.sqrt(
          REFERENCE_MAX_PIXELS / (unscaled.width * unscaled.height)
        );
        const renderScale = Math.min(GDT_RENDER_SCALE, budget);
        if (renderScale > PDF_RENDER_SCALE) {
          try {
            const { canvas } = await renderPdfPage(
              pdfDoc,
              page,
              renderScale,
              rotation
            );
            readCanvas = canvas;
            readScale = renderScale / PDF_RENDER_SCALE;
          } catch {
            readCanvas = source;
            readScale = 1;
          }
        }
      }

      const raw = await recognizeGdtSymbols(readCanvas, null, { page });
      if (projectIdRef.current !== projectAtStart) return;
      if (!raw) {
        setGdtResult(null);
        setSelectionError(
          "The OCR service could not be reached for GD&T recognition."
        );
        return;
      }

      // Boxes come back in the upscaled render's pixels; the overlay draws in
      // page coordinates.
      const result = scaleResult(raw, readScale);
      setGdtResult(result);
      void fetchGdtRegistry().then(setGdtRegistry);

      if (result.counts.frames === 0 && result.counts.symbols === 0) {
        setSelectionError(
          "No feature control frames or GD&T symbols were found on this page."
        );
      } else if (result.counts.ambiguous > 0) {
        setSelectionError(
          `${result.counts.ambiguous} detection${
            result.counts.ambiguous === 1 ? "" : "s"
          } need review — see the GD&T panel.`
        );
      }
    } catch (error) {
      setGdtResult(null);
      setSelectionError(
        error instanceof Error
          ? error.message
          : "GD&T recognition failed."
      );
    } finally {
      setFindingGdtSymbols(false);
      setIsProcessing(false);
    }
  }, [
    currentPage,
    pageRotations,
    pdfDoc,
    setIsDrawingValue,
    setIsProcessing,
    setIsSegmenting,
  ]);

  const openScanCandidate = useCallback(
    (candidate: ScanCandidate) => {
      setSelectionError(null);
      setSelectedId(null);
      setSelectedScanCandidateId(candidate.id);
      setSelectedReferenceLinkId(null);
      if (candidate.page !== currentPage) setCurrentPage(candidate.page);
      // A dimension label ("A±0.3") is reviewed with the table value it
      // stands for, not as a value the scan failed to read.
      const record =
        referenceAnalyses.find((item) => item.page === candidate.page) ?? null;
      const table = activeDimensionTable(record);
      const link =
        record && table
          ? linkDetections({
              table,
              review: record.review,
              detections: referenceDetections(
                annotations,
                scanCandidatesRef.current,
                candidate.page
              ),
              letterEvidence: record.analysis.letterEvidence ?? [],
              tableRegions: record.analysis.candidates.map((item) => item.bbox),
              foundLabels: record.analysis.foundLabels ?? [],
            }).links.find(
              (item) => item.detectionId === candidate.id && item.columnId
            )
          : undefined;
      setPending({
        bbox: candidate.valueBox,
        page: candidate.page,
        source: "scan_candidate",
        reviewCandidateId: candidate.id,
        reviewReason: link
          ? link.reason || "A dimension label: its value comes from the reference table."
          : candidate.reason || "Review this detected object.",
        ...(link
          ? {
              reference: {
                label: link.label,
                partNumber: link.partNumber,
                value: link.value,
                reason: link.reason,
              },
            }
          : {}),
        scanCandidateState:
          candidate.state === "review" ? "review" : "other",
        ocrResult: {
          text: candidate.text,
          confidence: candidate.confidence,
          rotation: candidate.rotation,
          orientation: candidate.orientation,
          words: [],
          engine: "paddleocr",
          agreement: undefined,
          needsReview: candidate.state === "review",
          valueBox: candidate.valueBox,
          // The scan already ran the labelling rules on this text.
          rule:
            candidate.label || candidate.category
              ? {
                  text: candidate.text,
                  category: candidate.category ?? "",
                  label: candidate.label ?? "",
                }
              : undefined,
        },
      });
    },
    [annotations, currentPage, referenceAnalyses, setCurrentPage, setPending]
  );

  const selectScanCandidate = useCallback(
    (candidateId: string) => {
      const candidate = scanCandidatesRef.current.find(
        (item) => item.id === candidateId
      );
      if (candidate && candidate.state !== "ignored") {
        openScanCandidate(candidate);
      }
    },
    [openScanCandidate]
  );

  const resolveScanCandidate = useCallback(
    (candidateId: string, action: "accepted" | "ignored") => {
      const resolved = scanCandidatesRef.current.find(
        (candidate) => candidate.id === candidateId
      );
      const next =
        action === "accepted"
          ? scanCandidatesRef.current.filter(
              (candidate) => candidate.id !== candidateId
            )
          : ignoreScanCandidate(scanCandidatesRef.current, candidateId);
      replaceScanCandidates(next);
      void saveScanCandidates(projectIdRef.current, next).catch(() => {
        setSelectionError("Could not save the candidate decision locally.");
      });
      setSelectedScanCandidateId((current) =>
        current === candidateId ? null : current
      );
      if (resolved?.page === currentPage) {
        setScanSummary((summary) =>
          summary
            ? {
                ...summary,
                reviewRequired:
                  resolved.state === "review"
                    ? Math.max(0, summary.reviewRequired - 1)
                    : summary.reviewRequired,
                added: summary.added + (action === "accepted" ? 1 : 0),
              }
            : null
        );
      }
    },
    [currentPage, replaceScanCandidates]
  );

  const handleRestoreScanCandidate = useCallback(
    (candidateId: string) => {
      const restored = scanCandidatesRef.current.find(
        (candidate) => candidate.id === candidateId
      );
      const next = restoreScanCandidate(
        scanCandidatesRef.current,
        candidateId
      );
      replaceScanCandidates(next);
      void saveScanCandidates(projectIdRef.current, next).catch(() => {
        setSelectionError("Could not restore the candidate locally.");
      });
      if (
        restored?.page === currentPage &&
        restored.restoreState === "review"
      ) {
        setScanSummary((summary) =>
          summary
            ? { ...summary, reviewRequired: summary.reviewRequired + 1 }
            : null
        );
      }
    },
    [currentPage, replaceScanCandidates]
  );

  const isCompletingDraw = useRef(false);

  const drawingActive =
    isDrawingValue ||
    isSegmenting ||
    activeMetadataField !== null ||
    (isSelectingReferenceRegion && pendingReferenceRegion === null);

  /** A small rendering of a drawn region, to confirm it before reading. */
  const regionPreview = useCallback((box: BBox): string | null => {
    const source = sourceCanvasRef.current;
    if (!source || box.width < 1 || box.height < 1) return null;
    const factor = Math.min(1, 480 / box.width, 320 / box.height);
    const preview = document.createElement("canvas");
    preview.width = Math.max(1, Math.round(box.width * factor));
    preview.height = Math.max(1, Math.round(box.height * factor));
    const context = preview.getContext("2d");
    if (!context) return null;
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, preview.width, preview.height);
    context.drawImage(
      source,
      box.x,
      box.y,
      box.width,
      box.height,
      0,
      0,
      preview.width,
      preview.height
    );
    try {
      return preview.toDataURL("image/png");
    } catch {
      return null;
    }
  }, []);

  const finishReferenceRegion = useCallback(
    (box: BBox) => {
      if (box.width < MIN_BOX || box.height < MIN_BOX) return;
      setPendingReferenceRegion({ bbox: box, previewUrl: regionPreview(box) });
    },
    [regionPreview]
  );

  /** The drawn rectangle after the inspector moved or resized it. */
  const updatePendingRegionFromNode = useCallback(
    (node: Konva.Rect) => {
      const box = transformedRegion(
        {
          x: node.x(),
          y: node.y(),
          width: node.width(),
          height: node.height(),
          scaleX: node.scaleX(),
          scaleY: node.scaleY(),
        },
        MIN_BOX
      );
      node.x(box.x);
      node.y(box.y);
      // The rectangle's size, not its scale, is what is stored and drawn.
      node.scaleX(1);
      node.scaleY(1);
      node.width(box.width);
      node.height(box.height);
      setPendingReferenceRegion({ bbox: box, previewUrl: regionPreview(box) });
    },
    [regionPreview]
  );

  useEffect(() => {
    const transformer = pendingReferenceTransformerRef.current;
    if (!transformer) return;
    const rect = pendingReferenceRectRef.current;
    transformer.nodes(rect && pendingReferenceRegion ? [rect] : []);
    transformer.getLayer()?.batchDraw();
  }, [pendingReferenceRegion]);

  /** Bring a box into view, zoomed to fit it with some margin. */
  const focusDrawingBox = useCallback(
    (box: BBox) => {
      const container = viewerScrollRef.current;
      if (!container || box.width <= 0 || box.height <= 0) return;
      // Enough of the drawing around a small label to see what it labels:
      // never closer than 200 %, never so far out that a table is a speck.
      const fit = Math.min(
        container.clientWidth / Math.max(box.width * 1.3, 320),
        container.clientHeight / Math.max(box.height * 1.3, 240)
      );
      const next = Math.max(0.5, Math.min(2, fit));
      setScale(next);
      requestAnimationFrame(() => {
        // The stage sits inside the container's 16px padding.
        container.scrollLeft =
          16 + (box.x + box.width / 2) * next - container.clientWidth / 2;
        container.scrollTop =
          16 + (box.y + box.height / 2) * next - container.clientHeight / 2;
      });
    },
    [setScale]
  );

  const handleMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const stage = e.target.getStage();
    if (!drawingActive) {
      if (
        e.target === stage ||
        e.target.name() === DRAWING_BACKGROUND_NAME
      ) {
        handleSelect(null);
      }
      return;
    }
    // Relative pointer position undoes the Stage zoom transform, so the box is
    // captured in base (unzoomed) canvas coords — the system bboxes are stored in.
    const pos = stage?.getRelativePointerPosition();
    if (!pos) return;
    drawStartRef.current = pos;
    const box = { x: pos.x, y: pos.y, width: 0, height: 0 };
    currentBoxRef.current = box;
    setCurrentBox(box);
  };

  const handleMouseMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (!drawStartRef.current || !drawingActive) return;
    const stage = e.target.getStage();
    const pos = stage?.getRelativePointerPosition();
    if (!pos) return;
    const box = normalizeBBox(drawStartRef.current, pos);
    currentBoxRef.current = box;
    setCurrentBox(box);
  };

  const completeDraw = useCallback(async () => {
    if (isCompletingDraw.current || !drawStartRef.current || !currentBoxRef.current) {
      return;
    }
    isCompletingDraw.current = true;
    const box = { ...currentBoxRef.current };
    const segmenting = isSegmenting;
    const drawingReferenceRegion =
      isSelectingReferenceRegion && pendingReferenceRegion === null;
    const drawingValue = isDrawingValue;
    const metadataField = activeMetadataField;
    drawStartRef.current = null;
    currentBoxRef.current = null;
    setCurrentBox(null);
    try {
      if (drawingReferenceRegion) {
        finishReferenceRegion(box);
      } else if (segmenting) {
        await finishSegmentBox(box);
      } else if (metadataField) {
        await finishMetadataBox(box, metadataField);
      } else if (drawingValue) {
        await finishBox(box);
      }
    } finally {
      isCompletingDraw.current = false;
    }
  }, [
    activeMetadataField,
    finishBox,
    finishMetadataBox,
    finishReferenceRegion,
    finishSegmentBox,
    isSegmenting,
    isDrawingValue,
    isSelectingReferenceRegion,
    pendingReferenceRegion,
  ]);

  useEffect(() => {
    if (!drawingActive) return;
    const onWindowMouseUp = () => {
      if (drawStartRef.current) void completeDraw();
    };
    window.addEventListener("mouseup", onWindowMouseUp);
    return () => window.removeEventListener("mouseup", onWindowMouseUp);
  }, [drawingActive, completeDraw]);

  return (
    <div className="flex h-screen flex-col bg-slate-100">
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.dwg,.dxf,.step,.stp,.png,.jpg,.jpeg,.tif,.tiff,.webp,application/pdf,image/vnd.dwg,image/vnd.dxf,application/dxf,model/step,image/png,image/jpeg,image/tiff,image/webp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            void openDrawing(f).catch((reason) => {
              setSelectionError(
                reason instanceof Error
                  ? reason.message
                  : "Could not open the selected drawing."
              );
            });
          }
          e.target.value = "";
        }}
      />

      <input
        ref={loadProjectInputRef}
        type="file"
        accept="application/json,.json,.docbox.json"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleLoadProject(f);
          e.target.value = "";
        }}
      />

      {(scanProgress || scanSummary) && (
        <ScanProgressBanner
          progress={scanProgress}
          summary={scanSummary}
          onStop={() => void stopActiveScan()}
        />
      )}
      {isDrawingValue && (
        <div className="flex items-center justify-center gap-3 bg-blue-600 px-4 py-2.5 text-center text-sm font-medium text-white">
          <span>
            ✏️ Drag a box around one value. OCR will read it and open the
            value/tolerance confirmation.
          </span>
          <button
            type="button"
            onClick={() => setIsDrawingValue(false)}
            className="rounded border border-white/60 px-2 py-0.5 font-medium text-white hover:bg-white/20"
          >
            Cancel
          </button>
        </div>
      )}
      {activeMetadataField && (
        <div className="flex items-center justify-center gap-3 bg-violet-600 px-4 py-2.5 text-center text-sm font-medium text-white">
          <span>
            Drag a box around the {activeMetadataLabel}. The detected text will
            fill the metadata field without creating a balloon.
          </span>
          <button
            type="button"
            onClick={() => setActiveMetadataField(null)}
            className="rounded border border-white/60 px-2 py-0.5 font-medium text-white hover:bg-white/20"
          >
            Cancel
          </button>
        </div>
      )}
      {isSegmenting && !isProcessing && (
        <div className="flex flex-wrap items-center justify-center gap-2 bg-emerald-600 px-4 py-2.5 text-center text-sm font-medium text-white">
          <span>
            Draw sections in scan order. {selectedScanSections.length} selected.
          </span>
          <button
            type="button"
            onClick={() => void startSelectedSectionScan()}
            disabled={selectedScanSections.length === 0}
            className="rounded bg-white px-2 py-0.5 font-semibold text-emerald-700 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Start Scan
          </button>
          <button
            type="button"
            onClick={() =>
              setSelectedScanSections((current) => current.slice(0, -1))
            }
            disabled={selectedScanSections.length === 0}
            className="rounded border border-white/60 px-2 py-0.5 font-medium text-white hover:bg-white/20 disabled:opacity-50"
          >
            Undo Last
          </button>
          <button
            type="button"
            onClick={() => setSelectedScanSections([])}
            disabled={selectedScanSections.length === 0}
            className="rounded border border-white/60 px-2 py-0.5 font-medium text-white hover:bg-white/20 disabled:opacity-50"
          >
            Clear
          </button>
          <button
            type="button"
            onClick={cancelSectionSelection}
            className="rounded border border-white/60 px-2 py-0.5 font-medium text-white hover:bg-white/20"
          >
            Cancel
          </button>
        </div>
      )}

      <Toolbar
        isSelectingScanArea={isSegmenting}
        isScanRunning={scanProgress !== null}
        hasProgressDetails={scanProgress !== null || scanSummary !== null}
        isDrawingValue={isDrawingValue}
        isProcessing={isProcessing || isRotatingPage}
        isRotatingPage={isRotatingPage}
        currentPage={currentPage}
        totalPages={totalPages}
        pageRotation={currentPageRotation}
        scale={scale}
        balloonsVisible={balloonsVisible}
        okBalloonsVisible={okBalloonsVisible}
        reviewBalloonsVisible={reviewBalloonsVisible}
        hasOkBalloons={hasOkBalloons}
        hasReviewBalloons={hasReviewBalloons}
        hasBalloons={hasOkBalloons || hasReviewBalloons}
        onSelectScanSection={() => {
          setSelectionError(null);
          setSelectedScanSections([]);
          setActiveMetadataField(null);
          setIsDrawingValue(false);
          setIsSegmenting(true);
        }}
        onScanWholePage={() => void scanWholePage()}
        findingReferencePoints={findingReferencePoints}
        onFindGdtSymbols={() => void findGdtSymbols()}
        findingGdtSymbols={findingGdtSymbols}
        onToggleDrawValue={() => {
          setSelectionError(null);
          setSelectedScanSections([]);
          setActiveMetadataField(null);
          setIsSegmenting(false);
          setIsDrawingValue(!isDrawingValue);
        }}
        onToggleBalloons={toggleBalloons}
        onSetOkBalloonsVisible={setOkBalloonVisibility}
        onSetReviewBalloonsVisible={setReviewBalloonVisibility}
        onZoomIn={() => setScale(Math.min(scale + 0.25, 4))}
        onZoomOut={() => setScale(Math.max(scale - 0.25, 0.5))}
        onPrevPage={() => setCurrentPage(Math.max(1, currentPage - 1))}
        onNextPage={() =>
          setCurrentPage(Math.min(totalPages, currentPage + 1))
        }
        onRotatePage={requestCurrentPageRotation}
        onUpload={() => fileInputRef.current?.click()}
        onSaveProject={handleSaveProject}
        onLoadProject={() => loadProjectInputRef.current?.click()}
        onRemoveDrawing={() => void handleRemoveDrawing()}
        canSaveProject={konvaImage !== null}
        isCadDrawingOpen={cadFile !== null}
        referenceTables={referenceTables}
        dimensionReferences={allReferenceLinks(
          referenceAnalyses,
          annotations,
          scanCandidates
        )}
        scanCandidates={scanCandidates}
        fileName={openFileName}
      />

      <div className="flex min-h-0 flex-1">
        <div className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
          {openingDrawing && (
            <div
              role="status"
              aria-live="polite"
              className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-slate-100 text-center"
            >
              <div className="h-8 w-8 animate-spin rounded-full border-[3px] border-[#dce5f2] border-t-[#3573c9]" />
              <p className="mt-4 text-sm font-medium text-slate-700">
                Opening {openingDrawing.fileName}…
              </p>
              {openingDrawing.converting && (
                <p className="mt-1 text-xs text-slate-500">
                  Converting the CAD drawing. Large drawings can take a minute.
                </p>
              )}
            </div>
          )}
          <div
            ref={viewerScrollRef}
            className="flex-1 overflow-auto p-4"
            onMouseDown={(event) => {
              if (event.target === event.currentTarget && !drawingActive) {
                handleSelect(null);
              }
            }}
          >
            {cadFile ? (
              <CadViewer
                file={cadFile}
                storedFrame={cadStoredFrame}
                annotations={visiblePageAnnotations}
                selectedId={selectedId}
                onReady={handleCadReady}
                onOpenAnnotation={handleOpen}
                onError={setSelectionError}
              />
            ) : !konvaImage ? (
              <div className="flex h-full min-h-[400px] flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-white text-slate-500">
                <p className="text-lg font-medium">No drawing loaded</p>
                <p className="mt-2 text-sm">
                  Open a PDF, CAD drawing, or image to start annotating dimensions.
                </p>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-4 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
                >
                  Open Drawing
                </button>
              </div>
            ) : (
              <div className="inline-block rounded-lg bg-white shadow-lg">
                <Stage
                  ref={stageRef}
                  width={stageSize.width * scale}
                  height={stageSize.height * scale}
                  scaleX={scale}
                  scaleY={scale}
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  style={{
                    cursor: drawingActive ? "crosshair" : "default",
                  }}
                >
                  <Layer>
                    <KonvaImage
                      name={DRAWING_BACKGROUND_NAME}
                      image={konvaImage}
                      width={stageSize.width}
                      height={stageSize.height}
                      listening={!drawingActive}
                    />

                    {balloonsGloballyHidden &&
                      pageAnnotations.map((ann) => {
                        const box = ann.orientedBox ?? ann.bbox;
                        const rotation = ann.orientedBox?.rotation ?? 0;
                        return (
                          <Rect
                            key={`whiteout-${ann.id}`}
                            x={box.x}
                            y={box.y}
                            width={box.width}
                            height={box.height}
                            rotation={rotation}
                            fill="#ffffff"
                            stroke="#ffffff"
                            strokeWidth={1 / scale}
                            listening={false}
                          />
                        );
                      })}

                    {!reviewBalloonsVisible &&
                      pageReviewCandidates.map((candidate) => {
                        const box =
                          candidate.orientedBox ?? candidate.valueBox;
                        const rotation =
                          candidate.orientedBox?.rotation ?? 0;
                        return (
                          <Rect
                            key={`whiteout-review-${candidate.id}`}
                            x={box.x}
                            y={box.y}
                            width={box.width}
                            height={box.height}
                            rotation={rotation}
                            fill="#ffffff"
                            stroke="#ffffff"
                            strokeWidth={1 / scale}
                            listening={false}
                          />
                        );
                      })}

                    {gdtResult && (
                      <GdtOverlay
                        frames={framesForPage(gdtResult, currentPage)}
                        items={overlayItems(gdtResult, currentPage)}
                        scale={scale}
                        selectedKey={gdtSelectedKey}
                        onSelect={(key) => setGdtSelectedKey(key)}
                      />
                    )}

                    {SCAN_DEBUG_OVERLAY_ENABLED && scanOverlay && (
                      <ScanDebugOverlay
                        overlay={scanOverlay}
                        scale={scale}
                        scope={scanScope ?? { x: 0, y: 0, ...stageSize }}
                        pageSize={stageSize}
                      />
                    )}

                    {visiblePageAnnotations.map((ann) => {
                      const highlighted = selectedId === ann.id;
                      const stroke = BALLOON_OK_BOUNDARY_COLOR;
                      const box = ann.orientedBox ?? ann.bbox;
                      const rotation = ann.orientedBox?.rotation ?? 0;
                      return (
                        <Rect
                          key={ann.id}
                          x={box.x}
                          y={box.y}
                          width={box.width}
                          height={box.height}
                          rotation={rotation}
                          stroke={stroke}
                          // Divide by zoom so stroke + dash keep a constant
                          // on-screen size while the Stage scales the geometry.
                          strokeWidth={(highlighted ? 3 : 2) / scale}
                          dash={[6 / scale, 4 / scale]}
                          // When something is selected, fade the other values.
                          opacity={
                            (selectedId && !highlighted) ||
                            selectedScanCandidateId !== null
                              ? 0.15
                              : 1
                          }
                          shadowColor="#2563eb"
                          shadowBlur={highlighted ? 8 / scale : 0}
                          shadowOpacity={highlighted ? 0.9 : 0}
                          shadowEnabled={highlighted}
                          listening={!drawingActive}
                          onClick={() => handleSelect(ann.id)}
                        />
                      );
                    })}

                    {visiblePageScanCandidates.length > 0 &&
                      scanProgress === null && (
                        <ScanReviewOverlay
                          candidates={visiblePageScanCandidates}
                          scale={scale}
                          disabled={drawingActive || isProcessing}
                          selectedCandidateId={selectedScanCandidateId}
                          onSelect={openScanCandidate}
                        />
                      )}

                    {pageSelectedScanSections.map((section) => {
                      const order =
                        selectedScanSections.findIndex(
                          (candidate) => candidate.id === section.id
                        ) + 1;
                      return (
                        <Group key={section.id} listening={false}>
                          <Rect
                            {...section.bbox}
                            fill="#10b981"
                            opacity={0.08}
                            stroke="#059669"
                            strokeWidth={2.5 / scale}
                            dash={[8 / scale, 4 / scale]}
                          />
                          <Text
                            x={section.bbox.x + 4 / scale}
                            y={section.bbox.y + 3 / scale}
                            text={String(order)}
                            fill="#047857"
                            fontSize={14 / scale}
                            fontStyle="bold"
                          />
                        </Group>
                      );
                    })}

                    {selectedReferenceRow && (
                      <Rect
                        x={selectedReferenceRow.box.x}
                        y={selectedReferenceRow.box.y}
                        width={selectedReferenceRow.box.width}
                        height={selectedReferenceRow.box.height}
                        fill={selectedReferenceRow.color.fill}
                        opacity={0.22}
                        stroke={selectedReferenceRow.color.fill}
                        strokeWidth={2 / scale}
                        cornerRadius={2 / scale}
                        listening={false}
                      />
                    )}

                    {showReferenceCandidates &&
                      pageReferenceAnalysis?.analysis.candidates.map(
                        (candidate) => {
                          const review = pageReferenceAnalysis.review;
                          const active = review.activeCandidateId === candidate.id;
                          const focused =
                            focusedReferenceCandidateId === candidate.id;
                          const dismissed =
                            review.rejectedCandidateIds.includes(candidate.id) ||
                            review.irrelevantCandidateIds.includes(candidate.id);
                          const color = active
                            ? "#0d9488"
                            : focused
                              ? "#2563eb"
                              : "#d97706";
                          return (
                            <Group
                              key={`reference-candidate-${candidate.id}`}
                              opacity={dismissed ? 0.35 : 1}
                              listening={!drawingActive}
                              onClick={() =>
                                setFocusedReferenceCandidateId((current) =>
                                  current === candidate.id ? null : candidate.id
                                )
                              }
                            >
                              <Rect
                                {...candidate.bbox}
                                stroke={color}
                                strokeWidth={(focused || active ? 3 : 2) / scale}
                                dash={active ? undefined : [10 / scale, 5 / scale]}
                                fill={color}
                                opacity={focused ? 0.12 : 0.05}
                              />
                              <Rect
                                x={candidate.bbox.x}
                                y={candidate.bbox.y - 18 / scale}
                                width={
                                  (candidate.id.length +
                                    (KIND_LABELS[candidate.kind] ?? "").length +
                                    3) *
                                  7 /
                                  scale
                                }
                                height={17 / scale}
                                fill={color}
                                cornerRadius={2 / scale}
                              />
                              <Text
                                x={candidate.bbox.x + 4 / scale}
                                y={candidate.bbox.y - 15 / scale}
                                text={`${candidate.id} · ${KIND_LABELS[candidate.kind] ?? candidate.kind}`}
                                fill="#ffffff"
                                fontSize={12 / scale}
                                fontStyle="bold"
                              />
                            </Group>
                          );
                        }
                      )}

                    {selectedReferenceLink && (
                      <Group listening={false}>
                        {selectedColumnCells.map((box, index) => (
                          <Rect
                            key={`column-cell-${index}`}
                            {...box}
                            stroke="#60a5fa"
                            strokeWidth={1 / scale}
                            fill="#60a5fa"
                            opacity={0.18}
                          />
                        ))}
                        {selectedColumnLabels.map((link) => (
                          <Rect
                            key={`column-label-${link.id}`}
                            {...link.detectionBox}
                            stroke="#2563eb"
                            strokeWidth={2 / scale}
                            dash={[6 / scale, 3 / scale]}
                          />
                        ))}
                        <Rect
                          {...selectedReferenceLink.detectionBox}
                          stroke="#2563eb"
                          strokeWidth={3 / scale}
                          fill="#2563eb"
                          opacity={0.25}
                        />
                        {selectedReferenceLink.cellBox && (
                          <Rect
                            {...selectedReferenceLink.cellBox}
                            stroke="#2563eb"
                            strokeWidth={3 / scale}
                            fill="#2563eb"
                            opacity={0.25}
                          />
                        )}
                      </Group>
                    )}

                    {pendingReferenceRegion && (
                      <>
                        <Rect
                          ref={pendingReferenceRectRef}
                          {...pendingReferenceRegion.bbox}
                          stroke="#2563eb"
                          strokeWidth={2 / scale}
                          dash={[8 / scale, 4 / scale]}
                          fill="#2563eb"
                          opacity={0.1}
                          draggable
                          onDragEnd={(event) =>
                            updatePendingRegionFromNode(event.target as Konva.Rect)
                          }
                          onTransformEnd={(event) =>
                            updatePendingRegionFromNode(event.target as Konva.Rect)
                          }
                        />
                        <Transformer
                          ref={pendingReferenceTransformerRef}
                          rotateEnabled={false}
                          keepRatio={false}
                          ignoreStroke
                          anchorSize={9}
                        />
                      </>
                    )}

                    {currentBox && (
                      <Rect
                        x={currentBox.x}
                        y={currentBox.y}
                        width={currentBox.width}
                        height={currentBox.height}
                        stroke="#2563eb"
                        strokeWidth={2 / scale}
                        dash={[4 / scale, 4 / scale]}
                      />
                    )}

                    {pageReferencePoints.map(({ point, index }) =>
                      point.markers.map((marker, place) => (
                        <ReferenceMarker
                          key={`ref-${point.symbol}-${index}-${place}`}
                          symbol={point.symbol}
                          coordinates={point.coordinates}
                          marker={marker}
                          placement={
                            referenceTagPlacements.get(
                              `${point.symbol}-${place}`
                            ) ?? { x: marker.bbox.x, y: marker.bbox.y }
                          }
                          color={referenceColor(index)}
                          scale={scale}
                          selected={
                            selectedReferenceSymbol === point.symbol
                          }
                          dimmed={
                            selectedReferenceSymbol !== null &&
                            selectedReferenceSymbol !== point.symbol
                          }
                          onSelect={(symbol) =>
                            setSelectedReferenceSymbol((current) =>
                              current === symbol ? null : symbol
                            )
                          }
                        />
                      ))
                    )}

                    {visiblePageAnnotations.map((ann) => (
                      <Balloon
                        key={`balloon-${ann.id}`}
                        annotation={ann}
                        scale={scale}
                        selected={selectedId === ann.id}
                        dimmed={
                          (!!selectedId && selectedId !== ann.id) ||
                          selectedScanCandidateId !== null
                        }
                        listening={!drawingActive}
                        onSelect={handleOpen}
                      />
                    ))}
                  </Layer>
                </Stage>
              </div>
            )}
          </div>
        </div>

        <Sidebar
          referencePanel={
            referenceTable || pageReferenceAnalysis ? (
              <>
                {referenceTable && (
                  <ReferencePanel
                    table={referenceTable}
                    selectedSymbol={selectedReferenceSymbol}
                    disabled={isProcessing}
                    onSelect={setSelectedReferenceSymbol}
                    onClear={clearReferencePoints}
                  />
                )}
                {pageReferenceAnalysis && (
                  <ReferenceAnalysisPanel
                    record={pageReferenceAnalysis}
                    links={referenceLinkResult}
                    detections={pageReferenceDetections}
                    busy={isProcessing || findingReferencePoints}
                    drawingRegion={isSelectingReferenceRegion}
                    pendingRegion={pendingReferenceRegion}
                    focusedCandidateId={focusedReferenceCandidateId}
                    selectedLinkId={selectedReferenceLinkId}
                    pageSize={stageSize}
                    onFocusCandidate={(id) => {
                      setFocusedReferenceCandidateId(id);
                      const candidate = pageReferenceAnalysis.analysis.candidates.find(
                        (item) => item.id === id
                      );
                      if (candidate) focusDrawingBox(candidate.bbox);
                    }}
                    onUseCandidate={(id) => {
                      const { analysis } = pageReferenceAnalysis;
                      const read =
                        analysis.dimensionTables.some(
                          (table) => table.candidateId === id
                        ) || analysis.coordinateCandidateId === id;
                      if (read) {
                        updatePageAnalysis((record) => setActiveTable(record, id));
                      } else if (id.startsWith("M")) {
                        // A drawn region is not a server candidate: draw again.
                        setPendingReferenceRegion(null);
                        setIsSelectingReferenceRegion(true);
                      } else {
                        void readReferenceTable({ candidateId: id }, "candidate");
                      }
                    }}
                    onDismissCandidate={(id, reason) =>
                      updatePageAnalysis((record) =>
                        dismissCandidate(record, id, reason)
                      )
                    }
                    onStartRegion={() => {
                      setIsDrawingValue(false);
                      setIsSegmenting(false);
                      setActiveMetadataField(null);
                      setPendingReferenceRegion(null);
                      setIsSelectingReferenceRegion(true);
                    }}
                    onCancelRegion={() => {
                      setPendingReferenceRegion(null);
                      setIsSelectingReferenceRegion(false);
                    }}
                    onConfirmRegion={(kind: InspectorTableKind) => {
                      if (!pendingReferenceRegion) return;
                      void readReferenceTable(
                        { region: pendingReferenceRegion.bbox, tableKind: kind },
                        "region"
                      );
                    }}
                    onSelectPart={(rowId) =>
                      updatePageAnalysis((record) => selectPart(record, rowId))
                    }
                    onCorrectCell={(cellId, value) =>
                      updatePageAnalysis((record) =>
                        correctCell(record, cellId, value)
                      )
                    }
                    onSelectLink={(link: ReferenceLink | null) => {
                      setSelectedReferenceLinkId(link?.id ?? null);
                      if (link) focusDrawingBox(link.detectionBox);
                    }}
                    onManualLink={(detectionId, columnId) =>
                      updatePageAnalysis((record) =>
                        setManualLink(record, detectionId, columnId)
                      )
                    }
                    onGeneralTolerance={(value) =>
                      updatePageAnalysis((record) =>
                        setGeneralTolerance(record, value)
                      )
                    }
                  />
                )}
              </>
            ) : null
          }
          gdtPanel={
            gdtResult && gdtResult.page === currentPage ? (
              <GdtPanel
                result={gdtResult}
                registry={gdtRegistry}
                selectedKey={gdtSelectedKey}
                disabled={isProcessing}
                onSelect={setGdtSelectedKey}
                onClear={() => {
                  setGdtResult(null);
                  setGdtSelectedKey(null);
                }}
              />
            ) : null
          }
          annotations={annotations}
          scanCandidates={scanCandidates}
          metadata={metadata}
          activeMetadataField={activeMetadataField}
          drawingAvailable={konvaImage !== null}
          disabled={isSegmenting || isProcessing || konvaImage === null}
          selectedId={selectedId}
          selectedScanCandidateId={selectedScanCandidateId}
          onSelect={(id) => handleSelect(id)}
          onSelectScanCandidate={selectScanCandidate}
          onRestoreScanCandidate={handleRestoreScanCandidate}
          onDelete={handleDelete}
          onMove={handleMoveAnnotation}
          onToggleVisibility={toggleAnnotationVisibility}
          onMetadataChange={handleMetadataChange}
          onMetadataSelect={handleMetadataSelect}
          onMetadataClear={handleMetadataClear}
          onEdit={handleOpen}
        />
      </div>

      <AnnotationPopup onReviewResolved={resolveScanCandidate} />

      {(() => {
        const editingValue = annotations.find(
          (annotation) =>
            annotation.id === editingValueId && annotation.kind !== "label"
        );
        if (!editingValue) return null;
        return (
          <ValueEditor
            annotation={editingValue}
            onUpdate={updateAnnotation}
            onDelete={handleDelete}
            onClose={() => setEditingValueId(null)}
          />
        );
      })()}
    </div>
  );
}
