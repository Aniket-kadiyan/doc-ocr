"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type Konva from "konva";
import { Group, Layer, Stage } from "react-konva";
import * as THREE from "three";
import { DxfViewer } from "dxf-viewer";
import { Balloon } from "@/components/Balloon";
import { ScanReviewOverlay } from "@/components/ScanReviewOverlay";
import type { ScanCandidate } from "@/types/scanCandidate";
import { cadViewerDrawing } from "@/lib/pdfLoader";
import {
  cadDrawingBox,
  cadFrameFor,
  cadPageBox,
  type CadFrame,
} from "@/lib/cadScan";
import type { Annotation, BBox } from "@/types/annotation";

// DejaVu Sans (Bitstream Vera licence, redistributable) covers the symbols
// drawings use, such as °, ±, Ø and ⌀. Fonts are fetched by the worker, which
// cannot resolve a path against the page, so the URL is made absolute.
const FONT_PATHS = ["/fonts/DejaVuSans.ttf"];

const PHASE_MESSAGES = {
  fetch: "Reading the drawing…",
  parse: "Reading the drawing…",
  font: "Preparing the view…",
  prepare: "Preparing the view…",
} as const;

/** Largest render the GPU is asked for at once; bigger areas are pieced. */
const RENDER_CHUNK = 2048;
/** A pixel darker than this counts as drawn ink. */
const INK_LEVEL = 200;

export interface CadRender {
  canvas: HTMLCanvasElement;
  /** False when nothing is drawn there, so the area need not be scanned. */
  hasInk: boolean;
}

/** What scans need from the open drawing. */
export interface CadViewerApi {
  frame: CadFrame;
  /** The drawing inside ``rect`` (virtual-page pixels), black on white. */
  render(rect: BBox): CadRender;
  /** The part of the virtual page on screen now. */
  visibleRect(): BBox;
  center(box: BBox): void;
}

interface ViewTransform {
  scaleX: number;
  scaleY: number;
  x: number;
  y: number;
}

/**
 * A DWG or DXF drawing shown as CAD: vector lines and text, panned by
 * dragging and zoomed with the mouse wheel, with its balloons drawn on top.
 */
export function CadViewer({
  file,
  storedFrame,
  annotations,
  selectedId,
  candidates,
  selectedCandidateId,
  onOpenCandidate,
  onReady,
  onOpenAnnotation,
  onError,
}: {
  file: File;
  /** The project's virtual page, when it already has one. */
  storedFrame: CadFrame | null;
  annotations: Annotation[];
  selectedId: string | null;
  candidates: ScanCandidate[];
  selectedCandidateId: string | null;
  onOpenCandidate: (candidate: ScanCandidate) => void;
  onReady: (api: CadViewerApi | null) => void;
  onOpenAnnotation: (id: string) => void;
  onError: (message: string) => void;
}) {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const callbacks = useRef({ onReady, onError, storedFrame });
  const [status, setStatus] = useState<string | null>(
    "Converting the CAD drawing…"
  );
  const [failed, setFailed] = useState(false);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState<ViewTransform | null>(null);

  useEffect(() => {
    callbacks.current = { onReady, onError, storedFrame };
  }, [onReady, onError, storedFrame]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const aborted = new AbortController();
    let objectUrl: string | null = null;
    setStatus("Converting the CAD drawing…");
    setFailed(false);
    setView(null);
    const viewer = new DxfViewer(container, {
      autoResize: true,
      clearColor: new THREE.Color("#ffffff"),
      // Lines stay in their CAD colours, adjusted to stay visible on white.
      colorCorrection: true,
    });
    let frame: CadFrame | null = null;

    // Page pixels to screen pixels for the current camera.
    const updateView = () => {
      if (!frame) return;
      const camera = viewer.GetCamera();
      const origin = viewer.GetOrigin();
      const width = container.clientWidth;
      const height = container.clientHeight;
      const left = camera.position.x + camera.left / camera.zoom;
      const right = camera.position.x + camera.right / camera.zoom;
      const top = camera.position.y + camera.top / camera.zoom;
      const bottom = camera.position.y + camera.bottom / camera.zoom;
      const perUnitX = width / (right - left);
      const perUnitY = height / (top - bottom);
      setSize({ width, height });
      setView({
        scaleX: perUnitX / frame.scale,
        scaleY: perUnitY / frame.scale,
        x: (frame.originX - origin.x - left) * perUnitX,
        y: (top - (frame.originY - origin.y)) * perUnitY,
      });
    };

    const render = (rect: BBox): CadRender => {
      const renderer = viewer.GetRenderer();
      if (!renderer || !frame) throw new Error("The drawing is not open.");
      const origin = viewer.GetOrigin();
      const width = Math.max(1, Math.round(rect.width));
      const height = Math.max(1, Math.round(rect.height));
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      if (!context) throw new Error("The browser could not create a canvas.");
      const chunk = Math.min(RENDER_CHUNK, renderer.capabilities.maxTextureSize);
      const target = new THREE.WebGLRenderTarget(chunk, chunk);
      const pixels = new Uint8Array(chunk * chunk * 4);
      const previousTarget = renderer.getRenderTarget();
      const previousClear = renderer.getClearColor(new THREE.Color());
      const previousAlpha = renderer.getClearAlpha();
      let hasInk = false;
      try {
        for (let y = 0; y < height; y += chunk) {
          for (let x = 0; x < width; x += chunk) {
            const w = Math.min(chunk, width - x);
            const h = Math.min(chunk, height - y);
            const box = cadDrawingBox(frame, {
              x: rect.x + x * (rect.width / width),
              y: rect.y + y * (rect.height / height),
              width: w * (rect.width / width),
              height: h * (rect.height / height),
            });
            // Same near/far planes as the viewer's own camera.
            const camera = new THREE.OrthographicCamera(
              box.minX - origin.x,
              box.maxX - origin.x,
              box.maxY - origin.y,
              box.minY - origin.y,
              0.1,
              2
            );
            camera.position.z = 1;
            camera.updateProjectionMatrix();
            target.setSize(w, h);
            renderer.setRenderTarget(target);
            renderer.setClearColor(0xffffff, 1);
            renderer.clear();
            renderer.render(viewer.GetScene(), camera);
            renderer.readRenderTargetPixels(target, 0, 0, w, h, pixels);
            // GPU rows run bottom-up. Coloured CAD lines become dark grey by
            // their darkest channel, so yellow or cyan text stays readable.
            const image = context.createImageData(w, h);
            for (let row = 0; row < h; row++) {
              const from = (h - 1 - row) * w * 4;
              const to = row * w * 4;
              for (let i = 0; i < w * 4; i += 4) {
                const level = Math.min(pixels[from + i], pixels[from + i + 1], pixels[from + i + 2]);
                if (level < INK_LEVEL) hasInk = true;
                image.data[to + i] = level;
                image.data[to + i + 1] = level;
                image.data[to + i + 2] = level;
                image.data[to + i + 3] = 255;
              }
            }
            context.putImageData(image, x, y);
          }
        }
      } finally {
        renderer.setRenderTarget(previousTarget);
        renderer.setClearColor(previousClear, previousAlpha);
        target.dispose();
        viewer.Render();
      }
      return { canvas, hasInk };
    };

    const visibleRect = (): BBox => {
      if (!frame) throw new Error("The drawing is not open.");
      const camera = viewer.GetCamera();
      const origin = viewer.GetOrigin();
      const onPage = cadPageBox(frame, {
        minX: camera.position.x + camera.left / camera.zoom + origin.x,
        maxX: camera.position.x + camera.right / camera.zoom + origin.x,
        maxY: camera.position.y + camera.top / camera.zoom + origin.y,
        minY: camera.position.y + camera.bottom / camera.zoom + origin.y,
      });
      const x = Math.max(0, onPage.x);
      const y = Math.max(0, onPage.y);
      return {
        x,
        y,
        width: Math.max(0, Math.min(frame.width, onPage.x + onPage.width) - x),
        height: Math.max(0, Math.min(frame.height, onPage.y + onPage.height) - y),
      };
    };

    const center = (box: BBox) => {
      if (!frame) return;
      const bounds = cadDrawingBox(frame, box);
      const origin = viewer.GetOrigin();
      const camera = viewer.GetCamera();
      viewer.SetView(
        new THREE.Vector3((bounds.minX + bounds.maxX) / 2 - origin.x,
                          (bounds.minY + bounds.maxY) / 2 - origin.y, 1),
        (camera.right - camera.left) / camera.zoom
      );
      viewer.Render();
    };

    void (async () => {
      try {
        const { dxf, contentBounds, textHeight } = await cadViewerDrawing(
          file,
          aborted.signal
        );
        if (aborted.signal.aborted) return;
        objectUrl = URL.createObjectURL(dxf);
        await viewer.Load({
          url: objectUrl,
          fonts: FONT_PATHS.map((path) => new URL(path, window.location.origin).href),
          progressCbk: (phase) => {
            if (!aborted.signal.aborted) setStatus(PHASE_MESSAGES[phase]);
          },
          workerFactory: () =>
            new Worker(new URL("../lib/cadViewerWorker.ts", import.meta.url), {
              type: "module",
            }),
        });
        if (aborted.signal.aborted) return;
        const bounds = contentBounds ?? viewer.GetBounds();
        if (!bounds) throw new Error("The CAD drawing is empty.");
        frame = callbacks.current.storedFrame ?? cadFrameFor(bounds, textHeight);
        if (contentBounds) {
          // The viewer works relative to its origin; the bounds are drawing
          // coordinates. Opening here skips stray objects far away.
          const origin = viewer.GetOrigin();
          viewer.FitView(
            contentBounds.minX - origin.x,
            contentBounds.maxX - origin.x,
            contentBounds.minY - origin.y,
            contentBounds.maxY - origin.y
          );
          viewer.Render(); // FitView moves the camera without redrawing
        }
        viewer.Subscribe("viewChanged", updateView);
        updateView();
        setStatus(null);
        callbacks.current.onReady({ frame, render, visibleRect, center });
      } catch (reason) {
        if (aborted.signal.aborted) return;
        setStatus(null);
        setFailed(true);
        callbacks.current.onError(
          reason instanceof Error
            ? reason.message
            : "Could not open the CAD drawing."
        );
      }
    })();

    return () => {
      aborted.abort();
      callbacks.current.onReady(null);
      viewer.Unsubscribe("viewChanged", updateView);
      const canvas = viewer.GetCanvas();
      viewer.Destroy();
      canvas?.remove(); // Destroy() leaves its canvas in the page
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [file]);

  // The balloon layer takes no pointer events, so dragging and the wheel
  // reach the drawing; a click that did not move picks the balloon under it.
  const pressedAt = useRef<{ x: number; y: number } | null>(null);
  const handlePointerUp = useCallback(
    (event: React.PointerEvent) => {
      const start = pressedAt.current;
      pressedAt.current = null;
      const wrapper = wrapperRef.current;
      const stage = stageRef.current;
      if (!start || !wrapper || !stage) return;
      if (Math.hypot(event.clientX - start.x, event.clientY - start.y) > 4) return;
      const at = wrapper.getBoundingClientRect();
      let node: Konva.Node | null =
        stage.getIntersection({ x: event.clientX - at.left, y: event.clientY - at.top }) ?? null;
      while (node && !node.id()) node = node.getParent();
      if (!node) return;
      const candidate = candidates.find((entry) => entry.id === node.id());
      if (candidate) onOpenCandidate(candidate);
      else onOpenAnnotation(node.id());
    },
    [candidates, onOpenAnnotation, onOpenCandidate]
  );

  return (
    <div
      ref={wrapperRef}
      className="relative h-full min-h-[400px] overflow-hidden rounded-lg bg-white shadow-lg"
      onPointerDownCapture={(event) => {
        pressedAt.current = { x: event.clientX, y: event.clientY };
      }}
      onPointerUpCapture={handlePointerUp}
    >
      {/* Sized in normal flow: the viewer sets position: relative on it. */}
      <div ref={containerRef} className="h-full w-full" />
      {view && size.width > 0 && (
        <div className="pointer-events-none absolute inset-0">
          <Stage ref={stageRef} width={size.width} height={size.height}>
            <Layer x={view.x} y={view.y} scaleX={view.scaleX} scaleY={view.scaleY}>
              {annotations.map((annotation) => (
                <Group key={annotation.id} id={annotation.id}>
                  <Balloon
                    annotation={annotation}
                    scale={view.scaleX}
                    selected={selectedId === annotation.id}
                    dimmed={!!selectedId && selectedId !== annotation.id}
                  />
                </Group>
              ))}
              <ScanReviewOverlay
                candidates={candidates}
                scale={view.scaleX}
                selectedCandidateId={selectedCandidateId}
                onSelect={onOpenCandidate}
              />
            </Layer>
          </Stage>
        </div>
      )}
      {status && (
        <div
          role="status"
          aria-live="polite"
          className="absolute inset-0 flex flex-col items-center justify-center bg-slate-100 text-center"
        >
          <div className="h-8 w-8 animate-spin rounded-full border-[3px] border-[#dce5f2] border-t-[#3573c9]" />
          <p className="mt-4 text-sm font-medium text-slate-700">
            Opening {file.name}…
          </p>
          <p className="mt-1 text-xs text-slate-500">{status}</p>
        </div>
      )}
      {failed && (
        <div className="absolute inset-0 flex items-center justify-center bg-slate-100 text-sm text-slate-500">
          This drawing could not be opened.
        </div>
      )}
    </div>
  );
}
