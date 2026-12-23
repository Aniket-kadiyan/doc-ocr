"use client";

import { useEffect, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";
import { useAnnotationStore } from "@/store/annotationStore";
import { classifyDimension } from "@/lib/dimensionClassifier";
import { ruleForValue, typeForVerdict } from "@/lib/labelRules";
import type { Annotation } from "@/types/annotation";
import {
  SPECIAL_SYMBOLS,
  deriveRange,
  limitValues,
  pointDecimals,
  type LimitValues,
} from "@/lib/valueFields";
import { ToleranceFields } from "@/components/ToleranceFields";

/** Confirm the OCR read before the value receives its balloon number. Optional
 * inspection metadata is deliberately edited later from the sidebar item. */
interface AnnotationPopupProps {
  onReviewResolved?: (
    candidateId: string,
    action: "accepted" | "ignored"
  ) => void;
  onReviewCancelled?: (candidateId: string) => void;
}

export function AnnotationPopup({
  onReviewResolved,
  onReviewCancelled,
}: AnnotationPopupProps) {
  const pending = useAnnotationStore((state) => state.pending);
  const addAnnotation = useAnnotationStore((state) => state.addAnnotation);
  const getNextNumber = useAnnotationStore((state) => state.getNextNumber);
  const setPending = useAnnotationStore((state) => state.setPending);

  const [value, setValue] = useState("");
  const [range, setRange] = useState("");
  const [limits, setLimits] = useState<LimitValues | null>(null);
  const [saving, setSaving] = useState(false);
  const valueInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!pending) return;
    const text = pointDecimals(pending.ocrResult.text);
    setValue(text);
    setRange(deriveRange(text));
    setLimits(limitValues(text));
  }, [pending]);

  // Escape behaves exactly like Cancel. A scan candidate returns to its
  // review queue rather than being silently ignored.
  useEffect(() => {
    if (!pending) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      if (
        (pending.source === "scan_review" ||
          pending.source === "scan_candidate") &&
        pending.reviewCandidateId
      ) {
        onReviewCancelled?.(pending.reviewCandidateId);
      }
      setPending(null);
      setValue("");
      setRange("");
      setLimits(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [pending, onReviewCancelled, setPending]);

  if (!pending) return null;

  const confidence = pending.ocrResult.confidence;
  const needsReview = pending.ocrResult.needsReview ?? false;
  const isScanCandidate =
    (pending.source === "scan_review" || pending.source === "scan_candidate") &&
    Boolean(pending.reviewCandidateId);

  // A manual tolerance remains editable, but the next Value change deliberately
  // derives it again so corrections such as adding a missed prime stay in sync.
  const updateValue = (nextValue: string) => {
    setValue(nextValue);
    setRange(deriveRange(nextValue));
    setLimits(limitValues(nextValue));
  };

  const insertSymbol = (symbol: string) => {
    const input = valueInputRef.current;
    if (!input) {
      updateValue(value + symbol);
      return;
    }
    const start = input.selectionStart ?? value.length;
    const end = input.selectionEnd ?? value.length;
    const next = value.slice(0, start) + symbol + value.slice(end);
    updateValue(next);
    requestAnimationFrame(() => {
      input.focus();
      const position = start + symbol.length;
      input.setSelectionRange(position, position);
    });
  };

  const resetForm = () => {
    setValue("");
    setRange("");
    setLimits(null);
  };

  const handleSave = async () => {
    if (saving) return;
    const cleanValue = value.trim();
    // The labelling rules apply to a balloon however it was made. This used
    // to save label "" for every manual balloon and every item accepted from
    // the review queue, so a drawing's labels depended on how many of its
    // values the scan was unsure about.
    setSaving(true);
    const rule = pending.ocrResult.rule;
    const verdict = await ruleForValue(cleanValue, rule, rule?.text);
    setSaving(false);
    const annotation: Annotation = {
      id: uuidv4(),
      number: getNextNumber(),
      label: verdict?.label ?? "",
      value: cleanValue,
      type: typeForVerdict(verdict, classifyDimension(cleanValue)),
      confidence,
      // Preserve the exact manual selection or scan-review detector box.
      bbox: pending.bbox,
      rotation: pending.ocrResult.rotation,
      page: pending.page,
      createdAt: Date.now(),
      kind: "dimension",
      needsReview: isScanCandidate ? false : needsReview,
      range: limits ? undefined : range.trim() || undefined,
      min: limits?.min.trim() || undefined,
      max: limits?.max.trim() || undefined,
    };
    addAnnotation(annotation);
    if (isScanCandidate && pending.reviewCandidateId) {
      onReviewResolved?.(pending.reviewCandidateId, "accepted");
    }
    resetForm();
  };

  const handleIgnore = () => {
    if (isScanCandidate && pending.reviewCandidateId) {
      onReviewResolved?.(pending.reviewCandidateId, "ignored");
    }
    setPending(null);
    resetForm();
  };

  const handleCancel = () => {
    if (isScanCandidate && pending.reviewCandidateId) {
      onReviewCancelled?.(pending.reviewCandidateId);
    }
    setPending(null);
    resetForm();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
      <div
        className="w-full max-w-md rounded-xl border border-slate-200 bg-white shadow-2xl"
        role="dialog"
        aria-labelledby="annotation-dialog-title"
      >
        <div className="border-b border-slate-100 px-5 py-4">
          <h2
            id="annotation-dialog-title"
            className="text-lg font-semibold text-slate-900"
          >
            {pending.scanCandidateState === "other"
              ? "Inspect Other Detection"
              : isScanCandidate
                ? "Review Detected Value"
                : "Extracted Value"}
          </h2>
          <p className="mt-1 text-sm text-slate-500">
            {value.trim()
              ? "Review the OCR value and tolerance before creating its balloon."
              : "OCR returned empty — type the value manually."}
          </p>
        </div>

        <div className="space-y-4 px-5 py-4">
          {(needsReview || isScanCandidate) && (
            <div
              className={`rounded-lg border px-3 py-2 text-xs font-medium ${
                pending.scanCandidateState === "other"
                  ? "border-slate-300 bg-slate-50 text-slate-700"
                  : "border-amber-300 bg-amber-50 text-amber-800"
              }`}
            >
              {pending.scanCandidateState === "other" ? "ℹ" : "⚠"}{" "}
              {pending.reviewReason ||
                "Low-confidence read — please verify the text before saving."}
            </div>
          )}

          {pending.reference && (
            <div className="rounded-lg border border-teal-300 bg-teal-50 px-3 py-2 text-xs text-teal-900">
              <div className="font-medium uppercase tracking-wide text-teal-700">
                Reference table · column {pending.reference.label}
              </div>
              {pending.reference.value !== null ? (
                <div className="mt-1">
                  <span className="font-mono text-base font-semibold">
                    {pending.reference.value}
                  </span>{" "}
                  for {pending.reference.partNumber}
                </div>
              ) : (
                <div className="mt-1">No value taken from the table yet.</div>
              )}
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
              Value
            </label>
            <input
              ref={valueInputRef}
              type="text"
              value={value}
              autoFocus
              onChange={(event) => updateValue(event.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
            />
            <div className="mt-2 flex flex-wrap gap-1">
              {SPECIAL_SYMBOLS.map((symbol) => (
                <button
                  key={symbol.ch}
                  type="button"
                  title={`Insert ${symbol.title} (${symbol.ch})`}
                  onClick={() => insertSymbol(symbol.ch)}
                  className="flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 font-mono text-sm text-slate-700 hover:border-blue-400 hover:bg-blue-50"
                >
                  {symbol.ch}
                </button>
              ))}
            </div>
          </div>

          <ToleranceFields
            range={range}
            onRangeChange={setRange}
            limits={limits}
            onLimitsChange={setLimits}
          />
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-slate-100 px-5 py-4">
          <div>
            {isScanCandidate && (
              <button
                type="button"
                onClick={handleIgnore}
                className="rounded-lg px-4 py-2 text-sm font-medium text-red-700 hover:bg-red-50"
              >
                Ignore
              </button>
            )}
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={handleCancel}
              className="rounded-lg px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={() => void handleSave()}
              disabled={!value.trim() || saving}
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              OK
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
