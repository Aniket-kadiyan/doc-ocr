"use client";

import { useEffect, useRef, useState } from "react";
import { classifyDimension } from "@/lib/dimensionClassifier";
import { relabelForEdit } from "@/lib/labelRules";
import {
  SPECIAL_SYMBOLS,
  deriveRange,
  limitValues,
  type LimitValues,
} from "@/lib/valueFields";
import { ToleranceFields } from "@/components/ToleranceFields";
import { TOOL_OPTIONS, type Annotation } from "@/types/annotation";

interface ValueEditorProps {
  annotation: Annotation;
  partCode: string;
  onPartCodeChange: (value: string) => void;
  onUpdate: (id: string, patch: Partial<Annotation>) => void;
  onDelete: (id: string) => void;
  onClose: () => void;
}

/** The limits a balloon was saved with, else those its value is written as. */
function savedLimits(annotation: Annotation): LimitValues | null {
  if (annotation.min != null || annotation.max != null) {
    return { min: annotation.min ?? "", max: annotation.max ?? "" };
  }
  return limitValues(annotation.value);
}

/** Edit one ballooned value and its optional checksheet metadata. */
export function ValueEditor({
  annotation,
  partCode,
  onPartCodeChange,
  onUpdate,
  onDelete,
  onClose,
}: ValueEditorProps) {
  const [value, setValue] = useState(annotation.value);
  const [range, setRange] = useState(annotation.range ?? "");
  const [limits, setLimits] = useState<LimitValues | null>(
    savedLimits(annotation)
  );
  const [label, setLabel] = useState(annotation.label ?? "");
  const [method, setMethod] = useState(annotation.method ?? "");
  const [tool, setTool] = useState(annotation.tool ?? "");
  const [samplingPlan, setSamplingPlan] = useState(annotation.samplingPlan ?? "");
  const [partCodeDraft, setPartCodeDraft] = useState<string | null>(null);
  const toolOptions: readonly string[] = TOOL_OPTIONS;
  const [saving, setSaving] = useState(false);
  const valueInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setValue(annotation.value);
    setRange(annotation.range ?? deriveRange(annotation.value));
    setLimits(savedLimits(annotation));
    setLabel(annotation.label ?? "");
    setMethod(annotation.method ?? "");
    setTool(annotation.tool ?? "");
    setSamplingPlan(annotation.samplingPlan ?? "");
    setPartCodeDraft(null);
  }, [annotation.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Escape closes without saving, regardless of which editor control has
  // focus.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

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
    updateValue(value.slice(0, start) + symbol + value.slice(end));
    requestAnimationFrame(() => {
      input.focus();
      const position = start + symbol.length;
      input.setSelectionRange(position, position);
    });
  };

  const handleSave = async () => {
    if (saving) return;
    const cleanValue = value.trim();
    // Saving used to re-type every value with the client's text-only
    // classifier, even unchanged ones, overwriting the rule engine's
    // category. Only an edited value is classified again, by the rules.
    setSaving(true);
    if (partCodeDraft !== null && partCodeDraft.trim() !== partCode) {
      onPartCodeChange(partCodeDraft.trim());
    }
    const relabelled = await relabelForEdit(annotation, cleanValue, label.trim());
    setSaving(false);
    onUpdate(annotation.id, {
      value: cleanValue,
      type: relabelled.type ?? (cleanValue === annotation.value.trim()
        ? annotation.type
        : classifyDimension(cleanValue)),
      range: limits ? undefined : range.trim() || undefined,
      min: limits?.min.trim(),
      max: limits?.max.trim(),
      label: relabelled.label,
      method: method.trim() || undefined,
      tool: tool || undefined,
      samplingPlan: samplingPlan.trim() || undefined,
    });
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
      onClick={onClose}
    >
      <div
        className="max-h-full w-full max-w-md overflow-y-auto rounded-xl border border-slate-200 bg-white shadow-2xl"
        role="dialog"
        aria-labelledby="value-editor-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="border-b border-slate-100 px-5 py-4">
          <h2
            id="value-editor-title"
            className="text-lg font-semibold text-slate-900"
          >
            Edit Balloon {annotation.number}
          </h2>
        </div>

        <div className="space-y-4 px-5 py-4">
          <div>
            <label className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
              Value
            </label>
            <input
              ref={valueInputRef}
              type="text"
              value={value}
              onChange={(event) => updateValue(event.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-400 focus:outline-none focus:ring-2 focus:ring-blue-50"
            />
            <div className="mt-2 flex flex-wrap gap-1">
              {SPECIAL_SYMBOLS.map((symbol) => (
                <button
                  key={symbol.ch}
                  type="button"
                  title={`Insert ${symbol.title} (${symbol.ch})`}
                  onClick={() => insertSymbol(symbol.ch)}
                  className="flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 px-3 py-2 text-sm text-slate-700 hover:border-blue-400 hover:bg-blue-50"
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

          <div>
            <label className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
              Inspection Item (optional)
            </label>
            <input
              type="text"
              value={label}
              onChange={(event) => setLabel(event.target.value)}
              placeholder="e.g. Shaft diameter"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-20"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
                Inspection Method (optional)
              </label>
              <input
                type="text"
                value={method}
                onChange={(event) => setMethod(event.target.value)}
                placeholder="e.g. Measure"
                className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500">
                Inspection Tool (optional)
              </label>
              <select
                value={tool}
                onChange={(event) => {
                  const selectedTool = event.target.value;
                  setTool(selectedTool);
                  if (selectedTool) {
                    setMethod("Measurement");
                  }
                }}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
              >
                <option value="">— Select tool —</option>
                {tool && !toolOptions.includes(tool) && (
                  <option value={tool}>{tool}</option>
                )}
                {toolOptions.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs font-medium text-slate-500">
              Sampling Plan
              <input
                value={samplingPlan}
                onChange={(event) => setSamplingPlan(event.target.value)}
                className="mt-1 block w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900"
              />
            </label>
            <label className="block text-xs font-medium text-slate-500">
              Part Code (all balloons)
              <input
                value={partCodeDraft ?? partCode}
                onChange={(event) => setPartCodeDraft(event.target.value)}
                className="mt-1 block w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900"
              />
            </label>
          </div>

          <button
            type="button"
            onClick={() => {
              onDelete(annotation.id);
              onClose();
            }}
            className="text-xs font-medium text-red-500 hover:underline"
          >
            Remove value and balloon
          </button>
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-100 px-5 py-4">
          <button
            type="button"
            onClick={onClose}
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
            Save
          </button>
        </div>
      </div>
    </div>
  );
}