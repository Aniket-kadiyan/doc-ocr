"use client";

import { useMemo, useState } from "react";

import {
  activeDimensionTable,
  effectiveValue,
  unresolvedIssues,
  type PageReferenceAnalysis,
} from "@/lib/referenceAnalysis";
import type {
  ReferenceDetection,
  ReferenceLink,
  ReferenceLinkResult,
} from "@/lib/referenceLinks";
import type {
  DimensionTable,
  InspectorTableKind,
  ReferenceTableCandidate,
} from "@/types/referencePoint";
import type { BBox } from "@/types/annotation";

/**
 * The model-backed reference-table review (server flag
 * OCR_VLM_REFERENCE_ENABLED): which table on the sheet the drawing's letter
 * labels refer to, what it says for the chosen part number, and which
 * detection reads which cell. Nothing here is marked verified that the
 * inspector has not seen resolved.
 */

export const KIND_LABELS: Record<string, string> = {
  dimension_table: "Dimension table",
  coordinate_table: "Coordinate table",
  parts_list: "Parts list",
  revision_table: "Revision table",
  title_block: "Title block",
  other: "Other / unknown",
};

const INSPECTOR_KINDS: InspectorTableKind[] = [
  "dimension_table",
  "coordinate_table",
  "parts_list",
  "other",
];

export interface PendingReferenceRegion {
  bbox: BBox;
  /** A small rendering of the drawn region, for the inspector to check. */
  previewUrl: string | null;
}

interface ReferenceAnalysisPanelProps {
  record: PageReferenceAnalysis;
  links: ReferenceLinkResult | null;
  detections: readonly ReferenceDetection[];
  busy: boolean;
  drawingRegion: boolean;
  pendingRegion: PendingReferenceRegion | null;
  focusedCandidateId: string | null;
  selectedLinkId: string | null;
  /** The page's size in annotation coordinates, to place candidates in words. */
  pageSize?: { width: number; height: number } | null;
  onFocusCandidate: (id: string | null) => void;
  onUseCandidate: (id: string) => void;
  onDismissCandidate: (id: string, reason: "reject" | "irrelevant") => void;
  onStartRegion: () => void;
  onCancelRegion: () => void;
  onConfirmRegion: (kind: InspectorTableKind) => void;
  onSelectPart: (rowId: string | null) => void;
  onCorrectCell: (cellId: string, value: string) => void;
  onSelectLink: (link: ReferenceLink | null) => void;
  onManualLink: (detectionId: string, columnId: string | null) => void;
  onGeneralTolerance: (value: string) => void;
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

/** Where on the sheet a table sits, in words an inspector can find. */
export function sheetLocation(
  box: BBox,
  page: { width: number; height: number } | null
): string {
  if (!page || page.width <= 0 || page.height <= 0) return "on the sheet";
  const cx = (box.x + box.width / 2) / page.width;
  const cy = (box.y + box.height / 2) / page.height;
  const vertical = cy < 1 / 3 ? "top" : cy > 2 / 3 ? "bottom" : "middle";
  const horizontal = cx < 1 / 3 ? "left" : cx > 2 / 3 ? "right" : "centre";
  return vertical === "middle" && horizontal === "centre"
    ? "centre of the sheet"
    : `${vertical === "middle" ? "middle" : vertical}-${horizontal} of the sheet`;
}

const STATUS_STYLE: Record<string, string> = {
  matched: "bg-emerald-100 text-emerald-800",
  review: "bg-amber-100 text-amber-800",
  unmatched: "bg-rose-100 text-rose-800",
};

export function ReferenceAnalysisPanel(props: ReferenceAnalysisPanelProps) {
  const { record, busy } = props;
  const { analysis, review } = record;
  const table = activeDimensionTable(record);
  const visibleCandidates = analysis.candidates;
  const issues = table ? unresolvedIssues(table, review) : [];
  const needsInspector =
    analysis.status === "needs_selection" ||
    analysis.status === "ambiguous" ||
    analysis.status === "no_structure" ||
    (!review.activeCandidateId && analysis.status !== "classified_only");

  return (
    <section
      className="border-t border-slate-200"
      aria-label="Reference table analysis"
    >
      <div className="px-4 py-3">
        <h2 className="text-sm font-semibold text-slate-900">
          Reference table
        </h2>
        <p className="text-xs text-slate-500">
          {analysis.engine.startsWith("vlm:") ? "Read by the vision model" : "Read by PaddleOCR"}
          {analysis.fallbackReason && (
            <span className="text-amber-700"> · {analysis.fallbackReason}</span>
          )}
        </p>
        {busy && (
          <p role="status" className="mt-1 text-xs font-medium text-teal-700">
            Reading the reference table…
          </p>
        )}
        <ProvenanceSummary record={record} links={props.links} />
      </div>

      {needsInspector && !props.drawingRegion && !props.pendingRegion && (
        <div
          role="alert"
          className="mx-3 mb-3 rounded border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900"
        >
          <p>
            {analysis.message ||
              "We couldn't confidently identify a suitable reference table. Please select an existing candidate or draw a rectangle around the reference table on the drawing."}
          </p>
          <button
            type="button"
            disabled={busy}
            onClick={props.onStartRegion}
            className="mt-2 rounded bg-amber-600 px-2 py-1 font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
          >
            Draw reference table
          </button>
        </div>
      )}

      <RegionStep {...props} />

      <CandidateList
        candidates={visibleCandidates}
        record={record}
        busy={busy}
        focusedCandidateId={props.focusedCandidateId}
        pageSize={props.pageSize ?? null}
        onFocus={props.onFocusCandidate}
        onUse={props.onUseCandidate}
        onDismiss={props.onDismissCandidate}
        onStartRegion={props.onStartRegion}
        drawing={props.drawingRegion || props.pendingRegion !== null}
      />

      {table && (
        <>
          <PartSelector
            table={table}
            selectedRowId={review.selectedPartRowId}
            disabled={busy}
            onSelect={props.onSelectPart}
          />
          <TablePreview
            table={table}
            record={record}
            disabled={busy}
            highlightedCellId={
              props.links?.links.find((link) => link.id === props.selectedLinkId)
                ?.cellId ?? null
            }
            highlightedColumnId={
              props.links?.links.find((link) => link.id === props.selectedLinkId)
                ?.columnId ?? null
            }
            onCorrect={props.onCorrectCell}
          />
          {issues.length > 0 && (
            <ul className="mx-3 mb-3 space-y-0.5 text-[11px] text-rose-800">
              {issues.slice(0, 12).map((issue, index) => (
                <li key={`${issue.code}-${index}`}>• {issue.message}</li>
              ))}
              {issues.length > 12 && <li>… {issues.length - 12} more</li>}
            </ul>
          )}
          <GeneralTolerance
            value={review.generalTolerance}
            disabled={busy}
            onChange={props.onGeneralTolerance}
          />
          {props.links && (
            <>
              <MatchTable
                links={props.links.links}
                selectedLinkId={props.selectedLinkId}
                disabled={busy}
                onSelect={props.onSelectLink}
                onConfirm={(link) =>
                  link.columnId && props.onManualLink(link.detectionId, link.columnId)
                }
              />
              <SetAside letters={props.links.setAside} />
              <Unresolved
                table={table}
                result={props.links}
                detections={props.detections}
                manualLinks={review.manualLinks}
                disabled={busy}
                onLink={props.onManualLink}
              />
            </>
          )}
        </>
      )}
    </section>
  );
}

function RegionStep(props: ReferenceAnalysisPanelProps) {
  const [kind, setKind] = useState<InspectorTableKind>("dimension_table");
  if (props.drawingRegion && !props.pendingRegion) {
    return (
      <div className="mx-3 mb-3 rounded border border-blue-300 bg-blue-50 p-2 text-xs text-blue-900">
        <p>Drag a rectangle around the reference table on the drawing.</p>
        <button
          type="button"
          onClick={props.onCancelRegion}
          className="mt-2 rounded px-2 py-1 font-medium text-blue-800 hover:bg-blue-100"
        >
          Cancel
        </button>
      </div>
    );
  }
  if (!props.pendingRegion) return null;
  return (
    <div className="mx-3 mb-3 space-y-2 rounded border border-blue-300 bg-blue-50 p-2 text-xs text-blue-900">
      <p>
        Move or resize the rectangle on the drawing until it covers the whole
        table, then say what it is.
      </p>
      {props.pendingRegion.previewUrl && (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={props.pendingRegion.previewUrl}
          alt="The drawn region"
          className="max-h-40 w-full rounded border border-blue-200 bg-white object-contain"
        />
      )}
      <fieldset className="space-y-1">
        <legend className="font-medium">This region is a</legend>
        {INSPECTOR_KINDS.map((option) => (
          <label key={option} className="flex items-center gap-1.5">
            <input
              type="radio"
              name="reference-region-kind"
              value={option}
              checked={kind === option}
              onChange={() => setKind(option)}
            />
            {KIND_LABELS[option]}
          </label>
        ))}
      </fieldset>
      <div className="flex gap-2">
        <button
          type="button"
          disabled={props.busy}
          onClick={() => props.onConfirmRegion(kind)}
          className="rounded bg-blue-600 px-2 py-1 font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
        >
          Read this table
        </button>
        <button
          type="button"
          disabled={props.busy}
          onClick={props.onCancelRegion}
          className="rounded px-2 py-1 font-medium text-blue-800 hover:bg-blue-100"
        >
          Cancel
        </button>
      </div>
    </div>
  );
}

function CandidateList({
  candidates,
  record,
  busy,
  focusedCandidateId,
  pageSize,
  drawing,
  onFocus,
  onUse,
  onDismiss,
  onStartRegion,
}: {
  candidates: ReferenceTableCandidate[];
  record: PageReferenceAnalysis;
  busy: boolean;
  focusedCandidateId: string | null;
  pageSize: { width: number; height: number } | null;
  drawing: boolean;
  onFocus: (id: string | null) => void;
  onUse: (id: string) => void;
  onDismiss: (id: string, reason: "reject" | "irrelevant") => void;
  onStartRegion: () => void;
}) {
  const { review } = record;
  return (
    <div className="px-2 pb-3">
      <div className="flex items-center justify-between px-2 pb-1">
        <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Candidate tables
        </h3>
        {!drawing && (
          <button
            type="button"
            disabled={busy}
            onClick={onStartRegion}
            className="rounded px-1.5 py-0.5 text-[10px] font-medium text-slate-600 hover:bg-slate-200 disabled:opacity-50"
          >
            Draw table…
          </button>
        )}
      </div>
      {candidates.length === 0 ? (
        <p className="px-2 text-xs text-slate-500">No table was found on this page.</p>
      ) : (
        <ul className="space-y-1">
          {candidates.map((candidate) => {
            const active = review.activeCandidateId === candidate.id;
            const rejected = review.rejectedCandidateIds.includes(candidate.id);
            const irrelevant = review.irrelevantCandidateIds.includes(candidate.id);
            const focused = focusedCandidateId === candidate.id;
            return (
              <li
                key={candidate.id}
                className={`rounded border px-2 py-1 text-xs ${
                  active
                    ? "border-teal-500 bg-teal-50"
                    : focused
                      ? "border-blue-400 bg-blue-50"
                      : "border-slate-200"
                } ${rejected || irrelevant ? "opacity-50" : ""}`}
              >
                <button
                  type="button"
                  onClick={() => onFocus(focused ? null : candidate.id)}
                  className="flex w-full items-center justify-between gap-2 text-left"
                  title="Show this table on the drawing"
                >
                  <span className="font-mono font-semibold">{candidate.id}</span>
                  <span className="flex-1 truncate">
                    {KIND_LABELS[candidate.kind] ?? candidate.kind}
                  </span>
                  <span className="text-[10px] text-slate-500">
                    {candidate.classifiedBy === "none"
                      ? "unclassified"
                      : `${percent(candidate.confidence)} · ${candidate.classifiedBy}`}
                  </span>
                </button>
                <div className="mt-0.5 flex items-center justify-between gap-1 text-[10px] text-slate-500">
                  <span>
                    {sheetLocation(candidate.bbox, pageSize)} · {candidate.source.replace("_", " ")} ·{" "}
                    {candidate.extraction.replace("_", " ")}
                    {active && review.confirmed && " · confirmed"}
                    {rejected && " · rejected"}
                    {irrelevant && " · irrelevant"}
                  </span>
                  <span className="flex shrink-0 gap-1">
                    {!active && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onUse(candidate.id)}
                        className="rounded bg-teal-600 px-1.5 py-0.5 font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
                      >
                        Use
                      </button>
                    )}
                    {active && !review.confirmed && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onUse(candidate.id)}
                        className="rounded bg-teal-600 px-1.5 py-0.5 font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
                      >
                        Confirm
                      </button>
                    )}
                    {!rejected && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onDismiss(candidate.id, "reject")}
                        className="rounded px-1.5 py-0.5 font-medium text-slate-600 hover:bg-slate-200"
                      >
                        Reject
                      </button>
                    )}
                    {!irrelevant && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onDismiss(candidate.id, "irrelevant")}
                        className="rounded px-1.5 py-0.5 font-medium text-slate-600 hover:bg-slate-200"
                        title="Not a reference table"
                      >
                        Irrelevant
                      </button>
                    )}
                  </span>
                </div>
                {candidate.classificationError && (
                  <p className="mt-0.5 text-[10px] text-amber-700">
                    {candidate.classificationError}
                  </p>
                )}
                {candidate.observations && (
                  <p className="mt-0.5 text-[10px] text-slate-500">
                    {candidate.observations}
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function PartSelector({
  table,
  selectedRowId,
  disabled,
  onSelect,
}: {
  table: DimensionTable;
  selectedRowId: string | null;
  disabled: boolean;
  onSelect: (rowId: string | null) => void;
}) {
  const selected = table.rows.find((row) => row.id === selectedRowId);
  return (
    <div className="mx-3 mb-2 text-xs">
      <label className="block font-medium text-slate-800" htmlFor="reference-part">
        Part number ({table.keyHeader.split(" ")[0] || "ORDER-NO"})
      </label>
      <select
        id="reference-part"
        value={selectedRowId ?? ""}
        disabled={disabled}
        onChange={(event) => onSelect(event.target.value || null)}
        className={`mt-1 w-full rounded border px-1.5 py-1 font-mono ${
          selected ? "border-slate-300" : "border-amber-400 bg-amber-50"
        }`}
      >
        <option value="">Select the part being inspected…</option>
        {table.rows.map((row) => (
          <option key={row.id} value={row.id}>
            {row.partNumber}
          </option>
        ))}
      </select>
      {!selected && (
        <p className="mt-1 text-[11px] text-amber-700">
          Values are taken from one part number&apos;s row only. Choose it to link the drawing&apos;s labels.
        </p>
      )}
    </div>
  );
}

function TablePreview({
  table,
  record,
  disabled,
  highlightedCellId,
  highlightedColumnId,
  onCorrect,
}: {
  table: DimensionTable;
  record: PageReferenceAnalysis;
  disabled: boolean;
  /** The selected part's cell of the selected link: shown strongest. */
  highlightedCellId: string | null;
  /** The selected link's column: every part's value in it is shown. */
  highlightedColumnId: string | null;
  onCorrect: (cellId: string, value: string) => void;
}) {
  const { review } = record;
  const flagged = useMemo(
    () =>
      new Set(
        table.validation.issues
          .filter((issue) => issue.cellId)
          .map((issue) => issue.cellId as string)
      ),
    [table]
  );
  // A merged value spans consecutive part rows: shown once, with rowSpan.
  const grid = useMemo(() => {
    const byKey = new Map(
      table.values.map((value) => [`${value.rowId}|${value.columnId}`, value])
    );
    return table.rows.map((row, rowIndex) =>
      table.columns.map((column) => {
        const value = byKey.get(`${row.id}|${column.id}`);
        if (!value) return { value: null, span: 1, hidden: false };
        const previous =
          rowIndex > 0
            ? byKey.get(`${table.rows[rowIndex - 1].id}|${column.id}`)
            : undefined;
        if (value.cellId && previous?.cellId === value.cellId) {
          return { value, span: 0, hidden: true };
        }
        let span = 1;
        while (
          value.cellId &&
          rowIndex + span < table.rows.length &&
          byKey.get(`${table.rows[rowIndex + span].id}|${column.id}`)?.cellId ===
            value.cellId
        ) {
          span += 1;
        }
        return { value, span, hidden: false };
      })
    );
  }, [table]);

  return (
    <div className="mx-2 mb-2 max-h-80 overflow-auto rounded border border-slate-200">
      <table className="w-full border-collapse text-left text-[11px]">
        <thead className="sticky top-0 bg-slate-100">
          <tr>
            <th scope="col" className="px-1.5 py-1 font-semibold text-slate-600">
              Part
            </th>
            {table.columns.map((column) => (
              <th
                key={column.id}
                scope="col"
                className={`px-1 py-1 text-right font-mono font-semibold ${
                  column.id === highlightedColumnId ? "bg-blue-200 text-blue-900" : "text-slate-600"
                }`}
              >
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, rowIndex) => {
            const selected = review.selectedPartRowId === row.id;
            return (
              <tr
                key={row.id}
                className={selected ? "bg-teal-50 font-semibold" : ""}
              >
                <th
                  scope="row"
                  title={row.rawText !== row.partNumber ? `Read as "${row.rawText}"` : undefined}
                  className={`whitespace-nowrap px-1.5 py-0.5 font-mono ${
                    flagged.has(row.cellId) ? "bg-amber-100" : ""
                  }`}
                >
                  {row.partNumber}
                </th>
                {grid[rowIndex].map((slot, columnIndex) => {
                  if (slot.hidden) return null;
                  const entry = slot.value;
                  if (!entry) {
                    return (
                      <td key={columnIndex} className="bg-rose-50 px-1 text-right text-rose-700">
                        —
                      </td>
                    );
                  }
                  const effective = effectiveValue(entry, review);
                  const suspicious =
                    effective.status !== "ok" && effective.status !== "blank";
                  const highlighted =
                    entry.cellId !== null && entry.cellId === highlightedCellId;
                  const inColumn =
                    highlightedColumnId !== null &&
                    table.columns[columnIndex]?.id === highlightedColumnId;
                  return (
                    <td
                      key={columnIndex}
                      rowSpan={slot.span}
                      className={`border-l border-slate-100 px-0.5 text-right align-middle ${
                        highlighted
                          ? "bg-blue-300 font-semibold"
                          : inColumn
                            ? "bg-blue-100"
                            : suspicious || (entry.cellId && flagged.has(entry.cellId) && !effective.corrected)
                            ? "bg-amber-100"
                            : effective.corrected
                              ? "bg-sky-50"
                              : ""
                      }`}
                      title={[
                        `Reader: "${entry.text || "(nothing)"}" (${entry.status})`,
                        effective.corrected ? `Corrected to "${effective.value ?? ""}"` : "",
                        slot.span > 1 ? `Merged cell shared by ${slot.span} parts` : "",
                      ]
                        .filter(Boolean)
                        .join("\n")}
                    >
                      {entry.cellId ? (
                        <CellInput
                          key={`${entry.cellId}:${effective.corrected ? "c" : "r"}`}
                          initial={
                            effective.corrected
                              ? (review.corrections[entry.cellId]?.value ?? "")
                              : entry.text
                          }
                          disabled={disabled}
                          onCommit={(value) => onCorrect(entry.cellId as string, value)}
                        />
                      ) : (
                        <span className="text-rose-700">missing</span>
                      )}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function CellInput({
  initial,
  disabled,
  onCommit,
}: {
  initial: string;
  disabled: boolean;
  onCommit: (value: string) => void;
}) {
  const [draft, setDraft] = useState(initial);
  return (
    <input
      value={draft}
      disabled={disabled}
      aria-label="Table value"
      onChange={(event) => setDraft(event.target.value)}
      onBlur={() => {
        if (draft.trim() !== initial.trim()) onCommit(draft);
      }}
      onKeyDown={(event) => {
        if (event.key === "Enter") (event.target as HTMLInputElement).blur();
        if (event.key === "Escape") setDraft(initial);
      }}
      className="w-12 bg-transparent px-0.5 text-right font-mono outline-none focus:bg-white focus:ring-1 focus:ring-blue-400"
    />
  );
}

function GeneralTolerance({
  value,
  disabled,
  onChange,
}: {
  value: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  return (
    <div className="mx-3 mb-2 text-xs">
      <label className="block font-medium text-slate-800" htmlFor="reference-general-tolerance">
        Title-block general tolerance
      </label>
      <input
        id="reference-general-tolerance"
        value={draft}
        placeholder="e.g. ±0.2 — used only where the drawing prints none"
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => {
          if (draft.trim() !== value.trim()) onChange(draft);
        }}
        className="mt-1 w-full rounded border border-slate-300 px-1.5 py-1 font-mono"
      />
    </div>
  );
}

const METHOD_LABEL: Record<ReferenceLink["method"], string> = {
  exact_label: "label read with its tolerance",
  bare_letter: "lone letter",
  subscript_reading: "subscript read loosely",
  label_search: "found by the label search",
  manual: "linked by the inspector",
};

function MatchTable({
  links,
  selectedLinkId,
  disabled,
  onSelect,
  onConfirm,
}: {
  links: ReferenceLink[];
  selectedLinkId: string | null;
  disabled: boolean;
  onSelect: (link: ReferenceLink | null) => void;
  onConfirm: (link: ReferenceLink) => void;
}) {
  if (links.length === 0) {
    return (
      <p className="mx-3 mb-2 text-xs text-slate-500">
        No dimension label (such as K±0.5) was detected on this page yet. Scan
        the page, or link a detection by hand below.
      </p>
    );
  }
  return (
    <div className="mx-2 mb-2">
      <h3 className="px-1 pb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
        Drawing to table
      </h3>
      <table className="w-full border-collapse text-left text-[11px]">
        <thead>
          <tr className="text-[10px] text-slate-500">
            <th className="px-1">Detection</th>
            <th className="px-1">Col</th>
            <th className="px-1">Part</th>
            <th className="px-1 text-right">Value</th>
            <th className="px-1">Tol.</th>
            <th className="px-1">Status</th>
          </tr>
        </thead>
        <tbody>
          {links.map((link) => {
            const selected = link.id === selectedLinkId;
            return (
              <tr
                key={link.id}
                onClick={() => onSelect(selected ? null : link)}
                title={[
                  `How: ${METHOD_LABEL[link.method]}`,
                  link.evidence,
                  link.reason,
                ]
                  .filter(Boolean)
                  .join("\n")}
                className={`cursor-pointer ${selected ? "bg-blue-100" : "hover:bg-slate-100"}`}
              >
                <td className="px-1 font-mono">{link.detectionText}</td>
                <td className="px-1 font-mono">{link.columnLabel ?? "—"}</td>
                <td className="max-w-[5rem] truncate px-1 font-mono">{link.partNumber ?? "—"}</td>
                <td className="px-1 text-right font-mono">
                  {link.value ?? "—"}
                  {link.corrected && <span title="Corrected by the inspector">*</span>}
                </td>
                <td className="px-1 font-mono" title={`Tolerance from: ${link.toleranceSource.replace("_", " ")}`}>
                  {link.tolerance ?? "—"}
                </td>
                <td className="px-1">
                  <span className={`rounded px-1 text-[10px] font-medium ${STATUS_STYLE[link.status]}`}>
                    {link.status === "matched"
                      ? link.method === "manual"
                        ? "Confirmed"
                        : "Matched"
                      : link.status === "review"
                        ? "Review"
                        : "Unmatched"}
                  </span>
                  {link.status === "review" && link.columnId && (
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={(event) => {
                        event.stopPropagation();
                        onConfirm(link);
                      }}
                      title={`Confirm that ${link.detectionText} labels column ${link.columnLabel}`}
                      className="ml-1 rounded bg-slate-700 px-1 text-[10px] font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
                    >
                      Confirm
                    </button>
                  )}
                  {link.status !== "matched" && link.reason && (
                    <div className="text-[10px] text-amber-800">{link.reason}</div>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Unresolved({
  table,
  result,
  detections,
  manualLinks,
  disabled,
  onLink,
}: {
  table: DimensionTable;
  result: ReferenceLinkResult;
  detections: readonly ReferenceDetection[];
  manualLinks: Record<string, { columnId: string }>;
  disabled: boolean;
  onLink: (detectionId: string, columnId: string | null) => void;
}) {
  const [detectionId, setDetectionId] = useState("");
  const [columnId, setColumnId] = useState("");
  const linked = new Set(result.links.map((link) => link.detectionId));
  const linkable = detections.filter((detection) => !linked.has(detection.id) && detection.text.trim());
  const manual = Object.entries(manualLinks);

  return (
    <div className="mx-3 mb-3 space-y-2 text-xs">
      {result.unresolved.length > 0 && (
        <div>
          <h3 className="pb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            Needs attention
          </h3>
          <ul className="space-y-0.5 text-[11px] text-amber-800">
            {result.unresolved.map((item, index) => (
              <li key={`${item.kind}-${index}`}>• {item.message}</li>
            ))}
          </ul>
        </div>
      )}
      {manual.length > 0 && (
        <ul className="space-y-0.5 text-[11px] text-slate-600">
          {manual.map(([id, link]) => {
            const detection = detections.find((candidate) => candidate.id === id);
            const column = table.columns.find((candidate) => candidate.id === link.columnId);
            return (
              <li key={id} className="flex items-center justify-between">
                <span>
                  Linked by hand: <span className="font-mono">{detection?.text ?? id}</span> →{" "}
                  <span className="font-mono">{column?.label ?? link.columnId}</span>
                </span>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onLink(id, null)}
                  className="rounded px-1 text-[10px] text-slate-500 hover:bg-slate-200"
                >
                  Remove
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <div>
        <h3 className="pb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Link a detection by hand
        </h3>
        <div className="flex gap-1">
          <select
            value={detectionId}
            disabled={disabled || linkable.length === 0}
            onChange={(event) => setDetectionId(event.target.value)}
            aria-label="Detection"
            className="min-w-0 flex-1 rounded border border-slate-300 px-1 py-0.5 font-mono"
          >
            <option value="">Detection…</option>
            {linkable.map((detection) => (
              <option key={detection.id} value={detection.id}>
                {detection.text.slice(0, 30)}
              </option>
            ))}
          </select>
          <select
            value={columnId}
            disabled={disabled}
            onChange={(event) => setColumnId(event.target.value)}
            aria-label="Column"
            className="w-16 rounded border border-slate-300 px-1 py-0.5 font-mono"
          >
            <option value="">Col…</option>
            {table.columns.map((column) => (
              <option key={column.id} value={column.id}>
                {column.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={disabled || !detectionId || !columnId}
            onClick={() => {
              onLink(detectionId, columnId);
              setDetectionId("");
              setColumnId("");
            }}
            className="rounded bg-slate-700 px-2 py-0.5 font-semibold text-white hover:bg-slate-800 disabled:opacity-40"
          >
            Link
          </button>
        </div>
      </div>
    </div>
  );
}

/** Where every number on the panel came from, in one line. */
function ProvenanceSummary({
  record,
  links,
}: {
  record: PageReferenceAnalysis;
  links: ReferenceLinkResult | null;
}) {
  const { analysis, review } = record;
  const table = activeDimensionTable(record);
  const detected = analysis.candidates.length;
  const extracted = analysis.dimensionTables.length + (analysis.coordinateCandidateId ? 1 : 0);
  const valid = table ? table.validation.status === "valid" : false;
  const corrected = Object.keys(review.corrections).length;
  const matched = links?.links.filter((link) => link.status === "matched").length ?? 0;
  const confirmedLinks =
    links?.links.filter((link) => link.status === "matched" && link.method === "manual").length ?? 0;
  const unresolved = links?.links.filter((link) => link.status !== "matched").length ?? 0;
  const chip = (text: string, tone: string, title: string) => (
    <span title={title} className={`rounded px-1 py-0.5 ${tone}`}>
      {text}
    </span>
  );
  return (
    <div className="mt-1 flex flex-wrap gap-1 text-[10px] font-medium">
      {chip(`${detected} detected`, "bg-slate-100 text-slate-700", "Tables found on the page automatically")}
      {chip(`${extracted} extracted`, "bg-slate-100 text-slate-700", "Tables whose cells were read")}
      {table &&
        chip(
          valid ? "validated" : "validation errors",
          valid ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800",
          "Every value a number in its own cell, headers and part numbers read"
        )}
      {review.confirmed && chip("table confirmed", "bg-teal-100 text-teal-800", "The inspector confirmed this table")}
      {corrected > 0 &&
        chip(`${corrected} corrected`, "bg-sky-100 text-sky-800", "Cells the inspector corrected; the reader's text is kept")}
      {links &&
        chip(
          `${matched} matched${confirmedLinks ? ` (${confirmedLinks} by hand)` : ""}`,
          "bg-emerald-100 text-emerald-800",
          "Drawing labels linked to a cell of the selected part"
        )}
      {unresolved > 0 &&
        chip(`${unresolved} unresolved`, "bg-amber-100 text-amber-800", "Labels that need the inspector")}
    </div>
  );
}

const VERDICT_LABEL: Record<string, string> = {
  section_marker: "section letter",
  not_a_letter: "not lettering",
};

/** Letter detections judged not to be dimension labels, kept in view. */
function SetAside({ letters }: { letters: ReferenceLinkResult["setAside"] }) {
  if (letters.length === 0) return null;
  return (
    <details className="mx-3 mb-2 text-[11px] text-slate-600">
      <summary className="cursor-pointer">
        {letters.length} letter{letters.length === 1 ? "" : "s"} not taken for dimension labels
      </summary>
      <ul className="mt-1 space-y-0.5">
        {letters.map((letter) => (
          <li key={letter.detectionId} title={letter.evidence}>
            <span className="font-mono">{letter.text}</span> —{" "}
            {VERDICT_LABEL[letter.verdict] ?? letter.verdict}: {letter.evidence}
          </li>
        ))}
      </ul>
    </details>
  );
}
