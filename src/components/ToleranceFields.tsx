"use client";

import type { LimitValues } from "@/lib/valueFields";

const LABEL_CLASS =
  "mb-1 block text-xs font-medium uppercase tracking-wide text-slate-500";
const INPUT_CLASS =
  "w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20";

interface ToleranceFieldsProps {
  range: string;
  onRangeChange: (range: string) => void;
  /** Set for a limit dimension, which shows Max and Min instead of Tolerance. */
  limits: LimitValues | null;
  onLimitsChange: (limits: LimitValues) => void;
}

/** The Tolerance field, or Max and Min for a value written as its limits. */
export function ToleranceFields({
  range,
  onRangeChange,
  limits,
  onLimitsChange,
}: ToleranceFieldsProps) {
  if (limits) {
    return (
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className={LABEL_CLASS}>Max</label>
          <input
            type="text"
            value={limits.max}
            onChange={(event) =>
              onLimitsChange({ ...limits, max: event.target.value })
            }
            className={INPUT_CLASS}
          />
        </div>
        <div>
          <label className={LABEL_CLASS}>Min</label>
          <input
            type="text"
            value={limits.min}
            onChange={(event) =>
              onLimitsChange({ ...limits, min: event.target.value })
            }
            className={INPUT_CLASS}
          />
        </div>
      </div>
    );
  }
  return (
    <div>
      <label className={LABEL_CLASS}>Tolerance</label>
      <input
        type="text"
        value={range}
        onChange={(event) => onRangeChange(event.target.value)}
        placeholder="e.g. ±0.10 or +0.10, -0.20"
        className={INPUT_CLASS}
      />
    </div>
  );
}
