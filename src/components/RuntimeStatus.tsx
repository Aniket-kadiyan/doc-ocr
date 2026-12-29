"use client";

import { useEffect, useState } from "react";
import {
    chooseOcrModel,
    describeRuntime,
    fetchOcrRuntime,
    modelName,
    type OcrRuntime,
} from "@/lib/ocrRuntime";

const POLL_MS = 10_000;

const DOT_CLASS = {
    good: "bg-[#27845d]",
    neutral: "bg-[#8593a5]",
    warning: "bg-[#d98a1f]",
    error: "bg-[#c4473c]",
} as const;

function ChipIcon() {
    return (
        <svg
            aria-hidden="true"
            viewBox="0 0 24 24"
            fill="none"
            className="h-4 w-4"
        >
            <path
                d="M7 7h10v10H7V7ZM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    );
}

/** Which reader scans are using; click for details and to switch the model. */
export function RuntimeStatus() {
    // undefined until the first answer, so it never flashes "Offline".
    const [runtime, setRuntime] =
        useState<OcrRuntime | null | undefined>(undefined);
    const [switchError, setSwitchError] = useState("");

    useEffect(() => {
        let active = true;
        const refresh = async () => {
            if (document.hidden) return;
            const next = await fetchOcrRuntime();
            if (active) setRuntime(next);
        };

        void refresh();
        const timer = setInterval(() => void refresh(), POLL_MS);
        document.addEventListener("visibilitychange", refresh);

        return () => {
            active = false;
            clearInterval(timer);
            document.removeEventListener("visibilitychange", refresh);
        };
    }, []);

    if (runtime === undefined) return null;

    const switchTo = async (model: string) => {
        setSwitchError("");
        try {
            setRuntime(await chooseOcrModel(model));
        } catch (error) {
            setSwitchError(
                error instanceof Error
                    ? error.message
                    : "Could not switch the model."
            );
        }
    };

    const badge = describeRuntime(runtime);

    return (
        <details className="relative mr-2 shrink-0">
            <summary
                aria-label={`Runtime: ${badge.label}`}
                title={badge.detail}
                className="flex cursor-pointer list-none items-center gap-2 rounded-full border border-[#dce4ee] px-3 py-1.5 text-xs font-semibold text-[#4e5c6e] transition hover:bg-[#f2f6fb] focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[#d7e7fa] [&::-webkit-details-marker]:hidden"
            >
                <ChipIcon />
                <span className="hidden sm:inline">
                    Runtime: {badge.label}
                </span>
                <span
                    aria-hidden="true"
                    className={`h-2 w-2 rounded-full ${DOT_CLASS[badge.tone]}`}
                />
            </summary>

            <div className="absolute right-0 top-[calc(100%+10px)] w-72 rounded-2xl border border-[#dce4ee] bg-white p-4 text-xs leading-5 text-[#647183] shadow-[0_18px_50px_rgba(31,48,70,0.16)]">
                <p className="text-sm font-semibold text-[#1d2939]">
                    {badge.label}
                </p>
                <p className="mt-1">{badge.detail}</p>
                {runtime?.last_reply_at && (
                    <p className="mt-2">
                        {modelName(runtime.model)} last answered:{" "}
                        {new Date(
                            runtime.last_reply_at * 1000
                        ).toLocaleString()}
                    </p>
                )}
                {runtime && runtime.choices.length > 1 && (
                    <div className="mt-3">
                        <p className="font-semibold text-[#4e5c6e]">
                            Read scans with
                        </p>
                        <div className="mt-1 flex gap-2">
                            {runtime.choices.map((model) => (
                                <button
                                    key={model}
                                    type="button"
                                    aria-pressed={model === runtime.model}
                                    disabled={
                                        model === runtime.model ||
                                        runtime.state === "starting"
                                    }
                                    onClick={() => void switchTo(model)}
                                    className="flex-1 rounded-lg border border-[#dce4ee] px-3 py-1.5 font-semibold text-[#4e5c6e] transition hover:bg-[#f2f6fb] focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[#d7e7fa] disabled:cursor-default disabled:opacity-60 aria-pressed:border-[#27845d] aria-pressed:bg-[#eaf5f0] aria-pressed:text-[#27845d] aria-pressed:opacity-100"
                                >
                                    {modelName(model)}
                                </button>
                            ))}
                        </div>
                        <p className="mt-1">
                            Switching takes a few minutes and applies to
                            everyone using this server.
                        </p>
                        {switchError && (
                            <p role="alert" className="mt-1 text-[#c4473c]">
                                {switchError}
                            </p>
                        )}
                    </div>
                )}
                <p className="mt-2 border-t border-[#e5ebf2] pt-2">
                    PDFs with selectable text are read directly, and Draw Value
                    always uses OCR.
                </p>
            </div>
        </details>
    );
}
