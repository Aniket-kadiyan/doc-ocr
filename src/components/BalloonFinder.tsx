"use client";

import { useLayoutEffect, useRef, useState, type FormEvent } from "react";

interface BalloonFinderProps {
  onFind: (query: string) => string | null;
  onClose: () => void;
}

export function BalloonFinder({ onFind, onClose }: BalloonFinderProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");

  useLayoutEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const message = onFind(query);
    if (message) {
      setError(message);
      return;
    }
    onClose();
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="balloon-finder-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      className="m-auto w-[calc(100%_-_2rem)] max-w-sm rounded-xl bg-white p-5 text-slate-900 shadow-2xl backdrop:bg-slate-950/45"
    >
      <form onSubmit={submit}>
        <h2 id="balloon-finder-title" className="text-lg font-semibold">
          Find balloon
        </h2>
        <label className="mt-4 block text-sm font-medium text-slate-700">
          Balloon number
          <input
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setError("");
            }}
            placeholder="42 or R-42"
            autoComplete="off"
            spellCheck={false}
            aria-invalid={error ? true : undefined}
            aria-describedby={error ? "balloon-finder-error" : undefined}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20"
          />
        </label>
        {error && (
          <p
            id="balloon-finder-error"
            role="alert"
            className="mt-2 text-sm text-red-700"
          >
            {error}
          </p>
        )}
        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50"
          >
            Cancel
          </button>
          <button
            type="submit"
            className="rounded-lg bg-blue-700 px-3 py-2 text-sm font-medium text-white hover:bg-blue-800"
          >
            Find
          </button>
        </div>
      </form>
    </dialog>
  );
}
