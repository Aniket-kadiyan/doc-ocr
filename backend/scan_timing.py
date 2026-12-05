"""Compact end-to-end scan summaries and optional backend GPU samples."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app_logging import emit_scan_timing


class ClientStep(BaseModel):
    step: Literal["prepare", "render", "encode", "submit", "wait", "apply", "title", "save"]
    ms: int = Field(ge=0, le=86_400_000)


class ScanSummary(BaseModel):
    scope: Literal["page", "sections"]
    status: Literal["succeeded", "cancelled", "failed"]
    balloons: int = Field(ge=0, le=1_000_000)
    steps: list[ClientStep] = Field(max_length=4096)
    job_ids: list[UUID] = Field(max_length=512)


@lru_cache(maxsize=1)
def _nvidia_smi() -> str | None:
    executable = shutil.which("nvidia-smi")
    if executable or os.name != "nt":
        return executable
    paths = [
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "NVIDIA Corporation/NVSMI/nvidia-smi.exe",
    ]
    return next((str(path) for path in paths if path.is_file()), None)


class GpuSampler:
    """Sample device-wide NVIDIA utilization off the scan worker."""

    def __init__(self) -> None:
        self._stop = Event()
        self._lock = Lock()
        self._samples: dict[int, list[int]] = defaultdict(list)
        executable = _nvidia_smi()
        if executable:
            Thread(
                target=self._sample, args=(executable,), daemon=True,
                name="scan-gpu-samples",
            ).start()

    def _sample(self, executable: str) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        executable, "--query-gpu=index,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    encoding="ascii", errors="replace", timeout=2.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    check=True,
                )
            except (OSError, subprocess.SubprocessError):
                return
            with self._lock:
                if self._stop.is_set():
                    return
                for line in result.stdout.splitlines():
                    index, _, usage = line.partition(",")
                    try:
                        driver_index, percent = int(index), int(usage)
                    except ValueError:
                        continue
                    if 0 <= percent <= 100:
                        self._samples[driver_index].append(percent)
            self._stop.wait(1.0)

    def finish(self) -> list[dict[str, int | float]]:
        self._stop.set()
        with self._lock:
            return [
                {
                    "device_index": index,
                    "samples": len(samples),
                    "average_percent": round(sum(samples) / len(samples), 1),
                }
                for index, samples in sorted(self._samples.items())
            ]


_LABELS = {
    "prepare": "Browser  Prepare inputs",
    "render": "Browser  Render page",
    "encode": "Browser  Encode page",
    "scan": "Request  Submit scan and receive results",
    "apply": "Browser  Prepare balloon results",
    "title": "Request  Read title fields",
    "save": "Browser  Add and save balloons",
}


def _duration(ms: int | float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


def _model_line(calls: list[dict[str, Any]]) -> str:
    totals: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0, 0])
    for call in calls:
        item = totals[call["model"], call["device"]]
        item[0] += 1
        item[1] += call["active_ms"]
        item[2] += call["wait_ms"]
    items = sorted(totals.items(), key=lambda item: -item[1][1])
    return " | ".join(
        f"{model} [{device}] {int(calls)}x {_duration(active)}"
        + (f", {_duration(wait)} wait" if wait >= 1 else "")
        for (model, device), (calls, active, wait) in items
    )


def _browser_rows(steps: list[ClientStep]) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for item in steps:
        label = "scan" if item.step in {"submit", "wait"} else item.step
        if rows and rows[-1][0] == label:
            rows[-1] = label, rows[-1][1] + item.ms
        else:
            rows.append((label, item.ms))
    return rows


def _detail_lines(label: str, text: str) -> list[str]:
    first, *remaining = text.split(" | ")
    line = f"        {label}  {first}"
    lines = []
    for item in remaining:
        if len(line) + len(item) + 3 > 112:
            lines.append(line)
            line = "          " + item
        else:
            line += " | " + item
    lines.append(line)
    return lines


def write_summary(summary: ScanSummary, jobs: list[dict[str, Any]]) -> None:
    total = sum(step.ms for step in summary.steps)
    detected = sum(job["detected"] for job in jobs)
    scope = (
        f"PAGE {jobs[0]['page']}" if summary.scope == "page" and jobs
        else summary.scope.upper()
    )
    lines = [
        f"SCAN {scope} | {summary.status.upper()} | {detected} detected | "
        f"{summary.balloons} balloons | {_duration(total)}",
    ]
    job_index = 0
    for index, (key, ms) in enumerate(_browser_rows(summary.steps), start=1):
        lines.append(f"{index:02}  {_LABELS[key]:<42} {_duration(ms):>9}")
        if key == "title" and job_index and jobs[job_index - 1].get("title"):
            title = jobs[job_index - 1]["title"]
            lines.append(f"      Backend  {title['route']}  {_duration(title['wall_ms'])}")
            if title["models"]:
                lines.extend(_detail_lines("Models", _model_line(title["models"])))
        if key != "scan" or job_index >= len(jobs):
            continue
        job = jobs[job_index]
        job_index += 1
        headline = f"      Backend  Page {job['page']} | {job['route']}"
        if job.get("wall_ms") is None:
            lines.append(headline + " | timings unavailable")
            continue
        lines.append(
            headline + f" | {_duration(job['wall_ms'])} + {_duration(job['queue_ms'])} queue"
            + (f" | {job['detected']} detected" if summary.scope == "sections" else "")
        )
        if job["stages"]:
            lines.extend(_detail_lines("Stages", " | ".join(
                f"{stage['stage']} {_duration(stage['wall_ms'])}" for stage in job["stages"]
            )))
        if job["stage_details"]:
            lines.extend(_detail_lines("Within stages", " | ".join(
                f"{span['stage']} {_duration(span['wall_ms'])}" for span in job["stage_details"]
            )))
        if job["models"]:
            lines.extend(_detail_lines("Models", _model_line(job["models"])))
        cpu = job["cpu_average_percent"]
        cpu_label = f"{cpu:.1f}% of host CPU" if cpu is not None else "unavailable"
        gpu_label = " | ".join(
            f"GPU {gpu['device_index']} {gpu['average_percent']}% device-wide ({gpu['samples']} samples)"
            for gpu in job["gpu"]
        ) or "GPU unavailable"
        lines.append(f"        Avg usage  Backend CPU {cpu_label} | {gpu_label}")

    emit_scan_timing(
        "\n".join(lines),
        {
            "scope": summary.scope,
            "status": summary.status,
            "elapsed_ms": total,
            "detected": detected,
            "balloons": summary.balloons,
            "client_steps": [step.model_dump() for step in summary.steps],
            "jobs": jobs,
        },
    )
