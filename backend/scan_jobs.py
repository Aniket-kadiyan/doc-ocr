"""Thread-safe in-memory jobs for long-running auto-balloon scans.

The OCR service is deployed as one local process, so Milestone 1 deliberately
keeps job state in memory.  The public API is independent of OCR internals: a
caller submits a function that receives a progress reporter and returns the
complete scan result.  Nothing exposes partial candidates.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from math import ceil, sqrt
from statistics import fmean
from threading import Event, Lock, Thread
from time import time
from typing import Any, Callable, Literal
from uuid import uuid4

from app_logging import (
    current_log_context,
    get_logger,
    log_context,
    safe_exception_details,
)
import run_report
from scan_timing import GpuSampler

ScanJobStatus = Literal[
    "queued",
    "running",
    "cancelling",
    "cancelled",
    "succeeded",
    "failed",
]
ScanLiveness = Literal[
    "queued",
    "working",
    "long_running",
    "slow_progress",
    "possibly_stalled",
    "cancelling",
    "cancelled",
    "complete",
    "failed",
]
ProgressReporter = Callable[..., None]
ScanWork = Callable[[ProgressReporter], dict[str, Any]]
logger = get_logger("scan_jobs")


def _safe_job_details(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return operational counts only, never drawing content or coordinates."""

    allowed = (
        "scope_kind", "page", "scope_pixel_area",
        "existing_value_box_count", "native_pdf_supplied",
        "pdf_text_layer_requested", "gdt", "european_decimals",
    )
    return {key: metadata[key] for key in allowed if key in metadata}


class _ScanJobCancelled(Exception):
    """Internal cooperative-cancellation signal."""


@dataclass
class _ScanJob:
    job_id: str
    owner_id: str | None = None
    status: ScanJobStatus = "queued"
    stage: str = "queued"
    message: str = "Scan queued"
    percent: int = 0
    completed: int = 0
    total: int = 0
    pass_current: int = 0
    pass_total: int = 0
    tile_current: int = 0
    tile_total: int = 0
    object_current: int = 0
    object_total: int = 0
    batch_current: int = 0
    batch_total: int = 0
    candidate_count: int = 0
    operation_label: str = ""
    overlay: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time)
    updated_at: float = field(default_factory=time)
    started_at: float | None = None
    finished_at: float | None = None
    heartbeat_at: float = field(default_factory=time)
    last_progress_at: float = field(default_factory=time)
    step_started_at: float = field(default_factory=time)
    stage_started_at: float = field(default_factory=time)
    stage_start_completed: int = 0
    cancel_requested: bool = False
    timing_report: run_report.RunReport | None = None


class ScanJobManager:
    """Run scan work off the request thread and expose immutable snapshots."""

    def __init__(
        self,
        *,
        max_workers: int = 1,
        retention_seconds: float = 60 * 60,
        heartbeat_interval_seconds: float = 1.0,
        heartbeat_stale_seconds: float = 6.0,
        long_step_base_seconds: float = 12.0,
        stalled_step_multiplier: float = 4.0,
        history_size: int = 20,
    ) -> None:
        self._jobs: dict[str, _ScanJob] = {}
        self._lock = Lock()
        self._max_workers = max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="auto-balloon-scan",
        )
        self._retention_seconds = retention_seconds
        self._heartbeat_interval_seconds = max(0.01, heartbeat_interval_seconds)
        self._heartbeat_stale_seconds = max(
            self._heartbeat_interval_seconds * 2,
            heartbeat_stale_seconds,
        )
        self._long_step_base_seconds = max(0.01, long_step_base_seconds)
        self._stalled_step_multiplier = max(2.0, stalled_step_multiplier)
        self._queue_wait_history: deque[float] = deque(
            maxlen=max(1, history_size)
        )
        self._scan_duration_history: deque[float] = deque(
            maxlen=max(1, history_size)
        )

    def submit(
        self,
        work: ScanWork,
        *,
        metadata: dict[str, Any] | None = None,
        supersede: bool = True,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Queue one scan and return its initial public snapshot.

        A new scan can supersede unfinished work belonging to the same owner.
        Work belonging to another authenticated user remains in FIFO order.
        This preserves the single-user reload/retry behaviour without allowing
        one LAN user to interrupt somebody else's scan.

        Cancellation is cooperative, so a superseded scan releases the worker
        at its next progress checkpoint rather than instantly; the new job
        says so instead of claiming to be merely queued.
        """

        job = _ScanJob(
            job_id=str(uuid4()),
            owner_id=owner_id,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._discard_expired_locked()
            displaced = [
                existing.job_id
                for existing in self._jobs.values()
                if existing.status in {"queued", "running", "cancelling"}
                and existing.owner_id == owner_id
            ]
            was_running = supersede and any(
                self._jobs[job_id].status in {"running", "cancelling"}
                for job_id in displaced
            )
            if was_running:
                job.stage = "waiting"
                job.message = "Stopping the previous scan first"
                job.operation_label = "Waiting for the previous scan"
            self._jobs[job.job_id] = job
        # Outside the lock: cancel() takes it, and this one is not reentrant.
        if supersede:
            for job_id in displaced:
                self.cancel(job_id)
        inherited_context = current_log_context()
        inherited_context.update({
            key: job.metadata[key]
            for key in ("scope_kind", "page")
            if key in job.metadata
        })
        with log_context(**inherited_context, job_id=job.job_id):
            logger.info(
                "OCR scan job queued",
                extra={
                    "event": "scan_job_queued",
                    "details": _safe_job_details(job.metadata),
                },
            )
        self._executor.submit(self._run, job.job_id, work, inherited_context)
        return self.get(job.job_id) or {}

    def get(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return a detached public snapshot, or ``None`` for an unknown job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if (
                job is not None
                and owner_id is not None
                and job.owner_id != owner_id
            ):
                return None
            return self._snapshot(job) if job else None

    def timing_report(
        self, job_id: str, owner_id: str
    ) -> tuple[run_report.RunReport | None, dict[str, Any]] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.owner_id != owner_id:
                return None
            details = {
                "id": job_id,
                "page": job.metadata.get("page", "?"),
                "status": job.status,
                "queue_ms": round(max(
                    0.0, (job.started_at or job.finished_at or time()) - job.created_at
                ) * 1000, 2),
                "detected": int((job.result or {}).get("detected_count", 0)),
            }
            return job.timing_report, details

    def capacity_status(self) -> dict[str, Any]:
        """Return executor capacity and live workload without job contents."""

        with self._lock:
            self._discard_expired_locked()
            queued_jobs = sum(
                job.status == "queued" for job in self._jobs.values()
            )
            running_jobs = sum(
                job.status in {"running", "cancelling"}
                for job in self._jobs.values()
            )
            active_jobs = queued_jobs + running_jobs
            average_queue_wait = self._average(self._queue_wait_history)
            average_scan_duration = self._average(
                self._scan_duration_history
            )
            return {
                "executor": "thread_pool",
                "worker_threads": self._max_workers,
                "maximum_concurrent_jobs": self._max_workers,
                "running_jobs": running_jobs,
                "queued_jobs": queued_jobs,
                "active_jobs": active_jobs,
                "available_worker_slots": max(
                    0,
                    self._max_workers - running_jobs,
                ),
                "average_queue_wait_seconds": average_queue_wait,
                "average_scan_duration_seconds": average_scan_duration,
                "queue_wait_samples": len(self._queue_wait_history),
                "scan_duration_samples": len(self._scan_duration_history),
            }

    def cancel(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Request atomic cancellation and return the updated snapshot.

        A queued job can stop immediately. A running job enters ``cancelling``
        until its current model call returns and reaches the next progress
        checkpoint. Results remain hidden in both cases.
        """

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if owner_id is not None and job.owner_id != owner_id:
                return None
            if job.status in {"cancelled", "succeeded", "failed"}:
                snapshot = self._snapshot(job)
            else:
                now = time()
                job.cancel_requested = True
                job.error = None
                job.updated_at = now
                job.last_progress_at = now
                job.step_started_at = now
                job.heartbeat_at = now
                if job.status == "queued":
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.message = "Scan stopped before processing began"
                    job.finished_at = now
                else:
                    job.status = "cancelling"
                    job.stage = "cancelling"
                    job.message = "Stopping after the current OCR operation"
                    job.operation_label = "Cancellation requested"
                snapshot = self._snapshot(job)
            metadata = dict(job.metadata)
        with log_context(
            job_id=job_id,
            **{
                key: metadata[key]
                for key in ("scope_kind", "page")
                if key in metadata
            },
        ):
            logger.info(
                "OCR scan cancellation requested",
                extra={
                    "event": "scan_job_cancel_requested",
                    "details": {"status": snapshot["status"]},
                },
            )
        return snapshot

    def shutdown(self, *, wait: bool = True) -> None:
        """Release worker threads; primarily used by fast unit tests."""
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _cancel_was_requested(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job.cancel_requested)

    def _raise_if_cancelled(self, job_id: str) -> None:
        if self._cancel_was_requested(job_id):
            raise _ScanJobCancelled

    def _finish_cancelled(self, job_id: str) -> None:
        self._update(
            job_id,
            status="cancelled",
            stage="cancelled",
            message="Scan stopped; no results were published",
            operation_label="Scan stopped",
            result=None,
            error=None,
            finished_at=time(),
        )
        logger.info("OCR scan job cancelled", extra={"event": "scan_job_cancelled"})

    def _run(
        self,
        job_id: str,
        work: ScanWork,
        inherited_context: dict[str, object] | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            metadata = dict(job.metadata) if job is not None else {}
            queued_seconds = (
                max(0.0, time() - job.created_at)
                if job is not None
                else 0.0
            )
        details: dict[str, Any] = {
            "queue_wait": f"{queued_seconds:.1f} s",
            "scope": metadata.get("scope_kind", "section"),
            "page": metadata.get("page", "?"),
        }
        pixel_area = metadata.get("scope_pixel_area")
        if isinstance(pixel_area, (int, float)):
            details["scan_area"] = f"{float(pixel_area) / 1_000_000:.1f} megapixels"
        if "existing_value_box_count" in metadata:
            details["existing_boxes"] = metadata["existing_value_box_count"]
        if "gdt" in metadata:
            details["gdt_frames"] = (
                "read" if metadata["gdt"] else "skipped"
            )
        if "european_decimals" in metadata:
            details["european_decimals"] = (
                "on" if metadata["european_decimals"] else "off"
            )
        if "pdf_text_layer_requested" in metadata:
            details["pdf_text_layer"] = (
                "available"
                if metadata["pdf_text_layer_requested"]
                else "not supplied"
            )
        report = run_report.RunReport(
            "scan-job",
            job_id,
            (
                f"Auto-balloon scan ({metadata.get('scope_kind', 'section')} "
                f"scope, page {metadata.get('page', '?')})"
            ),
            details,
        ).start()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.timing_report = report
        gpu_sampler = GpuSampler()
        with log_context(**(inherited_context or {}), job_id=job_id):
            with run_report.activate(report):
                try:
                    self._run_with_context(job_id, work)
                finally:
                    report.gpu_samples = gpu_sampler.finish()
                    self._finish_run_report(job_id, report)

    def _finish_run_report(
        self,
        job_id: str,
        report: run_report.RunReport,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            status = job.status if job is not None else "unknown"
            result = job.result if job is not None else None
            has_error = bool(job and job.error)
        outcome: dict[str, Any] = {}
        if isinstance(result, dict):
            for key in (
                "eligible_count",
                "excluded_count",
                "review_count",
                "detected_count",
                "count",
            ):
                if key in result:
                    outcome[key] = result[key]
        rule_counts = (
            result.get("filter_rule_counts")
            if isinstance(result, dict)
            else None
        )
        report.finish(
            status,
            error=(
                "see qtracx-backend.log using this job id"
                if has_error
                else ""
            ),
            outcome=outcome,
            rule_counts=rule_counts if isinstance(rule_counts, dict) else None,
        )

    def _run_with_context(self, job_id: str, work: ScanWork) -> None:
        if self._cancel_was_requested(job_id):
            self._finish_cancelled(job_id)
            return
        started_at = time()
        self._update(
            job_id,
            status="running",
            stage="preparing",
            message="Preparing selected area",
            percent=1,
            started_at=started_at,
            heartbeat_at=started_at,
        )
        self._record_queue_wait(job_id, started_at)
        logger.info("OCR scan job started", extra={"event": "scan_job_started"})
        report = run_report.current_run()
        if report is not None:
            report.progress(
                stage="preparing",
                message="Preparing the selected drawing area",
                operation_label="Image decode and scan preparation",
            )
        if self._cancel_was_requested(job_id):
            self._finish_cancelled(job_id)
            return
        heartbeat_stop = Event()
        heartbeat_thread = Thread(
            target=self._heartbeat_loop,
            args=(job_id, heartbeat_stop),
            name=f"scan-heartbeat-{job_id[:8]}",
            daemon=True,
        )
        heartbeat_thread.start()
        last_logged_stage = "preparing"

        def report_progress(
            *,
            stage: str = "",
            message: str = "",
            percent: int = 0,
            completed: int = 0,
            total: int = 0,
            pass_current: int = 0,
            pass_total: int = 0,
            tile_current: int = 0,
            tile_total: int = 0,
            object_current: int = 0,
            object_total: int = 0,
            batch_current: int = 0,
            batch_total: int = 0,
            candidate_count: int = 0,
            operation_label: str = "",
            overlay: dict[str, Any] | None = None,
            check_only: bool = False,
        ) -> None:
            nonlocal last_logged_stage
            self._raise_if_cancelled(job_id)
            if check_only:
                return
            changes: dict[str, Any] = {
                "status": "running",
                "stage": stage,
                "message": message,
                "percent": percent,
                "completed": completed,
                "total": total,
                "pass_current": pass_current,
                "pass_total": pass_total,
                "tile_current": tile_current,
                "tile_total": tile_total,
                "object_current": object_current,
                "object_total": object_total,
                "batch_current": batch_current,
                "batch_total": batch_total,
                "candidate_count": candidate_count,
                "operation_label": operation_label,
            }
            # Omitted overlay data preserves the latest layout/candidate view.
            # The frontend clears it only after success or explicit dismissal.
            if overlay is not None:
                changes["overlay"] = deepcopy(overlay)
            self._update(job_id, **changes)
            report = run_report.current_run()
            if report is not None:
                report.progress(
                    stage=stage,
                    message=message,
                    operation_label=operation_label,
                    completed=completed,
                    total=total,
                    candidate_count=candidate_count,
                )
            if stage != last_logged_stage:
                last_logged_stage = stage
                logger.info(
                    "OCR scan stage changed",
                    extra={
                        "event": "scan_job_stage",
                        "candidate_count": candidate_count,
                        "details": {
                            "stage": stage,
                            "percent": percent,
                            "completed": completed,
                            "total": total,
                        },
                    },
                )
            self._raise_if_cancelled(job_id)

        try:
            self._raise_if_cancelled(job_id)
            result = work(report_progress)
            self._raise_if_cancelled(job_id)
        except _ScanJobCancelled:
            self._finish_cancelled(job_id)
        except Exception as exc:  # noqa: BLE001 - the job must expose all failures
            if self._cancel_was_requested(job_id):
                self._finish_cancelled(job_id)
            else:
                self._update(
                    job_id,
                    status="failed",
                    stage="failed",
                    message="Scan failed",
                    error=str(exc) or exc.__class__.__name__,
                    finished_at=time(),
                )
                logger.error(
                    "OCR scan job failed",
                    extra={
                        "event": "scan_job_failed",
                        "duration_ms": round((time() - started_at) * 1000, 2),
                        **safe_exception_details(exc),
                    },
                )
        else:
            self._update(
                job_id,
                status="succeeded",
                stage="complete",
                message="Scan complete",
                percent=100,
                result=result,
                error=None,
                finished_at=time(),
            )
            self._record_scan_duration(job_id)
            candidate_count = 0
            if isinstance(result, dict):
                candidate_count = int(
                    result.get("eligible_count", result.get("count", 0)) or 0
                )
            logger.info(
                "OCR scan job completed",
                extra={
                    "event": "scan_job_completed",
                    "duration_ms": round((time() - started_at) * 1000, 2),
                    "candidate_count": candidate_count,
                },
            )
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(
                timeout=self._heartbeat_interval_seconds * 2,
            )

    @staticmethod
    def _average(values: deque[float]) -> int | None:
        if not values:
            return None
        return max(0, int(round(fmean(values))))

    def _record_queue_wait(self, job_id: str, started_at: float) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._queue_wait_history.append(
                    max(0.0, started_at - job.created_at)
                )

    def _record_scan_duration(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if (
                job is not None
                and job.status == "succeeded"
                and job.started_at is not None
                and job.finished_at is not None
            ):
                self._scan_duration_history.append(
                    max(0.0, job.finished_at - job.started_at)
                )

    def _heartbeat_loop(self, job_id: str, stop: Event) -> None:
        """Keep liveness current even while one OCR call blocks its worker."""

        while not stop.wait(self._heartbeat_interval_seconds):
            with self._lock:
                job = self._jobs.get(job_id)
                if not job or job.status not in {"running", "cancelling"}:
                    return
                job.heartbeat_at = time()

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            now = time()
            incoming_status = changes.get("status")
            if job.cancel_requested and incoming_status == "running":
                # A progress report can race with the cancel request. Preserve
                # the user-visible stopping state until the worker observes it.
                changes.update(
                    status="cancelling",
                    stage="cancelling",
                    message="Stopping after the current OCR operation",
                    operation_label="Cancellation requested",
                )
            elif job.cancel_requested and incoming_status in {
                "succeeded",
                "failed",
            }:
                # Cancellation and terminal publication can occur in adjacent
                # instructions. Resolve that race atomically under this lock so
                # a stopped job can never expose its result.
                changes.update(
                    status="cancelled",
                    stage="cancelled",
                    message="Scan stopped; no results were published",
                    operation_label="Scan stopped",
                    result=None,
                    error=None,
                    finished_at=now,
                )
            incoming_stage = changes.get("stage", job.stage)
            stage_changed = incoming_stage != job.stage
            progress_fields = {
                "stage",
                "message",
                "percent",
                "completed",
                "total",
                "pass_current",
                "pass_total",
                "tile_current",
                "tile_total",
                "object_current",
                "object_total",
                "batch_current",
                "batch_total",
                "candidate_count",
                "operation_label",
                "overlay",
            }
            step_fields = progress_fields - {"percent", "completed", "total"}
            made_progress = False
            started_step = False
            for name, value in changes.items():
                if name == "percent":
                    value = max(job.percent, min(100, int(value)))
                if name in progress_fields and getattr(job, name) != value:
                    made_progress = True
                if name in step_fields and getattr(job, name) != value:
                    started_step = True
                setattr(job, name, value)
            if stage_changed:
                job.stage_started_at = now
                job.stage_start_completed = int(changes.get("completed", 0))
            elif (
                "completed" in changes
                and int(changes["completed"]) < job.stage_start_completed
            ):
                # A phase can discover a new work plan while retaining its
                # public stage name. Restart its rate sample instead of mixing
                # unrelated work-unit counts.
                job.stage_started_at = now
                job.stage_start_completed = int(changes["completed"])
            if made_progress:
                job.last_progress_at = now
            if started_step:
                job.step_started_at = now
            if changes.get("status") in {"cancelled", "succeeded", "failed"}:
                job.heartbeat_at = now
            job.updated_at = now

    def _discard_expired_locked(self) -> None:
        cutoff = time() - self._retention_seconds
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.status in {"cancelled", "succeeded", "failed"}
            and job.updated_at < cutoff
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)

    def _liveness_thresholds(self, job: _ScanJob) -> tuple[float, float]:
        scope_bbox = job.metadata.get("scope_bbox", {})
        area = float(
            job.metadata.get("scope_pixel_area")
            or (
                float(scope_bbox.get("width", 0))
                * float(scope_bbox.get("height", 0))
            )
        )
        area_megapixels = max(0.0, area / 1_000_000.0)
        long_running_after = self._long_step_base_seconds + min(
            18.0,
            4.0 * sqrt(area_megapixels),
        )
        stalled_after = max(
            long_running_after * self._stalled_step_multiplier,
            self._heartbeat_stale_seconds * 2,
        )
        return long_running_after, stalled_after

    def _queue_metrics(
        self,
        job: _ScanJob,
        now: float,
    ) -> dict[str, int | None]:
        # Dict insertion order is the executor submission order, including
        # the rare case where two jobs receive the same wall-clock timestamp.
        queued = [
            queued_job
            for queued_job in self._jobs.values()
            if queued_job.status == "queued"
        ]
        running = [
            active_job
            for active_job in self._jobs.values()
            if active_job.status in {"running", "cancelling"}
        ]
        average_queue_wait = self._average(self._queue_wait_history)
        average_scan_duration = self._average(self._scan_duration_history)
        queue_wait_seconds = int(
            max(0.0, (job.started_at or now) - job.created_at)
        )

        queue_position: int | None = None
        jobs_ahead: int | None = None
        estimated_wait: int | None = None
        if job.status == "queued":
            queue_index = next(
                (
                    index
                    for index, queued_job in enumerate(queued)
                    if queued_job.job_id == job.job_id
                ),
                None,
            )
            if queue_index is not None:
                queue_position = queue_index + 1
                jobs_ahead = len(running) + queue_index
                if average_scan_duration is not None:
                    # Simulate FIFO assignment to the first available verified
                    # worker slot. This remains valid when the model pool later
                    # grows beyond one slot.
                    slot_ready = [
                        max(
                            0.0,
                            float(average_scan_duration)
                            - max(
                                0.0,
                                now
                                - (
                                    active_job.started_at
                                    or active_job.created_at
                                ),
                            ),
                        )
                        for active_job in running
                    ]
                    slot_ready.extend(
                        0.0
                        for _ in range(
                            max(0, self._max_workers - len(slot_ready))
                        )
                    )
                    if slot_ready:
                        for queued_job in queued:
                            next_slot = min(
                                range(len(slot_ready)),
                                key=slot_ready.__getitem__,
                            )
                            if queued_job.job_id == job.job_id:
                                estimated_wait = max(
                                    0,
                                    int(ceil(slot_ready[next_slot])),
                                )
                                break
                            slot_ready[next_slot] += average_scan_duration

        return {
            "queue_position": queue_position,
            "queue_depth": len(queued),
            "jobs_ahead": jobs_ahead,
            "queue_wait_seconds": queue_wait_seconds,
            "estimated_queue_wait_seconds": estimated_wait,
            "average_queue_wait_seconds": average_queue_wait,
            "average_scan_duration_seconds": average_scan_duration,
            "queue_wait_samples": len(self._queue_wait_history),
            "scan_duration_samples": len(self._scan_duration_history),
        }

    def _snapshot(self, job: _ScanJob) -> dict[str, Any]:
        now = time()
        elapsed = (
            max(0.0, (job.finished_at or now) - job.started_at)
            if job.started_at is not None
            else 0.0
        )
        heartbeat_age = max(0.0, now - job.heartbeat_at)
        progress_age = max(0.0, now - job.last_progress_at)
        step_elapsed = (
            max(0.0, (job.finished_at or now) - job.step_started_at)
            if job.started_at is not None
            else 0.0
        )
        long_running_after, stalled_after = self._liveness_thresholds(job)

        liveness: ScanLiveness
        if job.status == "queued":
            liveness = "queued"
        elif job.status == "cancelling":
            liveness = "cancelling"
        elif job.status == "cancelled":
            liveness = "cancelled"
        elif job.status == "succeeded":
            liveness = "complete"
        elif job.status == "failed":
            liveness = "failed"
        elif heartbeat_age > self._heartbeat_stale_seconds:
            liveness = "possibly_stalled"
        elif progress_age > stalled_after:
            # The independent service heartbeat is current, so distinguish a
            # slow/hung work unit from an unavailable scan service.
            liveness = "slow_progress"
        elif step_elapsed > long_running_after:
            liveness = "long_running"
        else:
            liveness = "working"

        # ETA is intentionally stage-local. Global percent is weighted for UI
        # presentation and made the former estimate explode into hours when one
        # detector pass was slower than later work. A stage estimate appears
        # only after at least one comparable unit has actually completed.
        eta_seconds: int | None = None
        stage_elapsed = max(0.0, now - job.stage_started_at)
        stage_completed = max(0, job.completed - job.stage_start_completed)
        stage_remaining = max(0, job.total - job.completed)
        if (
            job.status == "running"
            and stage_remaining > 0
            and stage_completed >= 1
            and stage_elapsed >= 1.0
        ):
            seconds_per_unit = stage_elapsed / stage_completed
            eta_seconds = max(
                0,
                int(round(seconds_per_unit * stage_remaining)),
            )

        snapshot: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status,
            "stage": job.stage,
            "message": job.message,
            "percent": job.percent,
            "completed": job.completed,
            "total": job.total,
            "pass_current": job.pass_current,
            "pass_total": job.pass_total,
            "tile_current": job.tile_current,
            "tile_total": job.tile_total,
            "object_current": job.object_current,
            "object_total": job.object_total,
            "batch_current": job.batch_current,
            "batch_total": job.batch_total,
            "candidate_count": job.candidate_count,
            "operation_label": job.operation_label,
            "overlay": deepcopy(job.overlay),
            "metadata": deepcopy(job.metadata),
            "error": job.error,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "heartbeat_at": job.heartbeat_at,
            "last_progress_at": job.last_progress_at,
            "elapsed_seconds": int(elapsed),
            "step_elapsed_seconds": int(step_elapsed),
            "heartbeat_age_seconds": int(heartbeat_age),
            "progress_age_seconds": int(progress_age),
            "estimated_remaining_seconds": eta_seconds,
            "liveness": liveness,
            **self._queue_metrics(job, now),
        }
        # Results are published only after the complete scan succeeds.
        snapshot["result"] = (
            deepcopy(job.result) if job.status == "succeeded" else None
        )
        return snapshot
