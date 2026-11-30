"""Fast lifecycle tests for atomic, in-memory auto-balloon scan jobs."""

from __future__ import annotations

from threading import Event
from time import monotonic, sleep

from scan_jobs import ScanJobManager


def _wait_for_terminal(
    manager: ScanJobManager,
    job_id: str,
    *,
    timeout: float = 2.0,
) -> dict:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        snapshot = manager.get(job_id)
        if snapshot and snapshot["status"] in {
            "cancelled",
            "succeeded",
            "failed",
        }:
            return snapshot
        sleep(0.01)
    raise AssertionError("scan job did not finish")


def test_result_is_hidden_until_the_complete_job_succeeds() -> None:
    manager = ScanJobManager(max_workers=1)
    started = Event()
    release = Event()

    def work(report):
        report(
            stage="detecting",
            message="Detected candidates",
            percent=25,
            completed=3,
            total=3,
        )
        started.set()
        assert release.wait(1.0)
        report(
            stage="recognizing",
            message="Recognized candidates",
            percent=90,
            completed=3,
            total=3,
        )
        return {"count": 1, "regions": [{"text": "25"}]}

    try:
        initial = manager.submit(work, metadata={"scope_kind": "section"})
        assert initial["result"] is None
        assert started.wait(1.0)
        running = manager.get(initial["job_id"])
        assert running is not None
        assert running["status"] == "running"
        assert running["percent"] == 25
        assert running["result"] is None

        release.set()
        complete = _wait_for_terminal(manager, initial["job_id"])
        assert complete["status"] == "succeeded"
        assert complete["percent"] == 100
        assert complete["result"] == {
            "count": 1,
            "regions": [{"text": "25"}],
        }
        assert complete["metadata"] == {"scope_kind": "section"}
    finally:
        release.set()
        manager.shutdown()


def test_failure_publishes_an_error_but_no_partial_result() -> None:
    manager = ScanJobManager(max_workers=1)

    def work(report):
        report(
            stage="recognizing",
            message="Recognizing object 1 of 2",
            percent=60,
            completed=0,
            total=2,
        )
        raise RuntimeError("synthetic OCR failure")

    try:
        initial = manager.submit(work)
        failed = _wait_for_terminal(manager, initial["job_id"])
        assert failed["status"] == "failed"
        assert failed["error"] == "synthetic OCR failure"
        assert failed["result"] is None
        assert failed["percent"] == 60
    finally:
        manager.shutdown()


def test_running_job_cancels_after_the_current_work_unit_without_result() -> None:
    manager = ScanJobManager(
        max_workers=1,
        heartbeat_interval_seconds=0.01,
    )
    model_call_started = Event()
    model_call_finished = Event()

    def work(report):
        report(
            stage="recognizing",
            message="Running one blocking OCR operation",
            percent=60,
            completed=0,
            total=2,
        )
        model_call_started.set()
        assert model_call_finished.wait(1.0)
        # This progress checkpoint observes the cancellation request and aborts
        # before the synthetic partial result can be returned.
        report(
            stage="recognizing",
            message="OCR operation complete",
            percent=80,
            completed=1,
            total=2,
        )
        return {"count": 1, "regions": [{"text": "25"}]}

    try:
        initial = manager.submit(work)
        assert model_call_started.wait(1.0)

        cancelling = manager.cancel(initial["job_id"])
        assert cancelling is not None
        assert cancelling["status"] == "cancelling"
        assert cancelling["liveness"] == "cancelling"
        assert cancelling["result"] is None

        model_call_finished.set()
        cancelled = _wait_for_terminal(manager, initial["job_id"])
        assert cancelled["status"] == "cancelled"
        assert cancelled["liveness"] == "cancelled"
        assert cancelled["result"] is None
        assert cancelled["error"] is None
        assert cancelled["percent"] == 60
    finally:
        model_call_finished.set()
        manager.shutdown()


def test_queued_job_can_be_cancelled_before_its_worker_starts() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    release_first = Event()
    queued_work_ran = Event()

    def blocking_work(_report):
        first_started.set()
        assert release_first.wait(1.0)
        return {"count": 0, "regions": []}

    def queued_work(_report):
        queued_work_ran.set()
        return {"count": 1, "regions": [{"text": "50"}]}

    try:
        first = manager.submit(blocking_work)
        assert first_started.wait(1.0)
        # supersede=False: this submit exists only to put a job in the queue,
        # and the default would cancel the running one it is queued behind.
        queued = manager.submit(queued_work, supersede=False)
        cancelled = manager.cancel(queued["job_id"])
        assert cancelled is not None
        assert cancelled["status"] == "cancelled"
        assert cancelled["result"] is None

        release_first.set()
        assert _wait_for_terminal(manager, first["job_id"])["status"] == "succeeded"
        sleep(0.05)
        assert not queued_work_ran.is_set()
        assert manager.get(queued["job_id"])["status"] == "cancelled"
    finally:
        release_first.set()
        manager.shutdown()


def test_capacity_status_reports_workers_and_live_job_counts() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    release_first = Event()

    def blocking_work(_report):
        first_started.set()
        assert release_first.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        manager.submit(blocking_work, supersede=False)
        assert first_started.wait(1.0)
        manager.submit(
            lambda _report: {"count": 0, "regions": []},
            supersede=False,
        )

        status = manager.capacity_status()
        assert {
            key: status[key]
            for key in (
                "executor",
                "worker_threads",
                "maximum_concurrent_jobs",
                "running_jobs",
                "queued_jobs",
                "active_jobs",
                "available_worker_slots",
                "scan_duration_samples",
            )
        } == {
            "executor": "thread_pool",
            "worker_threads": 1,
            "maximum_concurrent_jobs": 1,
            "running_jobs": 1,
            "queued_jobs": 1,
            "active_jobs": 2,
            "available_worker_slots": 0,
            "scan_duration_samples": 0,
        }
        assert status["average_queue_wait_seconds"] is not None
        assert status["average_scan_duration_seconds"] is None
        assert status["queue_wait_samples"] == 1
    finally:
        release_first.set()
        manager.shutdown()


def test_a_new_scan_supersedes_the_one_still_running() -> None:
    # One worker, and a whole-page scan runs for minutes. A scan nobody is
    # watching any more must not hold the queue shut against the next one.
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    second_ran = Event()

    def long_work(report):
        first_started.set()
        for step in range(200):
            # Cancellation is observed at a progress checkpoint.
            report(stage="working", message="step", percent=step)
            sleep(0.01)
        return {"count": 0, "regions": []}

    def second_work(_report):
        second_ran.set()
        return {"count": 1, "regions": []}

    try:
        first = manager.submit(long_work)
        assert first_started.wait(1.0)

        second = manager.submit(second_work)

        assert _wait_for_terminal(manager, first["job_id"])["status"] == "cancelled"
        assert _wait_for_terminal(manager, second["job_id"])["status"] == "succeeded"
        assert second_ran.is_set()
    finally:
        manager.shutdown()


def test_a_different_owners_scan_does_not_supersede_running_work() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    release_first = Event()
    second_started = Event()

    def first_work(_report):
        first_started.set()
        assert release_first.wait(1.0)
        return {"count": 0, "regions": []}

    def second_work(_report):
        second_started.set()
        return {"count": 0, "regions": []}

    try:
        first = manager.submit(first_work, owner_id="user-a")
        assert first_started.wait(1.0)
        second = manager.submit(second_work, owner_id="user-b")

        assert manager.get(first["job_id"])["status"] == "running"
        queued = manager.get(second["job_id"])
        assert queued is not None
        assert queued["status"] == "queued"
        assert queued["queue_position"] == 1
        assert queued["queue_depth"] == 1
        assert queued["jobs_ahead"] == 1
        assert not second_started.is_set()

        release_first.set()
        assert _wait_for_terminal(manager, first["job_id"])["status"] == "succeeded"
        assert _wait_for_terminal(manager, second["job_id"])["status"] == "succeeded"
    finally:
        release_first.set()
        manager.shutdown()


def test_same_owner_still_supersedes_abandoned_work() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()

    def first_work(report):
        first_started.set()
        for step in range(100):
            report(stage="working", message="step", percent=step)
            sleep(0.01)
        return {"count": 0, "regions": []}

    try:
        first = manager.submit(first_work, owner_id="user-a")
        assert first_started.wait(1.0)
        second = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-a",
        )

        assert _wait_for_terminal(manager, first["job_id"])["status"] == "cancelled"
        assert _wait_for_terminal(manager, second["job_id"])["status"] == "succeeded"
    finally:
        manager.shutdown()


def test_job_snapshots_and_cancellation_are_owner_scoped() -> None:
    manager = ScanJobManager(max_workers=1)
    started = Event()
    release = Event()

    def work(_report):
        started.set()
        assert release.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        job = manager.submit(work, owner_id="user-a")
        assert started.wait(1.0)

        assert manager.get(job["job_id"], owner_id="user-b") is None
        assert manager.cancel(job["job_id"], owner_id="user-b") is None
        assert manager.get(job["job_id"], owner_id="user-a")["status"] == "running"
    finally:
        release.set()
        manager.shutdown()


def test_queue_positions_follow_fifo_order_across_users() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    release = Event()

    def first_work(_report):
        first_started.set()
        assert release.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        manager.submit(first_work, owner_id="user-a")
        assert first_started.wait(1.0)
        second = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-b",
        )
        third = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-c",
        )

        second_status = manager.get(second["job_id"])
        third_status = manager.get(third["job_id"])
        assert second_status is not None
        assert third_status is not None
        assert second_status["queue_position"] == 1
        assert second_status["jobs_ahead"] == 1
        assert third_status["queue_position"] == 2
        assert third_status["jobs_ahead"] == 2
        assert third_status["queue_depth"] == 2
    finally:
        release.set()
        manager.shutdown()


def test_queue_wait_estimate_uses_recent_scan_duration_and_capacity() -> None:
    manager = ScanJobManager(max_workers=1)
    first_started = Event()
    release = Event()

    def first_work(_report):
        first_started.set()
        assert release.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        manager.submit(first_work, owner_id="user-a")
        assert first_started.wait(1.0)
        with manager._lock:
            manager._scan_duration_history.extend((20.0, 40.0))
            manager._queue_wait_history.clear()
            manager._queue_wait_history.extend((8.0, 12.0))

        queued = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-b",
        )
        status = manager.get(queued["job_id"])

        assert status is not None
        assert status["average_scan_duration_seconds"] == 30
        assert status["average_queue_wait_seconds"] == 10
        assert status["scan_duration_samples"] == 2
        assert status["queue_wait_samples"] == 2
        assert 29 <= status["estimated_queue_wait_seconds"] <= 30
    finally:
        release.set()
        manager.shutdown()


def test_queue_wait_estimate_assigns_jobs_across_multiple_model_slots() -> None:
    manager = ScanJobManager(max_workers=2)
    started = [Event(), Event()]
    release = Event()

    def blocking_work(index: int):
        def work(_report):
            started[index].set()
            assert release.wait(2.0)
            return {"count": 0, "regions": []}

        return work

    try:
        manager.submit(blocking_work(0), owner_id="user-a")
        manager.submit(blocking_work(1), owner_id="user-b")
        assert started[0].wait(1.0)
        assert started[1].wait(1.0)
        with manager._lock:
            manager._scan_duration_history.extend((30.0, 30.0))

        third = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-c",
        )
        fourth = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-d",
        )
        fifth = manager.submit(
            lambda _report: {"count": 0, "regions": []},
            owner_id="user-e",
        )

        third_status = manager.get(third["job_id"])
        fourth_status = manager.get(fourth["job_id"])
        fifth_status = manager.get(fifth["job_id"])
        assert third_status is not None
        assert fourth_status is not None
        assert fifth_status is not None
        assert third_status["queue_position"] == 1
        assert fourth_status["queue_position"] == 2
        assert fifth_status["queue_position"] == 3
        assert 29 <= third_status["estimated_queue_wait_seconds"] <= 30
        assert 29 <= fourth_status["estimated_queue_wait_seconds"] <= 30
        assert 59 <= fifth_status["estimated_queue_wait_seconds"] <= 60
    finally:
        release.set()
        manager.shutdown()


def test_superseding_says_it_is_waiting_rather_than_merely_queued() -> None:
    manager = ScanJobManager(max_workers=1)
    started = Event()
    release = Event()

    def blocking_work(_report):
        started.set()
        release.wait(2.0)
        return {"count": 0, "regions": []}

    try:
        manager.submit(blocking_work)
        assert started.wait(1.0)

        second = manager.submit(lambda _r: {"count": 0, "regions": []})

        assert second["stage"] == "waiting"
        assert "previous scan" in second["message"]
    finally:
        release.set()
        manager.shutdown()


def test_the_first_scan_of_a_session_is_not_marked_as_waiting() -> None:
    manager = ScanJobManager(max_workers=1)
    try:
        # The worker may already have picked it up, so the test is only that
        # it never claims to be waiting on a previous scan.
        first = manager.submit(lambda _r: {"count": 0, "regions": []})
        assert first["stage"] != "waiting"
        assert "previous scan" not in first["message"]
    finally:
        manager.shutdown()


def test_cancel_request_wins_a_race_with_terminal_result_publication() -> None:
    manager = ScanJobManager(max_workers=1)
    work_started = Event()
    release_work = Event()

    def work(_report):
        work_started.set()
        assert release_work.wait(1.0)
        return {"count": 1, "regions": [{"text": "25"}]}

    try:
        initial = manager.submit(work)
        assert work_started.wait(1.0)
        assert manager.cancel(initial["job_id"])["status"] == "cancelling"

        # Simulate the worker reaching terminal publication in the same instant
        # as the cancellation request. The manager must discard the result.
        manager._update(
            initial["job_id"],
            status="succeeded",
            stage="complete",
            message="Scan complete",
            percent=100,
            result={"count": 1, "regions": [{"text": "25"}]},
        )
        raced = manager.get(initial["job_id"])
        assert raced is not None
        assert raced["status"] == "cancelled"
        assert raced["result"] is None

        release_work.set()
        assert _wait_for_terminal(manager, initial["job_id"])["status"] == "cancelled"
    finally:
        release_work.set()
        manager.shutdown()


def test_reported_percentage_never_moves_backwards() -> None:
    manager = ScanJobManager(max_workers=1)
    reported = Event()
    release = Event()

    def work(report):
        report(stage="detecting", message="First", percent=70)
        report(stage="grouping", message="Second", percent=30)
        reported.set()
        assert release.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        initial = manager.submit(work)
        assert reported.wait(1.0)
        running = manager.get(initial["job_id"])
        assert running is not None
        assert running["percent"] == 70
        release.set()
        complete = _wait_for_terminal(manager, initial["job_id"])
        assert complete["status"] == "succeeded"
        assert complete["percent"] == 100
    finally:
        release.set()
        manager.shutdown()


def test_cancel_checkpoint_keeps_other_owners_queued_until_worker_exits() -> None:
    manager = ScanJobManager(max_workers=1)
    entered = Event()
    leave_current_call = Event()
    second_entered = Event()

    def first(report):
        report(stage="detecting", message="YOLO call in progress", percent=10)
        report(check_only=True)
        entered.set()
        assert leave_current_call.wait(2.0)
        report(check_only=True)
        raise AssertionError("cancelled scan continued into the next pass")

    def second(report):
        report(check_only=True)
        second_entered.set()
        return {"count": 1, "regions": [{"text": "5.2"}]}

    try:
        a = manager.submit(first, owner_id="owner-a")["job_id"]
        assert entered.wait(1.0)
        assert manager.get(a, owner_id="owner-a")["stage"] == "detecting"
        b = manager.submit(second, owner_id="owner-b")["job_id"]
        assert manager.get(b, owner_id="owner-b")["status"] == "queued"
        assert manager.get(a, owner_id="owner-b") is None
        assert manager.cancel(a, owner_id="owner-b") is None
        assert manager.cancel(a, owner_id="owner-a")["status"] == "cancelling"
        assert not second_entered.is_set()

        leave_current_call.set()
        assert _wait_for_terminal(manager, a)["status"] == "cancelled"
        assert manager.get(a, owner_id="owner-a")["result"] is None
        assert _wait_for_terminal(manager, b)["status"] == "succeeded"
        assert second_entered.is_set()
    finally:
        leave_current_call.set()
        manager.shutdown()


def test_heartbeat_and_area_aware_liveness_continue_during_blocking_work() -> None:
    manager = ScanJobManager(
        max_workers=1,
        heartbeat_interval_seconds=0.01,
        heartbeat_stale_seconds=1.0,
        long_step_base_seconds=0.02,
        stalled_step_multiplier=2.0,
    )
    started = Event()
    release = Event()

    def work(report):
        report(
            stage="detecting",
            message="Running detection pass 1 of 33",
            percent=7,
            completed=0,
            total=33,
            pass_current=1,
            pass_total=33,
            tile_current=1,
            tile_total=1,
            candidate_count=27,
            operation_label="source contrast",
        )
        started.set()
        assert release.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        initial = manager.submit(
            work,
            metadata={"scope_pixel_area": 1},
        )
        assert started.wait(1.0)
        first = manager.get(initial["job_id"])
        assert first is not None
        first_heartbeat = first["heartbeat_at"]
        with manager._lock:
            manager._jobs[initial["job_id"]].started_at -= 10.0
        timing = manager.get(initial["job_id"])
        assert timing is not None
        assert timing["elapsed_seconds"] >= 10
        # No unit has completed yet, so a multi-hour percent extrapolation is
        # intentionally withheld while the UI says "Calculating estimate".
        assert timing["estimated_remaining_seconds"] is None

        sleep(0.07)
        long_running = manager.get(initial["job_id"])
        assert long_running is not None
        assert long_running["heartbeat_at"] > first_heartbeat
        assert long_running["heartbeat_age_seconds"] == 0
        assert long_running["liveness"] == "long_running"
        assert long_running["pass_current"] == 1
        assert long_running["pass_total"] == 33
        assert long_running["candidate_count"] == 27
        assert long_running["result"] is None

        # Move only the no-forward-progress timestamp beyond the configured
        # threshold. The independently ticking heartbeat remains current.
        with manager._lock:
            manager._jobs[initial["job_id"]].last_progress_at -= 3.0
        slow_progress = manager.get(initial["job_id"])
        assert slow_progress is not None
        assert slow_progress["liveness"] == "slow_progress"
        assert slow_progress["heartbeat_age_seconds"] == 0
        assert slow_progress["progress_age_seconds"] >= 3

        # Only a stale service heartbeat is labelled possibly stalled.
        with manager._lock:
            job = manager._jobs[initial["job_id"]]
            job.heartbeat_at -= 3.0
            possibly_stalled = manager._snapshot(job)
        assert possibly_stalled["liveness"] == "possibly_stalled"

        release.set()
        complete = _wait_for_terminal(manager, initial["job_id"])
        assert complete["liveness"] == "complete"
        assert complete["finished_at"] is not None
    finally:
        release.set()
        manager.shutdown()


def test_eta_uses_completed_units_from_the_current_stage() -> None:
    manager = ScanJobManager(max_workers=1)
    started = Event()
    finish = Event()

    def work(report):
        report(
            stage="detecting",
            message="Running primary detector 1 of 2",
            percent=10,
            completed=0,
            total=2,
            pass_current=1,
            pass_total=2,
        )
        report(
            stage="detecting",
            message="Completed primary detector 1 of 2",
            percent=16,
            completed=1,
            total=2,
            pass_current=1,
            pass_total=2,
        )
        started.set()
        assert finish.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        initial = manager.submit(work)
        assert started.wait(1.0)
        with manager._lock:
            job = manager._jobs[initial["job_id"]]
            job.stage_started_at -= 10.0
            job.started_at -= 100.0

        snapshot = manager.get(initial["job_id"])
        assert snapshot is not None
        # One comparable unit took about ten seconds and one remains. The old
        # global-percent formula would incorrectly project several minutes.
        assert 9 <= snapshot["estimated_remaining_seconds"] <= 11

        finish.set()
        complete = _wait_for_terminal(manager, initial["job_id"])
        assert complete["status"] == "succeeded"
    finally:
        finish.set()
        manager.shutdown()


def test_debug_overlay_is_visible_during_work_without_partial_results() -> None:
    manager = ScanJobManager(max_workers=1)
    started = Event()
    finish = Event()
    overlay = {
        "enabled": True,
        "page_width": 100,
        "page_height": 60,
        "scope_kind": "page",
        "table_masks": [{"x": 70, "y": 0, "width": 30, "height": 60}],
        "panels": [],
        "overlaps": [],
        "candidates": [],
    }

    def work(report):
        report(
            stage="layout",
            message="Layout ready",
            percent=8,
            overlay=overlay,
        )
        started.set()
        assert finish.wait(1.0)
        return {"count": 0, "regions": []}

    try:
        initial = manager.submit(work)
        assert started.wait(1.0)
        running = manager.get(initial["job_id"])
        assert running is not None
        assert running["overlay"] == overlay
        assert running["result"] is None

        finish.set()
        complete = _wait_for_terminal(manager, initial["job_id"])
        assert complete["overlay"] == overlay
        assert complete["result"] == {"count": 0, "regions": []}
    finally:
        finish.set()
        manager.shutdown()
