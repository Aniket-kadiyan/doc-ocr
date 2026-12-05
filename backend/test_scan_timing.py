from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import run_report
from scan_timing import ScanSummary, write_summary


def test_one_summary_keeps_shared_batch_and_individual_object_timings():
    report = run_report.RunReport("scan-job", "test-job", "Test scan")
    report.route = "YOLO + PaddleOCR"
    report.gpu_samples = [{"device_index": 0, "average_percent": 47.5, "samples": 2}]

    def zoom():
        with run_report.trace_span("YOLO zoom detection"):
            run_report.record_model_call(
                "callout_detector", model="YOLO OBB", device="CPU",
                waited_seconds=0.01, active_seconds=0.2,
            )

    with run_report.activate(report), ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(copy_context().run, zoom)
        with run_report.trace_span("Page batch OCR", first_object=1, object_count=3):
            with run_report.model_identity("PP-OCRv6_medium_rec", "gpu:0"):
                run_report.record_model_call(
                    "text_recognizer", waited_seconds=0.0, active_seconds=0.04
                )
        with run_report.trace_span("Page object processing", first_object=2, object_count=1):
            with run_report.model_identity("PaddleOCR pipeline", "gpu:0"):
                run_report.record_model_call(
                    "paddleocr_pipeline", waited_seconds=0.0, active_seconds=0.015
                )
        future.result()

    summary = ScanSummary(
        scope="page", status="succeeded", balloons=2, job_ids=[],
        steps=[
            {"step": "render", "ms": 30},
            {"step": "submit", "ms": 40},
            {"step": "wait", "ms": 350},
            {"step": "save", "ms": 15},
        ],
    )
    with patch("scan_timing.emit_scan_timing") as emit:
        write_summary(summary, [{**report.timing_snapshot(), "page": 1, "queue_ms": 1, "detected": 3}])
        emit.assert_called_once()
    text, payload = emit.call_args.args
    assert "3 detected | 2 balloons | 435 ms" in text
    assert "YOLO OBB [CPU] 1x 200 ms" in text
    assert "GPU 0 47.5% device-wide (2 samples)" in text
    assert "object processing" not in text
    job = payload["jobs"][0]
    assert [(span["first_object"], span["object_count"]) for span in job["objects_and_batches"]] == [(1, 3), (2, 1)]
    assert job["models"] == sorted(job["models"], key=lambda call: call["start_ms"])
    batch = next(call for call in job["models"] if call["operation"] == "text_recognizer")
    assert (batch["first_object"], batch["object_count"], batch["active_ms"]) == (1, 3, 40)
