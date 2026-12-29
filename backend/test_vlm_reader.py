"""The VLM reading experiment: off by default, and on, it takes over the reads."""

import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

import callout_detector
import vlm_reader
import yolo_scan
from callout_detector import Detection

_LAYOUT = lambda: SimpleNamespace(table_masks=(), border=None)  # noqa: E731
_CONFIG = vlm_reader.VlmConfig(api_key="k", model="m", base_url="http://unused")


class _Pipeline:
    """Stands in for OcrPipeline; records which of its readers were used."""

    def __init__(self, frames: list[dict] = ()) -> None:
        self.frames = list(frames)
        self.batch_reads = 0
        self.stacked_reads = 0

    def _recognize_page_batch(self, crops: list[Image.Image], *, batch_size: int) -> list[dict[str, Any]]:
        self.batch_reads += len(crops)
        return [{"text": "12.5", "confidence": 0.9, "engine": "paddleocr"} for _ in crops]

    def _stacked_deviation_read(self, crop: Image.Image, res: dict[str, Any]) -> str | None:
        self.stacked_reads += 1
        return None

    def _run_text_detector(self, image: Image.Image) -> list[tuple[float, float, float, float, float]]:
        return [(0, 0, image.width, image.height, 0.9)]

    def _predict_text_recognition(self, images: list[Image.Image], *, batch_size: int) -> list[tuple[str, float]]:
        return [("", 0.0) for _ in images]

    def _frame_regions(self, image: Image.Image, *, boxes=None) -> list[dict]:
        return self.frames


@pytest.fixture(autouse=True)
def _off_afterwards(monkeypatch):
    monkeypatch.delenv("OCR_VLM_READ_ENABLED", raising=False)
    yield
    vlm_reader.use(None)
    vlm_reader.take_calls()


def _scan(monkeypatch, pipeline: _Pipeline, replies: dict[int, str]) -> dict[str, Any]:
    """A scan of three boxes whose crops the model answers by crop width."""

    monkeypatch.setattr(
        callout_detector,
        "detect",
        lambda image: [Detection("dimension", 0.9, cx=100 + 80 * i, cy=50, width=w, height=12, angle=0.0)
                       for i, w in enumerate(replies)],
    )

    def ask(config, prompt, images, *, max_tokens):
        reply = replies[images[0].width]
        if reply == "FAIL":
            raise vlm_reader.VlmError("rate limited")
        return reply

    monkeypatch.setattr(vlm_reader, "_ask", ask)
    return yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)


def test_the_experiment_is_off_unless_switched_on(monkeypatch) -> None:
    assert not vlm_reader.enabled()
    monkeypatch.setenv("OCR_VLM_READ_ENABLED", "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert not vlm_reader.enabled()
    monkeypatch.setenv("OCR_VLM_API_KEY", "k")
    monkeypatch.setenv("OCR_VLM_BASE_URL", "http://ours/v1")
    assert not vlm_reader.enabled()  # no model named
    monkeypatch.setenv("OCR_VLM_MODEL", "m")
    assert vlm_reader.current().model == "m"


def test_the_model_reads_the_values_and_no_re_read_follows(monkeypatch) -> None:
    vlm_reader.use(_CONFIG)
    pipeline = _Pipeline()

    result = _scan(monkeypatch, pipeline, {40: "Ø5.27 +0.01/0", 41: "NONE", 42: "R2 ± 0.2"})

    assert [r["text"] for r in result["regions"]] == ["Ø5.27 +0.01/0", "R2 ± 0.2"]
    assert {r["engine"] for r in result["regions"]} == {"callout-detector+vlm:m"}
    assert result["regions"][0]["type"] == "diameter"
    assert pipeline.batch_reads == 0 and pipeline.stacked_reads == 0


def test_a_failed_call_falls_back_to_the_recogniser_for_that_crop(monkeypatch) -> None:
    vlm_reader.use(_CONFIG)
    pipeline = _Pipeline()

    result = _scan(monkeypatch, pipeline, {40: "Ø8", 41: "FAIL"})

    assert [r["text"] for r in result["regions"]] == ["Ø8", "12.5"]
    assert pipeline.batch_reads == 1


def test_a_character_the_model_could_not_read_sends_the_value_to_review(monkeypatch) -> None:
    vlm_reader.use(_CONFIG)
    monkeypatch.setattr(vlm_reader, "_ask", lambda *a, **k: "1?.5")

    read = vlm_reader.read_values(_Pipeline(), [Image.new("RGB", (40, 12), "white")], [True])[0]

    assert read["confidence"] == vlm_reader.UNSURE_READ


def test_an_unsettled_crop_is_shown_both_ways_up(monkeypatch) -> None:
    vlm_reader.use(_CONFIG)
    seen = []
    monkeypatch.setattr(vlm_reader, "_ask", lambda config, prompt, images, **k: seen.append(len(images)) or "8")

    vlm_reader.read_values(_Pipeline(), [Image.new("RGB", (40, 12), "white")] * 2, [True, False])

    assert sorted(seen) == [1, 2]


def _frame() -> dict[str, Any]:
    return {
        "bbox": {"x": 10, "y": 10, "width": 120, "height": 20},
        "text": "? 0.3",
        "subtype": "Feature Control Frame",
        "label": "GD&T Feature Control Frame",
        "needs_review": True,
        "review_reason": "the geometric characteristic symbol is uncertain",
        "engine": "gdt",
        "gdt": {"frames": []},
    }


def test_a_frame_is_re_read_into_the_balloon_text(monkeypatch) -> None:
    vlm_reader.use(_CONFIG)
    reply = {"rows": [{"characteristic": "position", "diameter": True, "tolerance": "0.30",
                       "modifiers": ["M"], "datums": ["A", "B(M)"]}]}
    monkeypatch.setattr(vlm_reader, "_ask", lambda *a, **k: "```json\n" + json.dumps(reply) + "\n```")
    frame = _frame()

    vlm_reader.read_frames(Image.new("RGB", (200, 60), "white"), [frame])

    assert frame["text"] == "⌖ Ø0.30 Ⓜ A BⓂ"
    assert frame["label"] == "GD&T Position" and frame["needs_review"] is False
    assert frame["engine"] == "gdt+vlm:m"


@pytest.mark.parametrize(
    "reply",
    ['{"rows": []}', '{"rows": [{"characteristic": null, "tolerance": "0.3"}]}', "not json"],
)
def test_a_frame_the_model_cannot_read_keeps_the_template_read(monkeypatch, reply) -> None:
    vlm_reader.use(_CONFIG)
    monkeypatch.setattr(vlm_reader, "_ask", lambda *a, **k: reply)
    frame = _frame()

    vlm_reader.read_frames(Image.new("RGB", (200, 60), "white"), [frame])

    assert frame == _frame()


@pytest.mark.parametrize("status", [429, 408])
def test_a_request_is_retried_past_a_rate_limit_or_stalled_upload_and_its_thinking_dropped(status) -> None:
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(body)
            if len(requests) == 1:
                self.send_response(status)
                self.send_header("retry-after", "0.01")
                self.end_headers()
                return
            reply = {"choices": [{"message": {"content": "<think>hm</think>\n12.5"}}],
                     "usage": {"prompt_tokens": 300, "completion_tokens": 4}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        config = vlm_reader.VlmConfig(
            api_key="k", model="m", base_url=f"http://127.0.0.1:{server.server_port}",
            extra_body={"reasoning_effort": "none"},
        )
        reply = vlm_reader._ask(config, "read", [Image.new("RGB", (40, 12), "white")], max_tokens=10)
    finally:
        server.shutdown()

    assert reply == "12.5"
    assert requests[1]["reasoning_effort"] == "none"
    assert requests[1]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    (call,) = vlm_reader.take_calls()
    assert call["ok"] and call["attempts"] == 2 and call["prompt_tokens"] == 300


def test_a_connection_dropped_during_an_error_reply_is_retried(monkeypatch) -> None:
    class Dropped(io.BytesIO):
        def read(self, *args: Any) -> bytes:
            raise ConnectionResetError(54, "Connection reset by peer")

    replies = [
        urllib.error.HTTPError("http://x", 408, "Request Timeout", {"retry-after": "0.01"}, Dropped()),
        io.BytesIO(b'{"choices": [{"message": {"content": "12.5"}}]}'),
    ]

    def urlopen(*args: Any, **kwargs: Any) -> io.BytesIO:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(vlm_reader.urllib.request, "urlopen", urlopen)

    assert vlm_reader._ask(_CONFIG, "read", [Image.new("RGB", (40, 12), "white")], max_tokens=10) == "12.5"


@pytest.mark.parametrize(
    ("ways", "replies", "images"),
    [
        ([("35.64", 0.98), ("t9.5E", 0.4)], ["Ø35.64 +0.06"], [1]),  # clearly this way up
        ([("35.64", 0.98), ("t9.5E", 0.4)], ["Ø95.46", "Ø35.64"], [1, 2]),  # the readers disagree
        ([("35.64", 0.95), ("35.64", 0.94)], ["Ø35.64"], [2]),  # either way reads as well
        ([("90", 1.0), ("06", 0.8)], ["90"], [2]),  # reads upside down too
        ([("※R7", 0.99), ("7", 0.4)], ["R7", "※R7"], [1, 2]),  # the mark was lost
    ],
)
def test_gemma_is_shown_one_image_when_paddle_knows_the_way_up(monkeypatch, ways, replies, images) -> None:
    pipeline = SimpleNamespace(
        _run_text_detector=lambda image: [], _predict_text_recognition=lambda crops, batch_size: ways
    )
    vlm_reader.use(vlm_reader.VlmConfig(api_key="k", model="gemma-gdt", base_url="http://unused"))
    sent, left = [], list(replies)
    monkeypatch.setattr(
        vlm_reader, "_ask", lambda config, prompt, shown, **k: sent.append(len(shown)) or left.pop(0)
    )

    (read,) = vlm_reader.read_values(pipeline, [Image.new("RGB", (40, 12), "white")], [False])

    assert sent == images and read["text"] == replies[-1]
