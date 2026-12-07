"""DEBUG_DUMP=1 writes each detector-scan stage to its own files."""

from __future__ import annotations

import json

from PIL import Image

from scan_debug import ScanDump


def _write_stages(dump: ScanDump) -> None:
    page = Image.new("RGB", (200, 100), "white")
    dump.image("page_input", page)
    dump.boxes("page_yolo", page, [{"bbox": {"x": 10, "y": 10, "width": 50, "height": 20}, "label": "dimension 0.9"}])
    dump.boxes("final", page, [{"bbox": (10, 10, 50, 20), "state": "eligible", "text": "Ø12"}])


def test_nothing_is_written_when_the_dump_is_off(tmp_path, monkeypatch):
    monkeypatch.delenv("DEBUG_DUMP", raising=False)
    dump = ScanDump(root=tmp_path)
    _write_stages(dump)
    assert not dump.active and dump.finalize() is None
    assert list(tmp_path.iterdir()) == []


def test_each_stage_gets_numbered_files_and_an_index(tmp_path, monkeypatch):
    monkeypatch.setenv("DEBUG_DUMP", "1")
    dump = ScanDump(root=tmp_path)
    _write_stages(dump)
    folder = tmp_path / dump.finalize().rsplit("/", 1)[-1]
    names = sorted(p.name for p in folder.iterdir() if p.name[0].isdigit())
    assert names[:5] == ["01_page_input.png", "02_page_yolo.png", "03_page_yolo.json", "04_final.png", "05_final.json"]
    assert json.loads((folder / "05_final.json").read_text())[0]["text"] == "Ø12"
    assert json.loads((folder / "steps.json").read_text())["order"][0] == "01_page_input.png"
