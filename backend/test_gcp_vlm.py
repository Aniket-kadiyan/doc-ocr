"""Starting the Google Cloud VLM server on the first read."""

import subprocess
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import gcp_vlm
import main
import reference_vlm
import vlm_reader

_OPENED = "POC_ACCESS_READY\nAPI base URL: http://203.0.113.5:8080/v1\n"


@pytest.fixture
def cloud(monkeypatch):
    """A stopped VM behind a fake gcloud; what was done to it, in order."""

    done: list[str] = []
    scripts = {gcp_vlm.start_script(model): model for model in gcp_vlm.MODELS}
    monkeypatch.setattr(gcp_vlm, "_endpoint", None)
    monkeypatch.setattr(gcp_vlm, "_check_after", 0.0)
    monkeypatch.setattr(gcp_vlm, "_selected", "gemma")
    monkeypatch.setattr(vlm_reader, "_last_call_ok", None)
    monkeypatch.setattr(gcp_vlm.poc, "GCLOUD", "gcloud")
    monkeypatch.setattr(gcp_vlm.poc, "vm_info", lambda: {"status": "TERMINATED"})
    monkeypatch.setattr(gcp_vlm.poc, "cli", lambda *args, **_: done.append(args[1]))
    monkeypatch.setattr(
        gcp_vlm.poc, "ssh", lambda script: done.append(scripts.get(script, "ssh"))
    )

    def run(command, **_):
        done.append(command[-1])
        return subprocess.CompletedProcess(command, 0, _OPENED, "")

    monkeypatch.setattr(gcp_vlm.subprocess, "run", run)
    monkeypatch.setenv("OCR_VLM_AUTOSTART", "gcp")
    monkeypatch.setenv("OCR_VLM_READ_ENABLED", "1")
    monkeypatch.setenv("OCR_VLM_API_KEY", "k")
    monkeypatch.setenv("OCR_VLM_BASE_URL", "http://elsewhere/v1")
    return done


def test_the_first_read_starts_the_server_and_later_ones_reuse_it(cloud) -> None:
    config = vlm_reader.current()

    assert (config.base_url, config.model) == ("http://203.0.113.5:8080/v1", "gemma-gdt")
    assert cloud == ["start", "ssh", "gemma", "open"]
    assert reference_vlm.connection().base_url == config.base_url
    assert len(cloud) == 4


def test_a_server_that_went_away_is_started_again(cloud, monkeypatch) -> None:
    vlm_reader.current()
    monkeypatch.setattr(gcp_vlm, "_check_after", 0.0)
    monkeypatch.setattr(gcp_vlm, "_answers", lambda url: False)
    vlm_reader.current()
    assert cloud.count("open") == 2


def test_a_failed_start_leaves_reading_to_paddle_and_is_not_retried_at_once(cloud, monkeypatch) -> None:
    tries = []

    def fail():
        tries.append(1)
        raise gcp_vlm.poc.Problem("not signed in")

    monkeypatch.setattr(gcp_vlm.poc, "vm_info", fail)
    assert not vlm_reader.enabled()
    assert reference_vlm.connection() is None
    assert len(tries) == 1


@pytest.mark.parametrize("base_url", ["", "https://api.groq.com/openai/v1"])
def test_google_cloud_is_the_default_and_replaces_groq(cloud, monkeypatch, base_url) -> None:
    monkeypatch.delenv("OCR_VLM_AUTOSTART")
    monkeypatch.setenv("OCR_VLM_BASE_URL", base_url)
    assert vlm_reader.current().base_url == "http://203.0.113.5:8080/v1"
    assert reference_vlm.connection().base_url == "http://203.0.113.5:8080/v1"


def test_another_server_is_used_without_starting_ours(cloud, monkeypatch) -> None:
    monkeypatch.delenv("OCR_VLM_AUTOSTART")
    monkeypatch.setenv("OCR_VLM_MODEL", "m")
    assert vlm_reader.current().base_url == "http://elsewhere/v1"
    assert cloud == []


def test_the_status_follows_the_server_and_never_starts_it(cloud, monkeypatch) -> None:
    def state() -> str:
        return vlm_reader.runtime_status()["state"]

    assert state() == "standby"
    assert cloud == []

    during = []
    monkeypatch.setattr(gcp_vlm.poc, "vm_info", lambda: during.append(state()) or {"status": "RUNNING"})
    vlm_reader.current()
    assert during == ["starting"]
    assert state() == "standby"  # up, but nothing read yet
    monkeypatch.setattr(vlm_reader, "_last_call_ok", True)
    assert state() == "running"
    monkeypatch.setattr(vlm_reader, "_last_call_ok", False)
    assert state() == "unavailable"
    monkeypatch.delenv("OCR_VLM_READ_ENABLED")
    assert state() == "off"


def test_the_status_says_when_the_server_did_not_start(cloud, monkeypatch) -> None:
    def fail():
        raise gcp_vlm.poc.Problem("not signed in")

    monkeypatch.setattr(gcp_vlm.poc, "vm_info", fail)
    assert vlm_reader.current() is None
    assert vlm_reader.runtime_status()["state"] == "unavailable"


def test_choosing_the_other_model_replaces_the_one_loaded(cloud) -> None:
    vlm_reader.current()
    vlm_reader.choose("qwen")
    assert gcp_vlm.state() != "ready"

    assert vlm_reader.current().model == "qwen-gdt"
    assert cloud[-2:] == ["qwen", "open"]
    assert vlm_reader.runtime_status()["model"] == "qwen"
    vlm_reader.current()
    assert cloud.count("qwen") == 1


def test_the_model_is_switched_over_http_but_not_under_a_running_scan(cloud, monkeypatch) -> None:
    started = []
    monkeypatch.setattr(main, "Thread", lambda target, daemon: SimpleNamespace(start=lambda: started.append(target)))
    monkeypatch.setattr(main.callout_detector, "available", lambda: True)
    active = {"active_jobs": 1}
    monkeypatch.setattr(main, "_get_scan_job_manager", lambda: SimpleNamespace(capacity_status=lambda: active))

    with pytest.raises(HTTPException) as refused:
        main.choose_ocr_model(main.RuntimeModelRequest(model="qwen"))
    assert refused.value.status_code == 409
    assert gcp_vlm.selected() == "gemma"

    active["active_jobs"] = 0
    with pytest.raises(HTTPException):
        main.choose_ocr_model(main.RuntimeModelRequest(model="other"))
    assert main.choose_ocr_model(main.RuntimeModelRequest(model="qwen"))["model"] == "qwen"
    assert started == [gcp_vlm.endpoint]
