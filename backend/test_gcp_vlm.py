"""Starting the Google Cloud VLM server on the first read."""

import subprocess

import pytest

import gcp_vlm
import reference_vlm
import vlm_reader

_OPENED = "POC_ACCESS_READY\nAPI base URL: http://203.0.113.5:8080/v1\nModel: qwen-gdt\n"


@pytest.fixture
def cloud(monkeypatch):
    """A stopped VM behind a fake gcloud; what was done to it, in order."""

    done: list[str] = []
    monkeypatch.setattr(gcp_vlm, "_endpoint", None)
    monkeypatch.setattr(gcp_vlm, "_check_after", 0.0)
    monkeypatch.setattr(vlm_reader, "_last_call_ok", None)
    monkeypatch.setattr(gcp_vlm.poc, "GCLOUD", "gcloud")
    monkeypatch.setattr(gcp_vlm.poc, "vm_info", lambda: {"status": "TERMINATED"})
    monkeypatch.setattr(gcp_vlm.poc, "cli", lambda *args, **_: done.append(args[1]))
    monkeypatch.setattr(
        gcp_vlm.poc, "ssh", lambda script: done.append("model" if script == gcp_vlm._START_MODEL else "ssh")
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

    assert (config.base_url, config.model) == ("http://203.0.113.5:8080/v1", "qwen-gdt")
    assert cloud == ["start", "ssh", "model", "open"]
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
