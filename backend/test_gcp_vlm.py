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


def test_without_the_switch_nothing_is_started(cloud, monkeypatch) -> None:
    monkeypatch.delenv("OCR_VLM_AUTOSTART")
    assert vlm_reader.current().base_url == "http://elsewhere/v1"
    assert cloud == []
