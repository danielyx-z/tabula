"""Queue wait estimate and the new Advanced options."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from webapp import job_queue  # noqa: E402


def test_queued_take_gets_an_eta_and_the_running_one_does_not(tmp_path) -> None:
    release = threading.Event()

    def slow() -> dict:
        release.wait(5)
        return {}

    queue = job_queue.JobQueue(max_waiting=2)
    first = queue.submit("a" * 32, tmp_path / "a", slow)
    for _ in range(100):  # let the worker claim the first take
        if queue.status("a" * 32)["state"] == "running":
            break
        time.sleep(0.02)
    second = queue.submit("b" * 32, tmp_path / "b", slow)
    third = queue.submit("c" * 32, tmp_path / "c", slow)
    release.set()

    assert queue.status("a" * 32)["eta_seconds"] is None
    assert second["queue_position"] == 1 and third["queue_position"] == 2
    assert second["eta_seconds"] is not None and second["eta_seconds"] >= 10
    assert third["eta_seconds"] > second["eta_seconds"]  # one more take ahead


def test_eta_uses_recent_durations() -> None:
    queue = job_queue.JobQueue()
    assert queue._average_locked() == job_queue.DEFAULT_JOB_SECONDS
    queue._durations.extend([30.0, 50.0])
    assert queue._average_locked() == 40.0


def test_strum_choice_is_validated() -> None:
    from webapp.server import _parse_strum

    assert _parse_strum("") == "normal"
    assert _parse_strum("HIGH") == "high"
    with pytest.raises(ValueError):
        _parse_strum("loud")


def test_strum_presets_get_stricter_from_high_to_low() -> None:
    from tabfeatures.strum import PRESETS

    high, normal, low = PRESETS["high"], PRESETS["normal"], PRESETS["low"]
    assert high[0] < normal[0] < low[0]
    assert high[1] < normal[1] < low[1]
    assert high[2] < normal[2] < low[2]


def test_status_and_conversion_routes_are_registered() -> None:
    """The page polls /status.json to learn a take finished; losing it hangs every take."""
    from webapp.server import app

    paths = {route.path for route in app.routes}
    for path in (
        "/api/convert",
        "/api/jobs/{job_id}/status.json",
        "/api/jobs/{job_id}/{name}",
        "/api/gpu",
        "/api/health",
    ):
        assert path in paths, path
