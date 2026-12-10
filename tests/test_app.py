# SPDX-License-Identifier: AGPL-3.0-only
"""HTTP surface: response shape, refusals, /source and /health. A fake detector stands in for the model."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

import main
from detector import PARTS, PartHit, Verdict


class FakeDetector:
    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        self.calls = 0

    def detect(self, image, threshold, part_thresholds=None):
        self.calls += 1
        self.part_thresholds = part_thresholds
        assert image.ndim == 3
        return self.verdict


def blank_jpeg(width: int = 64, height: int = 48) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def client(monkeypatch):
    fake = FakeDetector(Verdict(True, 0.8123))
    monkeypatch.setattr(main.state, "detector", fake)
    with TestClient(main.app) as c:
        c.fake = fake
        yield c


def test_detect_returns_only_the_verdict(client):
    r = client.post("/detect", content=blank_jpeg(), headers={"content-type": "image/jpeg"})
    assert r.status_code == 200
    assert r.json() == {"exposedGenitaliaLikely": True, "score": 0.8123, "parts": []}


def test_detect_returns_the_exposed_parts_and_passes_the_per_part_thresholds(client):
    client.fake.verdict = Verdict(True, 0.9, (PartHit("maleGenitalia", 0.9), PartHit("buttocks", 0.71)))
    r = client.post("/detect", content=blank_jpeg(), headers={"content-type": "image/jpeg"})
    assert r.status_code == 200
    assert r.json() == {
        "exposedGenitaliaLikely": True,
        "score": 0.9,
        "parts": [{"part": "maleGenitalia", "score": 0.9}, {"part": "buttocks", "score": 0.71}],
    }
    assert client.fake.part_thresholds == main.PART_THRESHOLDS
    assert set(main.PART_THRESHOLDS) == set(PARTS)


def test_part_thresholds_read_their_env_and_default_to_the_global_threshold(monkeypatch):
    import importlib

    monkeypatch.setenv("NUDITY_THRESHOLD", "0.4")
    monkeypatch.setenv("NUDITY_THRESHOLD_BUTTOCKS", "0.8")
    monkeypatch.setenv("NUDITY_THRESHOLD_ANUS", "not a number")
    try:
        reloaded = importlib.reload(main)
        assert reloaded.PART_THRESHOLDS == {
            "maleGenitalia": 0.4,
            "femaleGenitalia": 0.4,
            "femaleBreasts": 0.4,
            "buttocks": 0.8,
            "anus": 0.4,
        }
    finally:
        monkeypatch.undo()
        importlib.reload(main)


def test_detect_refuses_a_body_over_the_byte_cap(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 1024)
    r = client.post("/detect", content=b"\xff" * 2048, headers={"content-type": "image/jpeg"})
    assert r.status_code == 413
    assert r.json() == {"error": "payload_too_large"}
    assert client.fake.calls == 0


def test_detect_refuses_a_streamed_body_over_the_byte_cap(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BYTES", 1024)

    def chunks():
        for _ in range(4):
            yield b"\x00" * 512

    r = client.post("/detect", content=chunks(), headers={"content-type": "image/jpeg"})
    assert r.status_code == 413
    assert client.fake.calls == 0


def test_detect_refuses_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_PIXELS", 100)
    r = client.post("/detect", content=blank_jpeg(64, 48))
    assert r.status_code == 413
    assert r.json() == {"error": "image_too_large"}


def test_detect_refuses_garbage_and_empty(client):
    assert client.post("/detect", content=b"hello").json() == {"error": "invalid_image"}
    r = client.post("/detect", content=b"")
    assert r.status_code == 400
    assert r.json() == {"error": "empty_body"}


def test_source_reports_the_configured_url(client, monkeypatch):
    assert client.get("/source").json() == {"source": "", "license": "AGPL-3.0-only"}
    monkeypatch.setattr(main, "SOURCE_URL", "https://example.invalid/nudity-detection")
    assert client.get("/source").json()["source"] == "https://example.invalid/nudity-detection"


def test_health_and_unknown_routes(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/detect").status_code == 405
    assert client.get("/metrics").status_code == 404


def test_health_is_503_without_a_model(monkeypatch):
    monkeypatch.setattr(main.state, "detector", None)
    c = TestClient(main.app)  # no lifespan: the model is not loaded
    assert c.get("/health").status_code == 503
    assert c.post("/detect", content=blank_jpeg()).status_code == 503
