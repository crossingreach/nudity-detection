# SPDX-License-Identifier: AGPL-3.0-only
"""The REAL pinned model on synthetic images (blank / noise / gradient; never real imagery), with networking blocked."""

from __future__ import annotations

import os
import socket

import cv2
import numpy as np
import pytest

from detector import NudityDetector, decode_image

MODEL = os.environ.get("NUDITY_MODEL_PATH", "/app/models/320n.onnx")
SHA = os.environ.get("NUDITY_MODEL_SHA256", "")

pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="model only present in the image")


@pytest.fixture
def no_network(monkeypatch):
    """Any socket connect / DNS lookup during load or inference fails the test."""

    def refuse(*_a, **_k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def synthetic(kind: str) -> bytes:
    rng = np.random.default_rng(7)
    if kind == "black":
        mat = np.zeros((480, 640, 3), np.uint8)
    elif kind == "white":
        mat = np.full((640, 480, 3), 255, np.uint8)
    elif kind == "noise":
        mat = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    else:
        mat = np.tile(np.linspace(0, 255, 512, dtype=np.uint8), (256, 1))
        mat = cv2.cvtColor(mat, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", mat)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("kind", ["black", "white", "noise", "gradient"])
def test_real_model_finds_nothing_on_synthetic_images(no_network, kind):
    detector = NudityDetector.load(MODEL, SHA)
    verdict = detector.detect(decode_image(synthetic(kind), 40_000_000), threshold=0.5)
    assert verdict.exposed_genitalia_likely is False
    assert 0.0 <= verdict.score < 0.5
    assert set(verdict.to_json()) == {"exposedGenitaliaLikely", "score", "parts"}
    assert verdict.parts == ()
