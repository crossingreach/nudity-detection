# SPDX-License-Identifier: AGPL-3.0-only
"""Class mapping and input limits, with FAKE model outputs and synthetic images only (no real imagery)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from detector import GENITAL_CLASSES, PART_CLASSES, PARTS, ImageRejected, NudityDetector, decode_image, summarize

# NudeNet 3.4.2 label order (nudenet.nudenet.__labels); the fake outputs below index into it.
LABELS = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]


def png(width: int, height: int, value: int = 0, channels: int = 3) -> bytes:
    shape = (height, width) if channels == 1 else (height, width, channels)
    ok, buf = cv2.imencode(".png", np.full(shape, value, np.uint8))
    assert ok
    return buf.tobytes()


class _Input:
    name = "images"


class FakeSession:
    """Stands in for ONNX Runtime: returns a (1, 4 + 18, 2100) YOLOv8 tensor with chosen class scores."""

    def __init__(self, hits: dict[str, float]) -> None:
        out = np.zeros((1, 4 + len(LABELS), 2100), np.float32)
        for row, (label, score) in enumerate(hits.items()):
            # cx, cy, w, h in model pixels; separate boxes, so NudeNet's class-agnostic NMS keeps each one
            out[0, 0:4, row] = [40.0 + 80.0 * row, 160.0, 40.0, 40.0]
            out[0, 4 + LABELS.index(label), row] = score
        self._out = out
        self.calls = 0

    def get_inputs(self):
        return [_Input()]

    def run(self, _names, feed):
        self.calls += 1
        assert feed["images"].shape == (1, 3, 320, 320)
        return [self._out]


def test_labels_match_the_pinned_library():
    from nudenet import nudenet as lib

    assert getattr(lib, "__labels") == LABELS
    assert GENITAL_CLASSES <= set(LABELS)


@pytest.mark.parametrize(
    "detections,likely,score",
    [
        ([], False, 0.0),
        ([{"class": "FEMALE_GENITALIA_EXPOSED", "score": 0.81}], True, 0.81),
        ([{"class": "MALE_GENITALIA_EXPOSED", "score": 0.5}], True, 0.5),
        ([{"class": "ANUS_EXPOSED", "score": 0.49}], False, 0.49),
        # Breasts, buttocks and covered classes never count, however confident (decision (i)).
        ([{"class": "FEMALE_BREAST_EXPOSED", "score": 0.99}, {"class": "BUTTOCKS_EXPOSED", "score": 0.97}], False, 0.0),
        ([{"class": "FEMALE_GENITALIA_COVERED", "score": 0.99}], False, 0.0),
        ([{"class": "BUTTOCKS_EXPOSED", "score": 0.9}, {"class": "ANUS_EXPOSED", "score": 0.7}], True, 0.7),
    ],
)
def test_summarize_counts_only_genital_classes(detections, likely, score):
    v = summarize(detections, threshold=0.5)
    assert v.exposed_genitalia_likely is likely
    assert v.score == pytest.approx(score)
    assert set(v.to_json()) == {"exposedGenitaliaLikely", "score", "parts"}


def _parts(v):
    return [(p["part"], p["score"]) for p in v.to_json()["parts"]]


def test_part_mapping_covers_exactly_the_five_exposed_classes():
    assert set(PART_CLASSES) == {
        "MALE_GENITALIA_EXPOSED",
        "FEMALE_GENITALIA_EXPOSED",
        "FEMALE_BREAST_EXPOSED",
        "BUTTOCKS_EXPOSED",
        "ANUS_EXPOSED",
    }
    assert set(PART_CLASSES.values()) == set(PARTS)
    assert all(label.endswith("_EXPOSED") for label in PART_CLASSES)
    assert set(PART_CLASSES) <= set(LABELS)


@pytest.mark.parametrize(
    "label,part",
    [
        ("MALE_GENITALIA_EXPOSED", "maleGenitalia"),
        ("FEMALE_GENITALIA_EXPOSED", "femaleGenitalia"),
        ("FEMALE_BREAST_EXPOSED", "femaleBreasts"),
        ("BUTTOCKS_EXPOSED", "buttocks"),
        ("ANUS_EXPOSED", "anus"),
    ],
)
def test_each_exposed_class_maps_to_its_part(label, part):
    assert _parts(summarize([{"class": label, "score": 0.77}], threshold=0.5)) == [(part, 0.77)]


@pytest.mark.parametrize("label", [lbl for lbl in LABELS if not lbl.endswith("_EXPOSED")] + ["MALE_BREAST_EXPOSED"])
def test_covered_and_other_classes_are_never_reported_however_confident(label):
    v = summarize([{"class": label, "score": 0.99}], threshold=0.01, part_thresholds={p: 0.01 for p in PARTS})
    assert v.to_json() == {"exposedGenitaliaLikely": False, "score": 0.0, "parts": []}


def test_every_covered_class_together_reports_nothing():
    covered = [{"class": lbl, "score": 0.99} for lbl in LABELS if lbl.endswith("_COVERED")]
    assert len(covered) == 7
    assert _parts(summarize(covered, threshold=0.01)) == []


def test_parts_below_their_threshold_are_dropped_and_each_part_has_its_own_threshold():
    detections = [
        {"class": "FEMALE_BREAST_EXPOSED", "score": 0.65},
        {"class": "BUTTOCKS_EXPOSED", "score": 0.65},
        {"class": "ANUS_EXPOSED", "score": 0.3},
        {"class": "FEMALE_GENITALIA_COVERED", "score": 0.95},
    ]
    v = summarize(detections, threshold=0.5, part_thresholds={"buttocks": 0.7})
    assert _parts(v) == [("femaleBreasts", 0.65)]
    # The compatibility verdict still counts genitalia/anus only (anus 0.3 < 0.5).
    assert (v.exposed_genitalia_likely, v.score) == (False, 0.3)


def test_parts_take_the_best_score_per_part_in_a_fixed_order():
    detections = [
        {"class": "ANUS_EXPOSED", "score": 0.6},
        {"class": "BUTTOCKS_EXPOSED", "score": 0.55},
        {"class": "BUTTOCKS_EXPOSED", "score": 0.91},
        {"class": "MALE_GENITALIA_EXPOSED", "score": 0.8},
        {"class": "BUTTOCKS_COVERED", "score": 0.99},
    ]
    v = summarize(detections, threshold=0.5)
    assert _parts(v) == [("maleGenitalia", 0.8), ("buttocks", 0.91), ("anus", 0.6)]
    assert (v.exposed_genitalia_likely, v.score) == (True, 0.8)


def test_fake_model_output_through_nudenets_postprocess_maps_genitalia():
    detector = NudityDetector(FakeSession({"MALE_GENITALIA_EXPOSED": 0.9, "FEMALE_BREAST_EXPOSED": 0.95}))
    v = detector.detect(decode_image(png(64, 48), 40_000_000), threshold=0.5)
    assert v.exposed_genitalia_likely is True
    assert v.score == pytest.approx(0.9, abs=1e-4)


def test_fake_model_output_with_only_non_genital_classes_is_not_likely_but_reports_those_parts():
    detector = NudityDetector(FakeSession({"BUTTOCKS_EXPOSED": 0.95, "FEMALE_BREAST_EXPOSED": 0.9, "FACE_FEMALE": 0.9}))
    v = detector.detect(decode_image(png(64, 48), 40_000_000), threshold=0.5)
    assert (v.exposed_genitalia_likely, v.score) == (False, 0.0)
    assert [p.part for p in v.parts] == ["femaleBreasts", "buttocks"]


def test_fake_model_output_with_covered_classes_reports_no_part():
    detector = NudityDetector(
        FakeSession({"FEMALE_BREAST_COVERED": 0.97, "BUTTOCKS_COVERED": 0.96, "FEMALE_GENITALIA_COVERED": 0.95})
    )
    v = detector.detect(decode_image(png(64, 48), 40_000_000), threshold=0.5)
    assert v.to_json() == {"exposedGenitaliaLikely": False, "score": 0.0, "parts": []}


def test_threshold_is_respected_on_model_output():
    detector = NudityDetector(FakeSession({"ANUS_EXPOSED": 0.6}))
    image = decode_image(png(32, 32), 40_000_000)
    assert detector.detect(image, threshold=0.7).exposed_genitalia_likely is False
    assert detector.detect(image, threshold=0.6).exposed_genitalia_likely is True


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_decode_accepts_gray_color_and_alpha(channels):
    mat = decode_image(png(20, 10, 128, channels), 40_000_000)
    assert mat.dtype == np.uint8
    assert mat.shape[:2] == (10, 20)
    assert mat.shape[2] in (3, 4)


def test_decode_shrinks_a_long_thin_image_so_square_padding_stays_small():
    mat = decode_image(png(8000, 100), 40_000_000)
    assert max(mat.shape[:2]) == 1280
    assert mat.shape[:2] == (16, 1280)
    detector = NudityDetector(FakeSession({}))
    assert detector.detect(mat, threshold=0.5).exposed_genitalia_likely is False


def test_decode_refuses_empty_and_garbage():
    with pytest.raises(ImageRejected) as e:
        decode_image(b"", 40_000_000)
    assert e.value.code == "empty_body"
    with pytest.raises(ImageRejected) as e:
        decode_image(b"not an image at all", 40_000_000)
    assert (e.value.code, e.value.status) == ("invalid_image", 400)


def test_decode_refuses_more_pixels_than_the_cap():
    with pytest.raises(ImageRejected) as e:
        decode_image(png(100, 100), max_pixels=9_999)
    assert (e.value.code, e.value.status) == ("image_too_large", 413)


def test_load_refuses_a_model_whose_hash_does_not_match(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not the pinned weights")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        NudityDetector.load(str(model), "c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        NudityDetector.load(str(model), "")


def test_image_sets_the_onnxruntime_telemetry_switch():
    import os

    assert os.environ.get("ORT_DISABLE_TELEMETRY") == "1"


def test_load_switches_onnxruntime_telemetry_off_before_the_session_is_created(tmp_path, monkeypatch):
    import hashlib
    import sys
    import types

    model = tmp_path / "m.onnx"
    model.write_bytes(b"fake weights")
    calls: list[str] = []

    class FakeInput:
        name = "images"

    class FakeSession:
        def __init__(self, *args, **kwargs):
            calls.append("session")

        def get_inputs(self):
            return [FakeInput()]

    fake_ort = types.SimpleNamespace(
        disable_telemetry_events=lambda: calls.append("telemetry_off"),
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    NudityDetector.load(str(model), hashlib.sha256(b"fake weights").hexdigest())

    assert calls == ["telemetry_off", "session"]
