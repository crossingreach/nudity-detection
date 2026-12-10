# SPDX-License-Identifier: AGPL-3.0-only
# nudity-detection: a thin HTTP wrapper around NudeNet (notAI-tech, AGPL-3.0).
# Source location: see README.md and the /source endpoint.
"""Detection core: image decoding limits, the NudeNet 320n model, and the class mapping.

Two answers leave this module, and nothing else (no NudeNet class names, no boxes):

- the compatibility verdict:``exposedGenitaliaLikely`` + ``score``, from
  the exposed genitalia and anus classes only;
- the EXPOSED PARTS: each of maleGenitalia, femaleGenitalia,
  femaleBreasts, buttocks, anus whose best score reaches its own threshold. Only NudeNet's ``*_EXPOSED`` classes map
  to a part. A ``*_COVERED`` class is never reported in any form, not even as a low score: covered is never a warning.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

import cv2
import numpy as np

# The classes that make an image "appears to show exposed genitalia". Every other NudeNet class is ignored.
GENITAL_CLASSES: frozenset[str] = frozenset(
    {"FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"}
)

# NudeNet *_EXPOSED class -> the part name that leaves the container. Deliberately NOT
# mapped: every *_COVERED class, MALE_BREAST_EXPOSED, faces, feet, belly, armpits.
PART_CLASSES: dict[str, str] = {
    "MALE_GENITALIA_EXPOSED": "maleGenitalia",
    "FEMALE_GENITALIA_EXPOSED": "femaleGenitalia",
    "FEMALE_BREAST_EXPOSED": "femaleBreasts",
    "BUTTOCKS_EXPOSED": "buttocks",
    "ANUS_EXPOSED": "anus",
}

# The fixed order parts are reported in (stable responses).
PARTS: tuple[str, ...] = ("maleGenitalia", "femaleGenitalia", "femaleBreasts", "buttocks", "anus")


# Longest edge handed to NudeNet's preprocessing (bounds its square padding; the model input is 320x320).
MAX_EDGE = 1280


class ImageRejected(Exception):
    """The input is not a decodable image within the limits (maps to HTTP 400/413)."""

    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class PartHit:
    part: str
    score: float


@dataclass(frozen=True)
class Verdict:
    exposed_genitalia_likely: bool
    score: float
    parts: tuple[PartHit, ...] = ()

    def to_json(self) -> dict[str, Any]:
        # The ONLY shape that leaves the container.
        return {
            "exposedGenitaliaLikely": self.exposed_genitalia_likely,
            "score": self.score,
            "parts": [{"part": p.part, "score": p.score} for p in self.parts],
        }


def _clamp(score: float) -> float:
    return round(min(max(score, 0.0), 1.0), 4)


def summarize(
    detections: Iterable[dict[str, Any]], threshold: float, part_thresholds: dict[str, float] | None = None
) -> Verdict:
    """Maps NudeNet detections to the verdict.

    ``exposed_genitalia_likely``/``score``: the best score among GENITAL_CLASSES against ``threshold`` (unchanged).
    ``parts``: per part, the best score of its *_EXPOSED class, reported only when it reaches that part's threshold
    (``part_thresholds[part]``, else ``threshold``). Every unmapped class (all *_COVERED ones included) is dropped here.
    """
    thresholds = part_thresholds or {}
    best = 0.0
    best_part: dict[str, float] = {}
    for d in detections:
        cls = d.get("class")
        s = float(d.get("score", 0.0))
        if cls in GENITAL_CLASSES and s > best:
            best = s
        part = PART_CLASSES.get(cls) if isinstance(cls, str) else None
        if part is not None and s > best_part.get(part, 0.0):
            best_part[part] = s
    best = _clamp(best)
    hits = tuple(
        PartHit(part, _clamp(best_part[part]))
        for part in PARTS
        if part in best_part and _clamp(best_part[part]) >= thresholds.get(part, threshold)
    )
    return Verdict(exposed_genitalia_likely=best >= threshold, score=best, parts=hits)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image(data: bytes, max_pixels: int) -> np.ndarray:
    """Decodes bytes to an 8-bit BGR/BGRA array, refusing empty, undecodable or oversized images.

    The pixel cap is checked on the decoded size here AND enforced inside OpenCV by OPENCV_IO_MAX_IMAGE_PIXELS (set in
    the Dockerfile), so a small file that claims huge dimensions is refused before it is expanded.
    """
    if not data:
        raise ImageRejected("empty_body")
    buf = np.frombuffer(data, np.uint8)
    try:
        mat = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except cv2.error as ex:  # OpenCV raises on images over OPENCV_IO_MAX_IMAGE_PIXELS
        raise ImageRejected("image_too_large", 413) from ex
    if mat is None or mat.size == 0:
        raise ImageRejected("invalid_image")
    h, w = mat.shape[:2]
    if h * w > max_pixels:
        raise ImageRejected("image_too_large", 413)
    if mat.dtype != np.uint8:  # 16-bit PNG/TIFF: scale to 8-bit like a viewer would
        mat = cv2.convertScaleAbs(mat, alpha=255.0 / 65535.0)
    if mat.ndim == 2:
        mat = cv2.cvtColor(mat, cv2.COLOR_GRAY2BGR)
    elif mat.shape[2] == 1:
        mat = cv2.cvtColor(mat, cv2.COLOR_GRAY2BGR)
    elif mat.shape[2] not in (3, 4):
        raise ImageRejected("invalid_image")
    # NudeNet pads to a SQUARE of the long edge before resizing to 320, so memory grows with (long edge)^2, not pixels:
    # an accepted 8000x1000 image would pad to ~192 MB. The model sees 320x320 anyway, so shrink the long edge first.
    h, w = mat.shape[:2]
    if max(h, w) > MAX_EDGE:
        scale = MAX_EDGE / max(h, w)
        mat = cv2.resize(mat, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return mat


class _Session(Protocol):
    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]: ...

    def get_inputs(self) -> list[Any]: ...


class NudityDetector:
    """NudeNet 320n through ONNX Runtime on the CPU, one inference at a time.

    The preprocessing and postprocessing are NudeNet's own (nudenet.nudenet._read_image / _postprocess from the pinned
    3.4.2 package), so the verdict matches the library; only the session is ours (CPU provider, one thread, no
    profiling), and the input is the array decoded by decode_image (never a path or URL: nothing here opens a file
    after startup or touches the network).
    """

    def __init__(self, session: _Session, input_size: int = 320) -> None:
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._input_size = input_size
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_path: str, expected_sha256: str) -> "NudityDetector":
        actual = sha256_file(model_path)
        if not expected_sha256 or actual != expected_sha256.lower():
            raise RuntimeError(
                f"model sha256 mismatch: expected {expected_sha256 or '<unset>'}, got {actual}; refusing to start"
            )
        import onnxruntime as ort

        # No telemetry: switch onnxruntime's usage events off before any session (and its environment) exists.
        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_profiling = False
        opts.log_severity_level = 3
        session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        return cls(session)

    def detect(self, image: np.ndarray, threshold: float, part_thresholds: dict[str, float] | None = None) -> Verdict:
        from nudenet.nudenet import _postprocess, _read_image

        blob, x_ratio, y_ratio, x_pad, y_pad, width, height = _read_image(image, self._input_size)
        with self._lock:
            outputs = self._session.run(None, {self._input_name: blob})
        detections = _postprocess(
            outputs, x_pad, y_pad, x_ratio, y_ratio, width, height, self._input_size, self._input_size
        )
        return summarize(detections, threshold, part_thresholds)
