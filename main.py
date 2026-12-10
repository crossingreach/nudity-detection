# SPDX-License-Identifier: AGPL-3.0-only
# nudity-detection: a thin HTTP wrapper around NudeNet (notAI-tech, AGPL-3.0).
# Source location: see README.md and the /source endpoint.
"""HTTP surface of the sidecar (internal network only, no published port).

  POST /detect   raw image bytes in the body ->
                 {"exposedGenitaliaLikely": bool, "score": float, "parts": [{"part": str, "score": float}, ...]}
                 (parts: EXPOSED parts above their threshold only; see detector.py)
  GET  /health   200 once the pinned model is loaded and verified
  GET  /source   {"source": "<url>"}: where the source of this program is published (AGPL-3.0 section 13)

Nothing else is exposed: no class names, no boxes, no image echo. No request is logged with its content.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from detector import ImageRejected, NudityDetector, decode_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("nudity-detection")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


MODEL_PATH = os.environ.get("NUDITY_MODEL_PATH", "/app/models/320n.onnx")
MODEL_SHA256 = os.environ.get("NUDITY_MODEL_SHA256", "")
THRESHOLD = _env_float("NUDITY_THRESHOLD", 0.5)
# Per-part thresholds: each defaults to NUDITY_THRESHOLD, so one part can be tuned without the others.
PART_THRESHOLDS: dict[str, float] = {
    "maleGenitalia": _env_float("NUDITY_THRESHOLD_MALE_GENITALIA", THRESHOLD),
    "femaleGenitalia": _env_float("NUDITY_THRESHOLD_FEMALE_GENITALIA", THRESHOLD),
    "femaleBreasts": _env_float("NUDITY_THRESHOLD_FEMALE_BREASTS", THRESHOLD),
    "buttocks": _env_float("NUDITY_THRESHOLD_BUTTOCKS", THRESHOLD),
    "anus": _env_float("NUDITY_THRESHOLD_ANUS", THRESHOLD),
}
MAX_BYTES = _env_int("NUDITY_MAX_BYTES", 10 * 1024 * 1024)
MAX_PIXELS = _env_int("NUDITY_MAX_PIXELS", 40_000_000)
SOURCE_URL = os.environ.get("NUDITY_SOURCE_URL", "")


class _State:
    detector: NudityDetector | None = None


state = _State()


async def _read_capped(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise ImageRejected("payload_too_large", 413)
        except ValueError as ex:
            raise ImageRejected("bad_content_length") from ex
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise ImageRejected("payload_too_large", 413)
        chunks.append(chunk)
    return b"".join(chunks)


async def detect(request: Request) -> JSONResponse:
    detector = state.detector
    if detector is None:
        return JSONResponse({"error": "model_not_loaded"}, status_code=503)
    try:
        body = await _read_capped(request, MAX_BYTES)
        image = await run_in_threadpool(decode_image, body, MAX_PIXELS)
        verdict = await run_in_threadpool(detector.detect, image, THRESHOLD, PART_THRESHOLDS)
    except ImageRejected as ex:
        return JSONResponse({"error": ex.code}, status_code=ex.status)
    except Exception:  # never echo internals or input; the caller fails open on any non-200
        logger.exception("inference failed")
        return JSONResponse({"error": "inference_failed"}, status_code=500)
    logger.info(
        "detect: likely=%s score=%.4f parts=%d bytes=%d",
        verdict.exposed_genitalia_likely,
        verdict.score,
        len(verdict.parts),
        len(body),
    )
    return JSONResponse(verdict.to_json())


async def health(_: Request) -> JSONResponse:
    if state.detector is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return JSONResponse({"status": "ok"})


async def source(_: Request) -> JSONResponse:
    return JSONResponse({"source": SOURCE_URL, "license": "AGPL-3.0-only"})


@asynccontextmanager
async def lifespan(_: Starlette):
    if state.detector is None:  # tests inject a detector
        state.detector = NudityDetector.load(MODEL_PATH, MODEL_SHA256)
        logger.info("model loaded from %s (sha256 verified), threshold=%.2f", MODEL_PATH, THRESHOLD)
    yield


app = Starlette(
    routes=[
        Route("/detect", detect, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
        Route("/source", source, methods=["GET"]),
    ],
    lifespan=lifespan,
)
