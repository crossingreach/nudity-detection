# SPDX-License-Identifier: AGPL-3.0-only
# nudity-detection: a small HTTP wrapper around NudeNet. A standalone program; callers use it over HTTP only.
# Everything is pinned: the base image by digest, every Python package by version AND hash
# (pip --require-hashes), and the NudeNet 320n weights by sha256 (checked at build time AND again at startup).
# The weights come from the pinned nudenet wheel; nothing is downloaded at runtime, and the container runs on an
# internal network with no route out.
#
#   docker build -t nudity-detection services/nudity-detection             # runtime image
#   docker build --target test services/nudity-detection                     # runs the tests (synthetic images only)

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Refuse decompression bombs inside OpenCV itself (also checked by the wrapper).
    OPENCV_IO_MAX_IMAGE_PIXELS=40000000 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    # No telemetry: onnxruntime reads this when its environment is created (before any Python call can run).
    ORT_DISABLE_TELEMETRY=1 \
    NUDITY_MODEL_PATH=/app/models/320n.onnx \
    NUDITY_MODEL_SHA256=c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f
WORKDIR /app
COPY requirements.txt .
RUN pip install --require-hashes --no-deps -r requirements.txt \
    # The weights: NudeNet 3.4.2's bundled 320n.onnx, verified against the pinned hash, then moved out of site-packages.
    && mkdir -p /app/models \
    && cp "$(python -c 'import nudenet, os; print(os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx"))')" /app/models/320n.onnx \
    && echo "${NUDITY_MODEL_SHA256}  /app/models/320n.onnx" | sha256sum -c - \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY LICENSE README.md detector.py main.py ./

FROM base AS test
COPY requirements-test.txt .
RUN pip install --require-hashes --no-deps -r requirements-test.txt
COPY tests ./tests
USER app
RUN python -m pytest -q -p no:cacheprovider tests

FROM base AS runtime
USER app
EXPOSE 8005
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8005/health', timeout=3).status == 200 else 1)"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8005", "--workers", "1", "--no-server-header", "--no-access-log"]
