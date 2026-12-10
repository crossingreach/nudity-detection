# nudity-detection

A small HTTP wrapper around [NudeNet](https://github.com/notAI-tech/NudeNet) used by a Crossings Reach service. It
reports whether an image **appears to show exposed body parts**, so a caller can SUGGEST that an uploader mark the image
accordingly. It is a suggestion only; nothing is applied automatically. Only exposed parts are ever reported: covered
parts are never reported, not even as a low score.

## Licence and source

This program is licensed under the **GNU Affero General Public License v3.0 only** (see `LICENSE`). It wraps
[NudeNet](https://github.com/notAI-tech/NudeNet) v3 by notAI-tech, whose code and weights are AGPL-3.0; full credit to
the upstream authors.

This repository is the source for the deployed service. The running service reports where its source is published at
`GET /source` (environment variable `NUDITY_SOURCE_URL`).

## API

- `POST /detect`: raw image bytes in the body (JPEG, PNG, WebP, ...), at most `NUDITY_MAX_BYTES` (10 MiB) and
  `NUDITY_MAX_PIXELS` (40 MP). Answers
  `{"exposedGenitaliaLikely": bool, "score": float, "parts": [{"part": "...", "score": float}, ...]}`. 400 for an
  undecodable or empty body, 413 for an oversized one, 503 while the model is not loaded.
- `GET /health`: 200 once the model is loaded and its sha256 verified.
- `GET /source`: `{"source": "<url>", "license": "AGPL-3.0-only"}`.

**`parts`**: the EXPOSED body parts the image appears to show, each with its best score, in this fixed order, and only
when that score reaches the part's threshold:

| Part | NudeNet class | Threshold variable (default `NUDITY_THRESHOLD`) |
|---|---|---|
| `maleGenitalia` | `MALE_GENITALIA_EXPOSED` | `NUDITY_THRESHOLD_MALE_GENITALIA` |
| `femaleGenitalia` | `FEMALE_GENITALIA_EXPOSED` | `NUDITY_THRESHOLD_FEMALE_GENITALIA` |
| `femaleBreasts` | `FEMALE_BREAST_EXPOSED` | `NUDITY_THRESHOLD_FEMALE_BREASTS` |
| `buttocks` | `BUTTOCKS_EXPOSED` | `NUDITY_THRESHOLD_BUTTOCKS` |
| `anus` | `ANUS_EXPOSED` | `NUDITY_THRESHOLD_ANUS` |

Only `*_EXPOSED` classes map to a part. Every `*_COVERED` class is never reported; `MALE_BREAST_EXPOSED`, faces, feet,
belly and armpits are ignored too.

**Compatibility fields**: `score` is the best of `FEMALE_GENITALIA_EXPOSED`, `MALE_GENITALIA_EXPOSED` and
`ANUS_EXPOSED`, and `exposedGenitaliaLikely` is `score >= NUDITY_THRESHOLD` (default 0.5). No NudeNet class names and
no boxes leave the container.

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `NUDITY_MODEL_PATH` | path to the model file | `/app/models/320n.onnx` |
| `NUDITY_MODEL_SHA256` | expected sha256 of the model file, checked at startup | set in the image |
| `NUDITY_THRESHOLD` | score threshold for `exposedGenitaliaLikely` and the default for every part | `0.5` |
| `NUDITY_THRESHOLD_*` | per-part thresholds (table above) | `NUDITY_THRESHOLD` |
| `NUDITY_MAX_BYTES` | largest accepted request body | 10 MiB |
| `NUDITY_MAX_PIXELS` | largest accepted image, in pixels | 40 MP |
| `NUDITY_SOURCE_URL` | where the source is published, reported by `GET /source` | empty |

## Pins

| What | Pin |
|---|---|
| Base image | `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` |
| NudeNet | `nudenet==3.4.2` (wheel sha256 `5937dbd84e5d8e5de038f08ffea5a1bb50a08475776bf2b4795914ce0eaf0331`) |
| Weights | the wheel's `320n.onnx`, sha256 `c15d8273adad2d0a92f014cc69ab2d6c311a06777a55545f2c4eb46f51911f0f` (checked at build and at startup) |
| ONNX Runtime | `onnxruntime==1.32.0` |
| Everything else | `requirements.txt` (exact versions + hashes, `pip --require-hashes`; compiled with `uv pip compile --generate-hashes --exclude-newer` so every package was at least 14 days old) |

No runtime downloads and no telemetry: the weights are baked into the image, the inference path opens no file after
startup and no socket (a test blocks networking and runs the real model), and the container is meant to run on an
internal network with no route out.

## Build, run and test

```
docker build -t nudity-detection .                     # runtime image
docker run --rm -p 8005:8005 nudity-detection          # serves on port 8005
docker build --target test .                           # runs the tests
```

The tests use synthetic images only (blank, noise, gradient) and fake model outputs for the class mapping. Never add
real explicit imagery to this repository or fetch it from the internet.
