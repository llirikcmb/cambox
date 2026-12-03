# Production image for cambox. The CUDA runtime, cuDNN and TensorRT come
# with the Python wheels (torch, tensorrt-cu13), so the base is plain
# Debian with Python; the host needs only the NVIDIA driver and the NVIDIA
# container toolkit. Models and TensorRT engines are not in the image: the
# weights are downloaded on first use and the engines are built on the box
# (docker/entrypoint.sh), both into the mounted models/ directory.

FROM python:3.12-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# ffmpeg for clips and debug video, libGL and glib for OpenCV, tzdata for
# local time in captions and the 07:00 summary.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 tzdata \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /bin/uv
# No uv cache inside the image layers; the Dockerfile uses no BuildKit
# features, so it builds with the legacy builder too.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1
WORKDIR /app
# Dependencies first, so that a code change does not re-download torch.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM base
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
# The stand configuration ships as a working default; a real site mounts
# its own configs/ over it (see compose.yaml).
COPY configs ./configs
COPY docker/entrypoint.sh docker/healthcheck.py ./docker/
# The container runs as the host user (compose.yaml), who has no home
# here; ultralytics keeps its settings file under HOME.
ENV PATH=/app/.venv/bin:$PATH \
    CAMBOX_SITE=configs/site.json \
    HOME=/tmp \
    YOLO_CONFIG_DIR=/tmp/ultralytics
# Healthy while the box writes its heartbeat (every 30 s) into the history.
HEALTHCHECK --interval=60s --timeout=10s --start-period=300s --retries=3 \
    CMD ["python", "docker/healthcheck.py"]
ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["run"]
