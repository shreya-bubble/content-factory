FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
        ca-certificates \
        tini \
        # ffmpeg: audio extraction for ingestion/media/transcribe.py (reference reels)
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY config/ ./config/
COPY assets/ ./assets/

# Editable install so REPO_ROOT (Path(__file__).parents[2] inside settings.py)
# resolves to /app rather than Python's site-packages dir. That lets CONFIG_DIR,
# the generated_images path, and the credentials path all line up with the
# /app layout + the volume mounts in compose.prod.yml.
RUN pip install --upgrade pip && pip install -e .

RUN mkdir -p /app/generated_images /app/credentials

ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "content_factory.ops.scheduler"]
