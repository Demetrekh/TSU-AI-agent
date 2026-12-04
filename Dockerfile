# Container for the TSU AI Agent (FastAPI + LangGraph), used by deploy.sh for Google Cloud Run.
#
# Local test:
#     docker build -t tsu-ai-agent .
#     docker run --rm -p 8080:8080 --env-file .env tsu-ai-agent      -> http://localhost:8080/portal
#
# Keys are never baked in: .dockerignore only lets app/, main.py, pyproject.toml and the mock
# students into the build, and settings come from environment variables at run time.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# 1. PyTorch, CPU-only build. The default Linux wheel bundles CUDA (several GB); Cloud Run has no GPU.
#    Its own layer, so it is downloaded once and cached across rebuilds.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. The project's dependencies, read from pyproject.toml. Only re-runs when pyproject.toml changes.
#    (torch is already installed, so pip keeps the CPU build.)
COPY pyproject.toml .
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# Non-root user, created before the model download: a later `chown -R` would copy the whole
# ~500 MB model into a new layer. The installed packages and code stay root-owned (read-only).
RUN useradd --create-home --uid 1000 appuser && mkdir -p /opt/hf-cache && chown appuser /opt/hf-cache
USER appuser

# 3. The embedding model, downloaded at build time so cold starts don't fetch ~470 MB.
#    Must match EMBEDDING_MODEL at run time (HF_HUB_OFFLINE below forbids downloading another one).
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-small
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# 4. The application code (last, so code changes rebuild only this layer).
COPY main.py .
COPY app/ app/
COPY data/students.mock.json data/students.mock.json

# Cloud Run sets PORT (8080); the app reads it through its settings.
# LOG_JSON: Cloud Logging parses JSON lines into structured fields.
ENV PORT=8080 \
    LOG_JSON=true \
    HF_HUB_OFFLINE=1
EXPOSE 8080

CMD ["python", "main.py"]
