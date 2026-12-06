# Runtime image for the backend service. Production installs requirements.txt
# only (no test/load-test tooling; see requirements-dev.txt).
# Optional hardening: pin the base by digest (python:3.11-slim@sha256:...).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so code changes don't invalidate the pip layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Unprivileged runtime user. App code stays root-owned (read-only to the app);
# only the local document store is writable.
RUN groupadd --system app \
    && useradd --system --gid app --uid 10001 --no-create-home app \
    && mkdir -p /app/storage \
    && chown app:app /app/storage

COPY . .

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
