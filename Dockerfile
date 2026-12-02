# ---------------------------------------------------------------------------
# The AeroMind API.
#
#   docker compose up --build        # with postgres and the dashboard
#   docker build -t aeromind-api .   # this image alone
#
# One process: uvicorn serving app.api.main:app. The schema is brought to head
# by the entrypoint before that process starts, using the same Alembic flow a
# developer runs by hand — see scripts/docker-entrypoint.sh.
#
# The dashboard is deliberately NOT in this image. It has its own, built from
# Dockerfile.dashboard, which carries neither the application package nor
# SQLAlchemy — so the boundary Phase 15 asserts in its tests is also true of
# what is actually installed on disk.
# ---------------------------------------------------------------------------

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies before source. This layer is rebuilt only when requirements.txt
# changes; editing a Python file reuses it. psycopg is installed as the binary
# wheel, so no compiler or libpq-dev is needed and the image stays slim.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Only what the API actually runs. Copied as separate directories rather than
# `COPY . .` so that a new top-level file cannot silently enter the image.
COPY app ./app
COPY migrations ./migrations
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests
COPY alembic.ini pytest.ini ./

# tests/ is included on purpose: `docker compose run --rm api pytest` is how a
# developer with only Docker installed checks the image is sound, and this
# phase is about reproducibility. It costs ~3 MB and pytest is already a pinned
# dependency, so nothing extra is installed for it.

RUN chmod +x scripts/docker-entrypoint.sh \
    && useradd --create-home --uid 10001 aeromind \
    && chown -R aeromind:aeromind /app

# Nothing here needs root. If the process is ever reached, it should not be
# able to write to its own code.
USER aeromind

EXPOSE 8000

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
