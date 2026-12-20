FROM python:3.14.8-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget \
        unzip \
        ffmpeg \
        curl \
        mc \
    && rm -rf /var/lib/apt/lists/*

# Copy packages from the mounted cache into the standalone environment.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/code/.venv

COPY --from=ghcr.io/astral-sh/uv:0.5.2 /uv /uvx /bin/

ENV PATH="/code/.venv/bin:$PATH"

ENV APP_DIR='/api'
WORKDIR $APP_DIR
# hdbscan (a beta-stability dependency) needs a native build on Linux ARM64.
FROM base AS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends build-essential
RUN uv venv /code/.venv
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=src/api/requirements-py314.lock,target=/tmp/requirements-py314.lock \
    uv pip sync /tmp/requirements-py314.lock && \
    uv pip check && \
    python -c "import django; assert django.VERSION[:2] == (5, 2), django.get_version()"

FROM base AS runtime
COPY --from=dependencies /code/.venv /code/.venv
ENV PYTHONUNBUFFERED=1

FROM runtime AS dev
COPY ./src/api/start_dev.sh /api/start_dev.sh
EXPOSE 22280
CMD ["bash", "./start_dev.sh"]

FROM runtime AS production
COPY ./src/api /api
# Keep collected assets outside /shared_data: that path is mounted over SSHFS
# at runtime. Docker caches this layer until application sources change.
ENV DJANGO_STATIC_ROOT=/opt/caid-static
RUN mkdir -p /data && \
    DEBUG=False SHARED_DATA_PATH=/tmp/static-build PRIVATE_DATA_PATH=/tmp/static-build \
    POSTGRES_DB=static_build POSTGRES_HOST=unused POSTGRES_PORT=5432 \
    POSTGRES_USER=unused POSTGRES_PASSWORD=unused \
    RABBITMQ_URL=memory:// REDIS_URL=cache+memory:// \
    python manage.py collectstatic --noinput --verbosity 1 --ignore '*css-b64-images*test*'
EXPOSE 8080
CMD ["bash", "./start.sh"]
