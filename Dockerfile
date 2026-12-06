FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN uv sync --frozen --no-dev

CMD ["uv", "run", "--frozen", "yubi-pms", "--clients", "50", "--days", "504"]
