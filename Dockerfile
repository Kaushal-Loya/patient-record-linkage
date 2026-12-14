FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY sql ./sql
RUN uv sync --frozen --no-dev
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
EXPOSE 8000
CMD ["uvicorn", "prl.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
