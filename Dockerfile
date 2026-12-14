FROM python:3.12-slim
# LightGBM needs the OpenMP runtime, which the slim image does not ship.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.11.32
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
