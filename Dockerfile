FROM python:3.12.8-slim

WORKDIR /app
RUN pip install --no-cache-dir --timeout 120 --retries 5 uv==0.12.18
COPY pyproject.toml uv.lock ./
ENV UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=2
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked
ENV PATH="/app/.venv/bin:$PATH"
COPY app ./app
COPY domain_service ./domain_service
COPY data ./data
COPY config ./config

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
