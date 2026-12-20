FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.4 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

# The pinned weights are part of the image, so a cold start needs no download.
FROM build AS model
ENV HF_HOME=/models
RUN /app/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
from catalog_search.model import MODEL_ID, MODEL_REVISION; \
snapshot_download(MODEL_ID, revision=MODEL_REVISION)"

FROM python:3.12-slim-bookworm
RUN useradd --system --uid 10001 app
ENV HF_HOME=/models HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH
COPY --from=model --chown=app /models /models
COPY --from=build /app/.venv /app/.venv
USER app
WORKDIR /tmp
CMD ["catalog-search", "serve", "--host", "0.0.0.0", "--port", "8080"]
