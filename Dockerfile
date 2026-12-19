# One image for api, relay, worker, ui and migrate; docker-compose picks the command.
FROM python:3.15-slim

# uv binary from the official image (pin the version you use locally)
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# Tesseract for image input (step 18). Add tesseract-ocr-hin in v2 for Hindi.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Dependencies first, so code changes don't reinstall everything
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Embedding model for passage retrieval, so the worker starts without downloading it
ENV HF_HOME=/opt/huggingface
RUN .venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Then the code
COPY . .
RUN uv sync --frozen --no-dev

ENV PATH="/code/.venv/bin:$PATH"
