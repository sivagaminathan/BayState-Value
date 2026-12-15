FROM python:3.11-slim

WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock README.md ./

# Install dependencies without dev/editable overhead
RUN uv sync --frozen --no-dev

# Copy application code and trained model, then fetch MassGIS sold dataset for comps
COPY src/ ./src/
COPY models/ ./models/
RUN uv run --no-sync python src/download_data.py

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "src.predict:app", "--host", "0.0.0.0", "--port", "8000"]
