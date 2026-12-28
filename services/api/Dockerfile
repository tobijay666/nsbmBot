FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY shared/ shared/
COPY prompts/ prompts/
COPY corpus/ corpus/
COPY services/__init__.py services/__init__.py
COPY services/api/ services/api/
COPY services/ingest/ services/ingest/

RUN pip install --no-cache-dir ".[embeddings]"

EXPOSE 8000
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
