FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY shared/ shared/
COPY prompts/ prompts/
COPY services/__init__.py services/__init__.py
COPY services/api/embeddings/ services/api/embeddings/
COPY services/ingest/ services/ingest/
COPY corpus/ corpus/

RUN pip install --no-cache-dir ".[embeddings]"

ENTRYPOINT ["python", "-m", "services.ingest.main"]
