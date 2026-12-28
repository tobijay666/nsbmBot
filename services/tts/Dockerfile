FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl espeak-ng && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY shared/ shared/
COPY prompts/ prompts/
COPY services/__init__.py services/__init__.py
COPY services/tts/ services/tts/

RUN pip install --no-cache-dir .

EXPOSE 8200
CMD ["uvicorn", "services.tts.main:app", "--host", "0.0.0.0", "--port", "8200"]
