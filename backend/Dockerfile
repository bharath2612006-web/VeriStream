FROM python:3.12-slim AS dependencies
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --prefix=/install -r /tmp/requirements.txt
FROM python:3.12-slim
COPY --from=dependencies /install /usr/local
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 api && mkdir /state && chown api /state
COPY backend /app/backend
COPY ml_engine /app/ml_engine
USER api
ENV STATE_DIR=/state
CMD ["uvicorn","backend.api:app","--host","0.0.0.0","--port","8000"]
