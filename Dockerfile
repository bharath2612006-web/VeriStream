# One container: builds the web app, then serves it and the transparency log API with FastAPI.
FROM node:22-alpine AS web
WORKDIR /web
RUN apk add --no-cache curl
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN sh scripts/fetch-model.sh && npm run build

FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/ backend/
COPY --from=web /web/dist /app/frontend/dist
ENV STATE_DIR=/state WEB_DIR=/app/frontend/dist
RUN useradd --create-home app && mkdir /state && chown app /state
USER app
VOLUME /state
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
