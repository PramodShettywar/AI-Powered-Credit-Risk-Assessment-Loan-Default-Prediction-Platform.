# Stage 1: build the web interface
FROM node:22-bookworm AS frontend
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build
# LightGBM needs the OpenMP library, which this larger image has and the slim one lacks
RUN cp -L /usr/lib/*/libgomp.so.1 /libgomp.so.1

# Stage 2: API, trained model and built interface
FROM python:3.13-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY --from=frontend /libgomp.so.1 /usr/local/lib/
RUN ldconfig
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/creditwise backend/creditwise
COPY config config
COPY artifacts artifacts
COPY --from=frontend /web/dist frontend/dist
# Run without root rights; only runtime/ (the SQLite file) is writable
RUN useradd --create-home app && mkdir runtime && chown app runtime
USER app
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
CMD ["uvicorn", "creditwise.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
