# syntax=docker/dockerfile:1

# ---- stage 1: install everything into one folder, /venv ----
FROM python:3.13.18-slim-trixie AS build
WORKDIR /build
RUN python -m venv /venv
COPY service/requirements.txt .
RUN /venv/bin/pip install --no-cache-dir --require-hashes -r requirements.txt
COPY pyproject.toml .
COPY src ./src
RUN /venv/bin/pip install --no-cache-dir --no-deps .

# ---- stage 2: the image that ships ----
FROM python:3.13.18-slim-trixie
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=build /venv /venv
COPY artifacts/part10/bundle ./bundle
COPY service ./service
ENV PATH=/venv/bin:$PATH MODEL_DIR=/app/bundle PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=2)"]
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8080"]
