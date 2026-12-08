# Pin the Python patch version and the verified official image digest.
FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    CUDA_VISIBLE_DEVICES=""

WORKDIR /app

# Cache dependencies separately from frequently changing application code.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

COPY . .

# Development commands are supplied with `docker compose run --rm care ...`.
CMD ["python", "--version"]
