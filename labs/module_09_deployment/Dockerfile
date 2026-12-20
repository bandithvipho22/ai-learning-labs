# CPU-only image of the prediction service.
# Build from the repository root:
#   docker build -f labs/module_09_deployment/Dockerfile -t image-classifier-api .
# Train a model into labs/module_09_deployment/outputs/model first:
#   uv run python -m serving.train --smoke --out outputs/model
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/outputs/model \
    PYTHONPATH=/app/src

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /app

# Dependencies live in pyproject.toml. Install the local labkit package first,
# then the service package; pip sees labkit already satisfied.
COPY labs/shared /shared
COPY labs/module_09_deployment/pyproject.toml ./
COPY labs/module_09_deployment/src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url "${TORCH_INDEX}" torch torchvision \
    && python -m pip install /shared \
    && python -m pip install .

COPY labs/module_09_deployment/app ./app
COPY labs/module_09_deployment/configs ./configs
COPY labs/module_09_deployment/outputs ./outputs

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
