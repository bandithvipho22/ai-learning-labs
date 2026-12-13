# CPU-only image of the prediction service.
# Build from the repository root:
#   docker build -f modules/module_09_deployment/Dockerfile -t image-classifier-api .
# Train a model into modules/module_09_deployment/outputs/model first.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/outputs/model \
    PYTHONPATH=/app/src

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

WORKDIR /app

# The module requirements contain "-e ../../shared"; from /app this resolves to
# /shared, so the shared labkit package lives there.
COPY shared /shared
COPY modules/module_09_deployment/requirements.txt modules/module_09_deployment/pyproject.toml ./
COPY modules/module_09_deployment/src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url "${TORCH_INDEX}" torch torchvision \
    && python -m pip install -r requirements.txt

COPY modules/module_09_deployment/app ./app
COPY modules/module_09_deployment/configs ./configs
COPY modules/module_09_deployment/outputs ./outputs

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
