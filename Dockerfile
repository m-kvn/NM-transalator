FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

ENV HF_HOME=/model-cache \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    PATH=/opt/translation-venv/bin:${PATH} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt .
RUN python -m venv --without-pip --system-site-packages /opt/translation-venv \
    && python -m pip install --no-cache-dir -r requirements-api.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda == '12.6', torch.version.cuda" \
    && useradd --uid 10001 --create-home --user-group translator \
    && install -d -o translator -g translator /model-cache

COPY translation_api.py .

USER translator
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "translation_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
