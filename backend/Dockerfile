FROM python:3.12

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    AML_DEFAULT_MODEL=gbt \
    AML_MODEL_DEVICE=cpu \
    STATIC_GNN_ROOT=/app \
    TEMPORAL_GINE_ROOT=/app \
    AML_PARQUET_DIR=/app/data/parquet

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --no-deps \
        --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt \
    && python -c "import torch; assert torch.version.cuda is None, 'Expected CPU-only PyTorch'"

COPY backend ./backend
COPY ml ./ml
COPY artifacts ./artifacts
COPY configs ./configs

RUN mkdir -p /app/data/parquet \
    && for file in clean_tx.parquet edges.parquet nodes.parquet; do \
        curl --fail --location --silent --show-error --retry 5 \
            "https://github.com/JC989/AML-Fraud-Detection/releases/download/data-v1/${file}" \
            --output "/app/data/parquet/${file}"; \
    done \
    && echo "e87266dda9437aeede4d931a8af8348dd3110f243b32772027775a7076920483  /app/data/parquet/edges.parquet" \
        | sha256sum --check - \
    && curl --fail --location --silent --show-error --retry 5 \
        https://github.com/JC989/AML-Fraud-Detection/releases/download/data-v1/scores.zip \
        --output /tmp/scores.zip \
    && unzip -q -o /tmp/scores.zip -d /app \
    && rm /tmp/scores.zip

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn backend.server:app --host 0.0.0.0 --port ${PORT:-8000}"]