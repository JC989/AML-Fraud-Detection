FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    AML_DEFAULT_MODEL=gbt \
    AML_MODEL_DEVICE=cpu \
    STATIC_GNN_ROOT=/app \
    TEMPORAL_GINE_ROOT=/app \
    AML_PARQUET_DIR=/app/data/parquet

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY ml ./ml
COPY artifacts ./artifacts
COPY configs ./configs

EXPOSE 8000
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8000"]