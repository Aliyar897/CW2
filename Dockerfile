FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/best_model.joblib \
    MODEL_METADATA_PATH=/models/metadata.json

WORKDIR /app

COPY requirements-inference.txt .
RUN python -m pip install --no-cache-dir -r requirements-inference.txt \
    && useradd --create-home --uid 10001 appuser

COPY src/ ./src/
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
