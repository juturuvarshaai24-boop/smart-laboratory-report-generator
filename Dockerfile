FROM python:3.12-slim AS app-base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements-api.txt

COPY src/ ./src/
COPY models/hydraulic/comparisons/hydraulic-compare-20261021-2104d/random_forest.joblib \
     ./models/hydraulic/comparisons/hydraulic-compare-20261021-2104d/random_forest.joblib

RUN useradd --create-home appuser \
    && mkdir -p /app/model /app/frontend /app/reports/generated \
       /app/reports/hydraulic /app/mlflow-data /app/mlruns \
    && chown -R appuser:appuser /app/reports /app/mlflow-data /app/mlruns

USER appuser

FROM app-base AS frontend

USER root

COPY requirements-frontend.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements-frontend.txt

COPY --chown=appuser:appuser model/*.py ./model/
COPY --chown=appuser:appuser frontend/ ./frontend/

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM app-base AS api

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.hydraulic.api:app", "--host", "0.0.0.0", "--port", "8000"]
