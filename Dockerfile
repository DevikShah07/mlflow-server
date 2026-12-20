FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=10000 \
    MLFLOW_AUTH_ADMIN_USERNAME=admin \
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false \
    MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false \
    WEB_CONCURRENCY=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install -r requirements.txt \
    && python -m pip check \
    && python -c "import mlflow, psycopg, boto3; print('MLflow:', mlflow.__version__, 'Psycopg:', psycopg.__version__, 'Boto3:', boto3.__version__)"

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin mlflow \
    && chown mlflow:mlflow /app
COPY --chown=mlflow:mlflow start.py /app/start.py

USER mlflow
ENV HOME=/home/mlflow

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '10000') + '/health', timeout=4).close()"]

CMD ["python", "-u", "/app/start.py"]
