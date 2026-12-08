FROM python:3.12.8-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
WORKDIR /srv/propval
COPY requirements-api.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt && useradd --create-home --uid 10001 propval
COPY --chown=propval:propval app app
COPY --chown=propval:propval include include
COPY --chown=propval:propval artifacts/champion/model.joblib artifacts/champion/metrics.json artifacts/champion/
COPY --chown=propval:propval artifacts/batch_stats.json artifacts/
RUN chown propval:propval artifacts artifacts/champion
USER propval
ENV API_HOST=0.0.0.0 API_PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host \"$API_HOST\" --port \"$API_PORT\""]
