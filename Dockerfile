# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder : venv pip isolé (sans Poetry — évite les incompatibilités
# entre pyproject.toml PEP 621 et les groupes [tool.poetry.group.*])
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

RUN python -m venv .venv
ENV PATH="/app/.venv/bin:$PATH"

# Les dépendances changent rarement : cette layer est mise en cache par Docker.
# Si tu ajoutes un package, mets à jour ici ET dans [project].dependencies de
# pyproject.toml pour garder les deux sources synchronisées.
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.34.0" \
    "gunicorn>=23.0.0" \
    "catboost>=1.2.7" \
    "mlflow>=3.0.0" \
    "pandas>=2.2.0" \
    "numpy>=1.26.0" \
    "scikit-learn>=1.5.0" \
    "prometheus-fastapi-instrumentator>=7.0.0" \
    "slowapi>=0.1.9"

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime : image minimale, sans Poetry ni pip
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    # Active le venv copié depuis le builder
    PATH="/app/.venv/bin:$PATH" \
    # Tuning gunicorn/uvicorn (surchargeables via docker-compose / -e)
    WORKERS=2 \
    PORT=8000 \
    LOG_LEVEL=info

# Utilisateur non-root : réduit la surface d'attaque
RUN groupadd -r appuser && \
    useradd -r -g appuser -d /app -s /sbin/nologin appuser

WORKDIR /app

# Venv installé par Poetry dans le builder
COPY --from=builder /app/.venv .venv

# Code source uniquement — données et modèles sont montés en volumes
COPY component/__init__.py             component/__init__.py
COPY component/api.py                  component/api.py
COPY component/feature_engineering.py  component/feature_engineering.py
COPY docker-entrypoint.sh              docker-entrypoint.sh

# Répertoires montés en volumes : créés vides ici pour garantir la propriété
RUN mkdir -p data component/mlruns && \
    chmod +x docker-entrypoint.sh && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE ${PORT}

# Healthcheck via urllib stdlib (pas besoin d'installer curl)
# start_period élevé : 3 modèles CatBoost prennent ~30-60s à charger depuis MLflow
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=90s \
    --retries=3 \
    CMD python -c \
        "import urllib.request; urllib.request.urlopen('http://localhost:8000/health').read()" \
        || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
