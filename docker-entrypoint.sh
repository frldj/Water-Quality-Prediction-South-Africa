#!/bin/sh
# exec replaces the shell → Docker SIGTERM/SIGINT sont forwarded à gunicorn
set -e

exec gunicorn component.api:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers "${WORKERS:-2}" \
  --bind "0.0.0.0:${PORT:-8000}" \
  --timeout 120 \
  --keep-alive 5 \
  --log-level "${LOG_LEVEL:-info}" \
  --access-logfile - \
  --error-logfile -
