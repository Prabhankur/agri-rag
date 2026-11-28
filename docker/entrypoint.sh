#!/usr/bin/env sh
# Container entrypoint.
#   api      : run migrations (if MIGRATE_ON_START=1) then serve the API
#   migrate  : run migrations only (use as a one-off job when running several replicas)
#   <other>  : exec the given command (e.g. python scripts/ingest_documents.py ...)
set -eu

case "${1:-api}" in
  api)
    if [ "${MIGRATE_ON_START:-1}" = "1" ]; then
      alembic upgrade head
    fi
    # One worker per container: each worker holds its own copy of the index in memory.
    # Scale with more containers (see docs/ARCHITECTURE.md §Scalability).
    exec uvicorn app.main:get_app --factory --host 0.0.0.0 --port 8000 \
      --workers "${UVICORN_WORKERS:-1}" --proxy-headers --forwarded-allow-ips "${FORWARDED_ALLOW_IPS:-127.0.0.1}"
    ;;
  migrate)
    exec alembic upgrade head
    ;;
  *)
    exec "$@"
    ;;
esac
