#!/usr/bin/env bash
# Back up everything needed to restore the service:
#   1. PostgreSQL (source of truth: documents, chunks, vectors, jobs, keys, logs)
#   2. Raw document store (original files referenced by citations)
#   3. Active index versions (optional: they can be rebuilt from Postgres, this only saves time)
#
# Usage: scripts/backup.sh [backup_dir]
# Requires: pg_dump, DATABASE URL in PG* env vars or PGURL (libpq form, NOT +asyncpg).
set -euo pipefail

BACKUP_ROOT="${1:-./backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${BACKUP_ROOT}/${STAMP}"
DATA_DIR="${PATHS__DATA_DIR:-./data}"
INDEX_DIR="${PATHS__INDEX_DIR:-./indexes}"
mkdir -p "${DEST}"

echo "[backup] postgres -> ${DEST}/db.dump"
if [[ -n "${PGURL:-}" ]]; then
  pg_dump --format=custom --no-owner --file "${DEST}/db.dump" "${PGURL}"
else
  pg_dump --format=custom --no-owner --file "${DEST}/db.dump"
fi

echo "[backup] raw document store"
tar -czf "${DEST}/store.tar.gz" -C "${DATA_DIR}" store 2>/dev/null || echo "[backup] no store yet"

echo "[backup] index versions"
tar -czf "${DEST}/indexes.tar.gz" -C "${INDEX_DIR}" --exclude='.building-*' . 2>/dev/null || true

( cd "${DEST}" && sha256sum ./* > SHA256SUMS )
echo "[backup] done: ${DEST}"
echo "Restore: pg_restore --clean --if-exists -d <db> db.dump; untar store; then either untar indexes"
echo "         or run 'python scripts/build_index.py --full' (indexes are derived from Postgres)."
