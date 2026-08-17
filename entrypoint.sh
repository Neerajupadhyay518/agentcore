#!/usr/bin/env bash
# Wait for Postgres, optionally run migrations, then exec the service command.
set -e

echo "[entrypoint] waiting for Postgres..."
python - <<'PY'
import sys, time
from sqlalchemy import create_engine, text
from app.core.config import settings

for attempt in range(60):
    try:
        engine = create_engine(settings.sync_database_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("[entrypoint] Postgres is ready")
        break
    except Exception as exc:  # noqa: BLE001
        print(f"[entrypoint] db not ready ({exc}); retrying...")
        time.sleep(2)
else:
    sys.exit("[entrypoint] Postgres never became reachable")
PY

# Only the API service runs migrations, to avoid a race with the worker.
if [ "${RUN_MIGRATIONS:-0}" = "1" ]; then
    echo "[entrypoint] running alembic migrations..."
    alembic upgrade head
fi

echo "[entrypoint] starting: $*"
exec "$@"
