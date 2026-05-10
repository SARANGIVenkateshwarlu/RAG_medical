#!/bin/bash
set -e

echo "Medical RAG API starting..."
echo "Version: $(cat /app/src/config/settings.py | grep APP_VERSION | head -1 | cut -d'"' -f2)"
echo "Environment: ${ENV:-development}"

# Wait for dependencies
if [ "${WAIT_FOR_DB:-true}" = "true" ]; then
    echo "Waiting for database..."
    until pg_isready -h "${DB_HOST:-localhost}" -p "${DB_PORT:-5432}" -q; do
        echo "Database not ready, waiting..."
        sleep 2
    done
    echo "Database ready"
fi

if [ "${WAIT_FOR_REDIS:-true}" = "true" ]; then
    echo "Waiting for Redis..."
    until redis-cli -h "${REDIS_HOST:-localhost}" -p "${REDIS_PORT:-6379}" ping | grep -q PONG; do
        echo "Redis not ready, waiting..."
        sleep 2
    done
    echo "Redis ready"
fi

# Run database migrations if needed
# alembic upgrade head

echo "Starting application..."
exec "$@"
