#!/bin/sh
set -eu

MYSQL_HOST="${MYSQL_HOST:-db}"
MYSQL_PASSWORD="${MYSQL_PASSWORD:-flni1sbu}"
SERVER_IP="${SERVER_IP:-127.0.0.1}"
ENABLE_UPDATE_SERVER="${ENABLE_UPDATE_SERVER:-1}"
AREAS="${AREAS:-1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 22 23 24 25 26 28 29 30 31 32 33 34 36 37}"

PIDS=""

shutdown() {
    echo "[entrypoint] Caught shutdown signal, stopping Astonia 3 processes cleanly..."
    for pid in $PIDS; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
    echo "[entrypoint] All processes exited."
    exit 0
}

trap shutdown TERM INT

echo "[entrypoint] Waiting for MariaDB at ${MYSQL_HOST}..."
until mariadb -h "${MYSQL_HOST}" -uroot -p"${MYSQL_PASSWORD}" -e "USE merc; SELECT 1 FROM area LIMIT 1;" >/dev/null 2>&1; do
    sleep 1
done
echo "[entrypoint] MariaDB is ready (merc database initialized)."

echo "[entrypoint] Starting chatserver on port 5554..."
./chatserver &
PIDS="$PIDS $!"
sleep 1

if [ "${ENABLE_UPDATE_SERVER}" = "1" ]; then
    echo "[entrypoint] Starting update_server on port 6214..."
    ./update_server &
    PIDS="$PIDS $!"
fi

echo "[entrypoint] Advertising SERVER_IP=${SERVER_IP}"
for area in $AREAS; do
    echo "[entrypoint] Starting area ${area}..."
    ./server -a "${area}" &
    PIDS="$PIDS $!"
    sleep 0.2
done

echo "[entrypoint] Astonia 3 Server is up! Areas: ${AREAS}"
wait
