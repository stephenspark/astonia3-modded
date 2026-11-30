#!/bin/sh
set -eu

MYSQL_HOST="${MYSQL_HOST:-db}"
MYSQL_PASSWORD="${MYSQL_PASSWORD:-flni1sbu}"
SERVER_IP="${SERVER_IP:-127.0.0.1}"
ENABLE_UPDATE_SERVER="${ENABLE_UPDATE_SERVER:-1}"
AREAS="${AREAS:-1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 22 23 24 25 26 28 29 30 31 32 33 34 36 37}"

SHUTDOWN_FLAG="/tmp/astonia.shutdown"
SUPERVISOR_PIDS=""

rm -f "$SHUTDOWN_FLAG"

supervise() {
    name="$1"
    shift
    backoff=1
    child_pid=""
    sleep_pid=""

    forward_term() {
        touch "$SHUTDOWN_FLAG" 2>/dev/null || true
        if [ -n "$child_pid" ]; then
            kill -TERM "$child_pid" 2>/dev/null || true
        fi
        if [ -n "$sleep_pid" ]; then
            kill -TERM "$sleep_pid" 2>/dev/null || true
        fi
    }

    trap forward_term TERM INT

    while [ ! -f "$SHUTDOWN_FLAG" ]; do
        start_ts=$(date +%s)
        echo "[supervisor] Starting ${name}..."
        "$@" &
        child_pid=$!

        # Wait for child; re-wait if interrupted by trapped signal
        while true; do
            rc=0
            wait "$child_pid" || rc=$?
            if ! kill -0 "$child_pid" 2>/dev/null; then
                break
            fi
        done
        child_pid=""

        if [ -f "$SHUTDOWN_FLAG" ]; then
            echo "[supervisor] ${name} stopped cleanly (exit ${rc})."
            break
        fi

        end_ts=$(date +%s)
        uptime=$((end_ts - start_ts))
        if [ "$uptime" -ge 30 ]; then
            backoff=1
        fi

        echo "[supervisor] WARNING: ${name} exited unexpectedly (code ${rc}, uptime ${uptime}s); restarting in ${backoff}s..." >&2
        sleep "$backoff" &
        sleep_pid=$!
        wait "$sleep_pid" 2>/dev/null || true
        sleep_pid=""

        if [ "$backoff" -lt 30 ]; then
            backoff=$((backoff * 2))
            if [ "$backoff" -gt 30 ]; then
                backoff=30
            fi
        fi
    done
}

shutdown() {
    echo "[entrypoint] Caught shutdown signal, stopping Astonia 3 processes cleanly..."
    touch "$SHUTDOWN_FLAG"
    for pid in $SUPERVISOR_PIDS; do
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

# Upgrade any legacy MyISAM tables in existing Docker volumes to crash-safe InnoDB
MYISAM_TABLES=$(mariadb -h "${MYSQL_HOST}" -uroot -p"${MYSQL_PASSWORD}" -N -B -e \
    "SELECT CONCAT(TABLE_SCHEMA, '.', TABLE_NAME) FROM information_schema.TABLES WHERE TABLE_SCHEMA IN ('merc','merc0','merc1') AND ENGINE='MyISAM';")
if [ -n "${MYISAM_TABLES}" ]; then
    echo "[entrypoint] Migrating legacy MyISAM tables to InnoDB..."
    for tbl in ${MYISAM_TABLES}; do
        db_name="${tbl%%.*}"
        tbl_name="${tbl#*.}"
        mariadb -h "${MYSQL_HOST}" -uroot -p"${MYSQL_PASSWORD}" -e \
            "ALTER TABLE \`${db_name}\`.\`${tbl_name}\` ENGINE=InnoDB ROW_FORMAT=DYNAMIC DELAY_KEY_WRITE=0;"
    done
    echo "[entrypoint] InnoDB migration complete."
fi

echo "[entrypoint] Mod config: EXP=${EXP_MULTIPLIER:-100}x GOLD=${GOLD_MULTIPLIER:-50}x MIL=${MILITARY_MULTIPLIER:-50}x SKILL_MAX=${SKILL_MAX:-500} SPEED=+${PLAYER_SPEED_BONUS:-360} AUTO_VIP=${AUTO_VIP:-1}"

supervise "chatserver" ./chatserver &
SUPERVISOR_PIDS="$SUPERVISOR_PIDS $!"
sleep 1

if [ "${ENABLE_UPDATE_SERVER}" = "1" ]; then
    supervise "update_server" ./update_server &
    SUPERVISOR_PIDS="$SUPERVISOR_PIDS $!"
fi

echo "[entrypoint] Advertising SERVER_IP=${SERVER_IP}"
for area in $AREAS; do
    supervise "area-${area}" ./server -a "${area}" &
    SUPERVISOR_PIDS="$SUPERVISOR_PIDS $!"
    sleep 0.2
done

echo "[entrypoint] Astonia 3 Server is up (supervised)! Areas: ${AREAS}"
wait
