#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
cd "${SCRIPT_DIR}"

PYTHON_BIN="../enter/envs/agent/bin/python"
REDIS_BIN="$(realpath -m ../local/redis-stack-server-6.2.6/bin/redis-stack-server)"
REDIS_CLI="$(realpath -m ../local/redis-stack-server-6.2.6/bin/redis-cli)"
REDIS_DATA_DIR="$(realpath -m ../local/redis-stack-data)"
REDIS_LOG="$(realpath -m ../local/redis-stack-log/redis-stack.log)"
REDIS_HOST="127.0.0.1"
REDIS_PORT="6379"

BACKEND_LOG="${AGENT_BACKEND_LOG:-data/backend_log.txt}"
STARTED_REDIS=0
UVICORN_PID=""
STOP_EXISTING_SERVICES_ON_EXIT="${AGENT_STOP_EXISTING_SERVICES_ON_EXIT:-0}"

redis_ready() {
  "${REDIS_CLI}" -h "${REDIS_HOST}" -p "${REDIS_PORT}" ping >/dev/null 2>&1
}

start_redis() {
  if redis_ready; then
    echo "Redis ready on ${REDIS_HOST}:${REDIS_PORT}"
    if [ "${STOP_EXISTING_SERVICES_ON_EXIT}" = "1" ]; then
      STARTED_REDIS=1
    fi
    return
  fi

  mkdir -p "${REDIS_DATA_DIR}" "$(dirname "${REDIS_LOG}")"
  echo "Starting Redis Stack on ${REDIS_HOST}:${REDIS_PORT}"
  "${REDIS_BIN}" \
    --dir "${REDIS_DATA_DIR}" \
    --bind "${REDIS_HOST}" \
    --port "${REDIS_PORT}" \
    --appendonly yes \
    --daemonize yes \
    --logfile "${REDIS_LOG}"
  STARTED_REDIS=1

  for _ in $(seq 1 60); do
    if redis_ready; then
      echo "Redis ready on ${REDIS_HOST}:${REDIS_PORT}"
      return
    fi
    sleep 1
  done

  echo "Redis failed to become ready. Last log lines:" >&2
  tail -n 120 "${REDIS_LOG}" >&2 || true
  exit 1
}

wait_until_redis_stopped() {
  for _ in $(seq 1 30); do
    if ! redis_ready; then
      return
    fi
    sleep 1
  done
}

stop_redis() {
  if [ "${STARTED_REDIS}" != "1" ]; then
    return
  fi
  if ! redis_ready; then
    return
  fi
  echo "Stopping Redis started by this script"
  "${REDIS_CLI}" -h "${REDIS_HOST}" -p "${REDIS_PORT}" shutdown nosave >/dev/null 2>&1 || true
  wait_until_redis_stopped
}

stop_uvicorn() {
  if [ -n "${UVICORN_PID}" ] && kill -0 "${UVICORN_PID}" 2>/dev/null; then
    kill "${UVICORN_PID}" 2>/dev/null || true
    wait "${UVICORN_PID}" 2>/dev/null || true
  fi
}

wait_until_pid_stopped() {
  local pid="$1"
  for _ in $(seq 1 30); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      return
    fi
    sleep 1
  done
}

listener_pids_for_port() {
  local port="$1"
  "${PYTHON_BIN}" - "${port}" <<'PY'
import os
import sys
from pathlib import Path

port = int(sys.argv[1])
uid = os.getuid()
inodes: set[str] = set()

for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
    try:
        lines = table.read_text(encoding="utf-8").splitlines()[1:]
    except OSError:
        continue
    for line in lines:
        fields = line.split()
        if len(fields) < 10 or fields[3] != "0A":
            continue
        local_port = int(fields[1].rsplit(":", 1)[1], 16)
        if local_port == port:
            inodes.add(fields[9])

if not inodes:
    raise SystemExit(0)

pids: set[int] = set()
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        if proc.stat().st_uid != uid:
            continue
    except OSError:
        continue
    fd_dir = proc / "fd"
    try:
        fds = list(fd_dir.iterdir())
    except OSError:
        continue
    for fd in fds:
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("socket:[") and target[8:-1] in inodes:
            pids.add(int(proc.name))
            break

for pid in sorted(pids):
    print(pid)
PY
}

force_stop_port_listeners() {
  local service="$1"
  local port="$2"
  local pids

  pids="$(listener_pids_for_port "${port}" || true)"
  if [ -z "${pids}" ]; then
    echo "${service} port ${port} is free"
    return
  fi

  echo "${service} port ${port} still has listeners: ${pids}"
  for pid in ${pids}; do
    if [ -n "${UVICORN_PID}" ] && [ "${pid}" = "${UVICORN_PID}" ]; then
      continue
    fi
    echo "Stopping ${service} listener pid=${pid}"
    kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true
  done

  for _ in $(seq 1 10); do
    pids="$(listener_pids_for_port "${port}" || true)"
    if [ -z "${pids}" ]; then
      echo "${service} port ${port} released"
      return
    fi
    sleep 1
  done

  pids="$(listener_pids_for_port "${port}" || true)"
  for pid in ${pids}; do
    echo "Force stopping ${service} listener pid=${pid}"
    kill -9 -- "-${pid}" 2>/dev/null || kill -9 "${pid}" 2>/dev/null || true
  done

  for _ in $(seq 1 10); do
    pids="$(listener_pids_for_port "${port}" || true)"
    if [ -z "${pids}" ]; then
      echo "${service} port ${port} released"
      return
    fi
    sleep 1
  done

  pids="$(listener_pids_for_port "${port}" || true)"
  if [ -n "${pids}" ]; then
    echo "WARNING: ${service} port ${port} still has listeners after cleanup: ${pids}" >&2
  fi
}

cleanup() {
  status=$?
  trap - EXIT INT TERM
  stop_uvicorn
  stop_redis
  if [ "${STARTED_REDIS}" = "1" ] || [ "${STOP_EXISTING_SERVICES_ON_EXIT}" = "1" ]; then
    force_stop_port_listeners "Redis" "${REDIS_PORT}"
  fi
  exit "${status}"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_redis

if [ "$#" -eq 0 ]; then
  set -- --host 127.0.0.1 --port 8000
fi
mkdir -p "$(dirname "${BACKEND_LOG}")"
echo "Starting backend; log=${BACKEND_LOG}"
"${PYTHON_BIN}" -m uvicorn backend.main:app "$@" >>"${BACKEND_LOG}" 2>&1 &
UVICORN_PID=$!
wait "${UVICORN_PID}"
