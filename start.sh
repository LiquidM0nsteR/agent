#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONFIG_PATH="${AGENT_CONFIG:-config.json}"
BOOTSTRAP_PYTHON="${CONFIG_PYTHON_BIN:-$(command -v python3 || command -v python)}"
STARTED_REDIS=0
STARTED_VLLM=0
UVICORN_PID=""
VLLM_PID=""

load_config() {
  "${BOOTSTRAP_PYTHON}" - "${CONFIG_PATH}" <<'PYCFG'
import json
import shlex
import sys
from pathlib import Path

config_path = Path(sys.argv[1]).expanduser()
if not config_path.is_absolute():
    config_path = Path.cwd() / config_path
cfg = json.loads(config_path.read_text(encoding="utf-8"))
base = config_path.parent


def get(path, default=None):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def resolve(value):
    if value in (None, ""):
        return ""
    value = str(value)
    path = Path(value).expanduser()
    if not path.is_absolute() and ("/" in value or value.startswith(".")):
        path = base / path
    return str(path)


def emit(name, value):
    print(f"{name}={shlex.quote(str(value))}")


def emit_bool(name, value):
    emit(name, "1" if bool(value) else "0")

emit("PYTHON_BIN", resolve(get("python.bin", sys.executable)))
emit("PATH_PREFIX", resolve(get("python.path_prefix", "")))
emit("CONFIG_PYTHONPATH", ":".join(resolve(p) for p in get("python.pythonpath", [])))
for key, value in get("python.env", {}).items():
    emit(f"PY_ENV_{key}", value)

emit_bool("REDIS_ENABLED", get("redis.enabled", True))
emit("REDIS_BIN", resolve(get("redis.bin", "redis-stack-server")))
emit("REDIS_CLI", resolve(get("redis.cli", "redis-cli")))
emit("REDIS_HOST", get("redis.host", "127.0.0.1"))
emit("REDIS_PORT", get("redis.port", 6379))
emit("REDIS_DATA_DIR", resolve(get("redis.data_dir", "data/redis")))
emit("REDIS_LOG", resolve(get("redis.log", "data/logs/redis-stack.log")))
emit_bool("REDIS_APPENDONLY", get("redis.appendonly", True))
emit_bool("REDIS_DAEMONIZE", get("redis.daemonize", True))
emit("REDIS_STARTUP_TIMEOUT", get("redis.startup_timeout_seconds", 60))
emit_bool("REDIS_STOP_EXISTING_ON_EXIT", get("redis.stop_existing_services_on_exit", False))

emit_bool("VLLM_ENABLED", get("vllm.enabled", True))
emit("VLLM_MODEL_PATH", resolve(get("vllm.model_path", "")))
emit("VLLM_SERVED_MODEL_NAME", get("vllm.served_model_name", get("vllm.model_path", "")))
emit("VLLM_HOST", get("vllm.host", "127.0.0.1"))
emit("VLLM_PORT", get("vllm.port", 8001))
emit("VLLM_TENSOR_PARALLEL_SIZE", get("vllm.tensor_parallel_size", 1))
emit("VLLM_PIPELINE_PARALLEL_SIZE", get("vllm.pipeline_parallel_size", 1))
emit("VLLM_DATA_PARALLEL_SIZE", get("vllm.data_parallel_size", 1))
emit("VLLM_GPU_MEMORY_UTILIZATION", get("vllm.gpu_memory_utilization", 0.9))
emit("VLLM_MAX_MODEL_LEN", get("vllm.max_model_len", 32768))
emit("VLLM_DTYPE", get("vllm.dtype", "auto"))
emit("VLLM_QUANTIZATION", get("vllm.quantization", "") or "")
emit("VLLM_KV_CACHE_DTYPE", get("vllm.kv_cache_dtype", "auto"))
emit("VLLM_MAX_NUM_SEQS", get("vllm.max_num_seqs", "") or "")
emit("VLLM_MAX_NUM_BATCHED_TOKENS", get("vllm.max_num_batched_tokens", "") or "")
emit_bool("VLLM_TRUST_REMOTE_CODE", get("vllm.trust_remote_code", True))
emit_bool("VLLM_ENFORCE_EAGER", get("vllm.enforce_eager", False))
emit_bool("VLLM_ENABLE_AUTO_TOOL_CHOICE", get("vllm.enable_auto_tool_choice", False))
emit("VLLM_TOOL_CALL_PARSER", get("vllm.tool_call_parser", "") or "")
emit("VLLM_GENERATION_CONFIG", get("vllm.generation_config", "") or "")
emit("VLLM_LIMIT_MM_PER_PROMPT", json.dumps(get("vllm.limit_mm_per_prompt", {}), separators=(",", ":")))
emit("VLLM_LOG", resolve(get("vllm.log", "data/logs/vllm.log")))
emit("VLLM_PID_FILE", resolve(get("vllm.pid_file", "data/logs/vllm.pid")))
emit("VLLM_STARTUP_TIMEOUT", get("vllm.startup_timeout_seconds", 600))
emit("VLLM_SHUTDOWN_TIMEOUT", get("vllm.shutdown_timeout_seconds", 60))
emit_bool("VLLM_STOP_ON_EXIT", get("vllm.stop_on_exit", True))
emit("VLLM_EXTRA_ARGS", "\n".join(str(x) for x in get("vllm.extra_args", [])))

emit_bool("BACKEND_ENABLED", get("backend.enabled", True))
emit("BACKEND_APP", get("backend.app", "backend.main:app"))
emit("BACKEND_HOST", get("backend.host", "127.0.0.1"))
emit("BACKEND_PORT", get("backend.port", 8000))
emit("BACKEND_LOG", resolve(get("backend.log", "data/logs/backend.log")))
emit("BACKEND_PID_FILE", resolve(get("backend.pid_file", "data/logs/backend.pid")))
emit("BACKEND_EXTRA_ARGS", "\n".join(str(x) for x in get("backend.extra_args", [])))

emit_bool("BENCHMARK_ENABLED", get("benchmark.enabled", False))
emit("BENCHMARK_ARGS", "\n".join(str(x) for x in get("benchmark.args", [])))
emit("BENCHMARK_BACKEND_STARTUP_TIMEOUT", get("benchmark.backend_startup_timeout_seconds", 120))

for section in ("llm", "memory", "web"):
    for key, value in get(section, {}).items():
        if key.isupper():
            emit(f"APP_ENV_{key}", value)
PYCFG
}

eval "$(load_config)"

if [ -n "${PATH_PREFIX}" ]; then
  export PATH="${PATH_PREFIX}:${PATH}"
fi
if [ -n "${CONFIG_PYTHONPATH}" ]; then
  export PYTHONPATH="${CONFIG_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
fi
for name in ${!PY_ENV_@}; do
  export "${name#PY_ENV_}=${!name}"
done
for name in ${!APP_ENV_@}; do
  export "${name#APP_ENV_}=${!name}"
done

append_no_proxy_entry() {
  local entry="$1"
  [ -n "${entry}" ] || return
  local current="${NO_PROXY:-}"
  case ",${current}," in
    *,"${entry}",*) ;;
    *) current="${current:+${current},}${entry}" ;;
  esac
  export NO_PROXY="${current}"
  export no_proxy="${current}"
}

ensure_local_no_proxy() {
  append_no_proxy_entry "127.0.0.1"
  append_no_proxy_entry "localhost"
  append_no_proxy_entry "::1"
  append_no_proxy_entry "0.0.0.0"
  append_no_proxy_entry "${REDIS_HOST}"
  append_no_proxy_entry "${VLLM_HOST}"
  append_no_proxy_entry "${BACKEND_HOST}"
}

ensure_local_no_proxy

read_extra_args() {
  local value="$1"
  local -n target="$2"
  if [ -n "${value}" ]; then
    while IFS= read -r arg; do
      [ -n "${arg}" ] && target+=("${arg}")
    done <<< "${value}"
  fi
}

redis_ready() {
  [ "${REDIS_ENABLED}" = "1" ] && "${REDIS_CLI}" -h "${REDIS_HOST}" -p "${REDIS_PORT}" ping >/dev/null 2>&1
}

start_redis() {
  if [ "${REDIS_ENABLED}" != "1" ]; then
    return
  fi
  if redis_ready; then
    echo "Redis ready on ${REDIS_HOST}:${REDIS_PORT}"
    if [ "${REDIS_STOP_EXISTING_ON_EXIT}" = "1" ]; then
      STARTED_REDIS=1
    fi
    return 0
  fi

  mkdir -p "${REDIS_DATA_DIR}" "$(dirname "${REDIS_LOG}")"
  local appendonly="no"
  local daemonize="no"
  [ "${REDIS_APPENDONLY}" = "1" ] && appendonly="yes"
  [ "${REDIS_DAEMONIZE}" = "1" ] && daemonize="yes"
  echo "Starting Redis Stack on ${REDIS_HOST}:${REDIS_PORT}; log=${REDIS_LOG}"
  "${REDIS_BIN}" \
    --dir "${REDIS_DATA_DIR}" \
    --bind "${REDIS_HOST}" \
    --port "${REDIS_PORT}" \
    --appendonly "${appendonly}" \
    --daemonize "${daemonize}" \
    --logfile "${REDIS_LOG}"
  STARTED_REDIS=1

  for _ in $(seq 1 "${REDIS_STARTUP_TIMEOUT}"); do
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

vllm_ready() {
  [ "${VLLM_ENABLED}" = "1" ] || return 1
  "${PYTHON_BIN}" - "${VLLM_HOST}" "${VLLM_PORT}" <<'PYCHECK' >/dev/null 2>&1
import sys
import urllib.request
host, port = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=2) as resp:
        raise SystemExit(0 if 200 <= resp.status < 500 else 1)
except Exception:
    raise SystemExit(1)
PYCHECK
}

# 检查后端端口是否已经可以接收 benchmark 请求。
backend_ready() {
  [ "${BACKEND_ENABLED}" = "1" ] || return 1
  "${PYTHON_BIN}" - "${BACKEND_HOST}" "${BACKEND_PORT}" <<'PYCHECK' >/dev/null 2>&1
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
sock = socket.socket()
sock.settimeout(2)
try:
    sock.connect((host, port))
except Exception:
    raise SystemExit(1)
finally:
    sock.close()
PYCHECK
}

start_vllm() {
  if [ "${VLLM_ENABLED}" != "1" ]; then
    return
  fi
  if vllm_ready; then
    echo "vLLM ready on ${VLLM_HOST}:${VLLM_PORT}"
    return
  fi

  mkdir -p "$(dirname "${VLLM_LOG}")"
  local args=(-m vllm.entrypoints.openai.api_server)
  args+=(--model "${VLLM_MODEL_PATH}")
  args+=(--served-model-name "${VLLM_SERVED_MODEL_NAME}")
  args+=(--host "${VLLM_HOST}" --port "${VLLM_PORT}")
  args+=(--dtype "${VLLM_DTYPE}" --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}")
  args+=(--max-model-len "${VLLM_MAX_MODEL_LEN}" --kv-cache-dtype "${VLLM_KV_CACHE_DTYPE}")
  [ "${VLLM_TENSOR_PARALLEL_SIZE}" != "1" ] && args+=(--tensor-parallel-size "${VLLM_TENSOR_PARALLEL_SIZE}")
  [ "${VLLM_PIPELINE_PARALLEL_SIZE}" != "1" ] && args+=(--pipeline-parallel-size "${VLLM_PIPELINE_PARALLEL_SIZE}")
  [ "${VLLM_DATA_PARALLEL_SIZE}" != "1" ] && args+=(--data-parallel-size "${VLLM_DATA_PARALLEL_SIZE}")
  [ "${VLLM_TRUST_REMOTE_CODE}" = "1" ] && args+=(--trust-remote-code)
  [ "${VLLM_ENFORCE_EAGER}" = "1" ] && args+=(--enforce-eager)
  [ "${VLLM_ENABLE_AUTO_TOOL_CHOICE}" = "1" ] && args+=(--enable-auto-tool-choice)
  [ -n "${VLLM_TOOL_CALL_PARSER}" ] && args+=(--tool-call-parser "${VLLM_TOOL_CALL_PARSER}")
  [ -n "${VLLM_QUANTIZATION}" ] && args+=(--quantization "${VLLM_QUANTIZATION}")
  [ -n "${VLLM_MAX_NUM_SEQS}" ] && args+=(--max-num-seqs "${VLLM_MAX_NUM_SEQS}")
  [ -n "${VLLM_MAX_NUM_BATCHED_TOKENS}" ] && args+=(--max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}")
  [ -n "${VLLM_GENERATION_CONFIG}" ] && args+=(--generation-config "${VLLM_GENERATION_CONFIG}")
  [ "${VLLM_LIMIT_MM_PER_PROMPT}" != "{}" ] && args+=(--limit-mm-per-prompt "${VLLM_LIMIT_MM_PER_PROMPT}")
  read_extra_args "${VLLM_EXTRA_ARGS}" args

  echo "Starting vLLM on ${VLLM_HOST}:${VLLM_PORT}; log=${VLLM_LOG}"
  setsid "${PYTHON_BIN}" "${args[@]}" >>"${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
  STARTED_VLLM=1
  echo "${VLLM_PID}" >"${VLLM_PID_FILE}"

  for _ in $(seq 1 "${VLLM_STARTUP_TIMEOUT}"); do
    if vllm_ready; then
      echo "vLLM ready on ${VLLM_HOST}:${VLLM_PORT}"
      return
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "vLLM exited during startup. Last log lines:" >&2
      tail -n 160 "${VLLM_LOG}" >&2 || true
      exit 1
    fi
    sleep 1
  done
  echo "vLLM failed to become ready. Last log lines:" >&2
  tail -n 160 "${VLLM_LOG}" >&2 || true
  exit 1
}

stop_redis() {
  if [ "${STARTED_REDIS}" = "1" ]; then
    echo "Stopping Redis started by this script"
    "${REDIS_CLI}" -h "${REDIS_HOST}" -p "${REDIS_PORT}" shutdown nosave >/dev/null 2>&1 || true
  fi
}

stop_vllm() {
  if [ "${STARTED_VLLM}" != "1" ] || [ "${VLLM_STOP_ON_EXIT}" != "1" ]; then
    return
  fi
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "Stopping vLLM started by this script"
    kill -- "-${VLLM_PID}" 2>/dev/null || kill "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 "${VLLM_SHUTDOWN_TIMEOUT}"); do
      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        wait "${VLLM_PID}" 2>/dev/null || true
        break
      fi
      sleep 1
    done
    if kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "Force stopping vLLM started by this script"
      kill -KILL -- "-${VLLM_PID}" 2>/dev/null || kill -KILL "${VLLM_PID}" 2>/dev/null || true
      wait "${VLLM_PID}" 2>/dev/null || true
    fi
  fi

  # vLLM父进程异常退出时，worker可能会短暂残留并继续占用GPU。
  local worker_pids=""
  worker_pids="$(pgrep -f 'VLLM::Worker' 2>/dev/null || true)"
  if [ -n "${worker_pids}" ]; then
    echo "Stopping residual vLLM worker processes"
    kill ${worker_pids} 2>/dev/null || true
    for _ in $(seq 1 "${VLLM_SHUTDOWN_TIMEOUT}"); do
      worker_pids="$(pgrep -f 'VLLM::Worker' 2>/dev/null || true)"
      [ -z "${worker_pids}" ] && return
      sleep 1
    done
    worker_pids="$(pgrep -f 'VLLM::Worker' 2>/dev/null || true)"
    if [ -n "${worker_pids}" ]; then
      echo "Force stopping residual vLLM worker processes"
      kill -KILL ${worker_pids} 2>/dev/null || true
    fi
  fi
}

stop_uvicorn() {
  if [ -n "${UVICORN_PID}" ] && kill -0 "${UVICORN_PID}" 2>/dev/null; then
    kill "${UVICORN_PID}" 2>/dev/null || true
    wait "${UVICORN_PID}" 2>/dev/null || true
  fi
}

# 等待后端就绪，保证 benchmark 通过 start.sh 启动的服务执行。
wait_backend_ready() {
  for _ in $(seq 1 "${BENCHMARK_BACKEND_STARTUP_TIMEOUT}"); do
    if backend_ready; then
      echo "Backend ready on ${BACKEND_HOST}:${BACKEND_PORT}"
      return
    fi
    if [ -n "${UVICORN_PID}" ] && ! kill -0 "${UVICORN_PID}" 2>/dev/null; then
      echo "Backend exited before benchmark started. Last log lines:" >&2
      tail -n 160 "${BACKEND_LOG}" >&2 || true
      exit 1
    fi
    sleep 1
  done
  echo "Backend failed to become ready before benchmark. Last log lines:" >&2
  tail -n 160 "${BACKEND_LOG}" >&2 || true
  exit 1
}

# 调用 benchmark/test.py，参数由 config.json 的 benchmark.args 控制。
run_benchmark() {
  local args=(benchmark/test.py)
  read_extra_args "${BENCHMARK_ARGS}" args
  echo "Running benchmark: ${PYTHON_BIN} ${args[*]}"
  "${PYTHON_BIN}" "${args[@]}"
}

cleanup() {
  status=$?
  trap - EXIT INT TERM
  stop_uvicorn || true
  stop_vllm || true
  stop_redis || true
  exit "${status}"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_redis
start_vllm

if [ "${BACKEND_ENABLED}" != "1" ]; then
  echo "Backend disabled in ${CONFIG_PATH}"
  if [ "${BENCHMARK_ENABLED}" = "1" ]; then
    run_benchmark
    exit $?
  fi
  wait
fi

backend_args=(-m uvicorn "${BACKEND_APP}" --host "${BACKEND_HOST}" --port "${BACKEND_PORT}")
read_extra_args "${BACKEND_EXTRA_ARGS}" backend_args
if [ "$#" -gt 0 ]; then
  backend_args+=("$@")
fi

mkdir -p "$(dirname "${BACKEND_LOG}")"
echo "Starting backend on ${BACKEND_HOST}:${BACKEND_PORT}; log=${BACKEND_LOG}"
"${PYTHON_BIN}" "${backend_args[@]}" >>"${BACKEND_LOG}" 2>&1 &
UVICORN_PID=$!
echo "${UVICORN_PID}" >"${BACKEND_PID_FILE}"
if [ "${BENCHMARK_ENABLED}" = "1" ]; then
  wait_backend_ready
  run_benchmark
  exit $?
fi
wait "${UVICORN_PID}"
