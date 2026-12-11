#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
PYTHON="${BIOISOSTERE_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
HOST="${BIOISOSTERE_HOST:-127.0.0.1}"
PORT="${BIOISOSTERE_PORT:-8765}"
BASE_URL="${BIOISOSTERE_BASE_URL:-http://$HOST:$PORT}"
PID_FILE="$PROJECT_ROOT/results/application/web_service.pid"
LOG_FILE="$PROJECT_ROOT/results/application/web_service.log"
SERVICE_PATTERN="uvicorn bioisostere_pipeline.application.service:app"

read_pid() {
  [[ -f "$PID_FILE" ]] || return 1
  local value
  value="$(tr -dc '0-9' < "$PID_FILE")"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || return 1
  printf '%s' "$value"
}

is_service_pid() {
  local pid="$1"
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq "$SERVICE_PATTERN"
}

wait_for_health() {
  local attempt
  for attempt in $(seq 1 30); do
    if curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_service() {
  local pid
  if pid="$(read_pid)" && is_service_pid "$pid"; then
    echo "服务已运行：PID $pid · $BASE_URL"
    return 0
  fi
  if curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
    echo "拒绝启动：$BASE_URL 已有服务响应，但 PID 文件无法确认其归属。" >&2
    return 1
  fi
  [[ -x "$PYTHON" ]] || { echo "Python 不可执行：$PYTHON" >&2; return 1; }
  mkdir -p "$(dirname -- "$LOG_FILE")"
  cd "$PROJECT_ROOT"
  setsid "$PYTHON" -m uvicorn bioisostere_pipeline.application.service:app \
    --host "$HOST" --port "$PORT" >> "$LOG_FILE" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$PID_FILE"
  if wait_for_health; then
    echo "M13 服务已启动：PID $pid · $BASE_URL"
    return 0
  fi
  echo "服务未在 30 秒内就绪；请检查 $LOG_FILE" >&2
  is_service_pid "$pid" && kill "$pid" || true
  return 1
}

stop_service() {
  local pid
  if ! pid="$(read_pid)"; then
    echo "PID 文件为空；没有可安全停止的服务。"
    return 0
  fi
  if ! is_service_pid "$pid"; then
    echo "PID $pid 不是本项目 uvicorn，拒绝发送信号；请人工核对。" >&2
    return 1
  fi
  kill "$pid"
  local attempt
  for attempt in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      printf '\n' > "$PID_FILE"
      echo "服务已停止：PID $pid"
      return 0
    fi
    sleep 1
  done
  echo "PID $pid 未在 20 秒内退出；未发送强制终止信号。" >&2
  return 1
}

status_service() {
  local pid=""
  pid="$(read_pid || true)"
  if [[ -n "$pid" ]] && is_service_pid "$pid"; then
    echo "进程：运行中 · PID $pid"
  else
    echo "进程：未确认"
  fi
  curl -fsS "$BASE_URL/health" | "$PYTHON" -m json.tool
}

test_service() {
  cd "$PROJECT_ROOT"
  "$PYTHON" scripts/application/validate_running_service.py --base-url "$BASE_URL"
}

usage() {
  cat <<EOF
用法：scripts/application/web_service.sh <命令>

命令：
  start    后台启动 M13 网站并等待健康检查
  stop     只停止 PID 文件确认属于本项目的 uvicorn
  restart  安全停止后重新启动
  status   显示 PID 与 /health JSON
  test     运行真实 HTTP/M13 推理验收并写入 runtime_validation.json
  logs     显示最近 80 行服务日志

可选环境变量：BIOISOSTERE_HOST、BIOISOSTERE_PORT、BIOISOSTERE_BASE_URL、BIOISOSTERE_PYTHON
EOF
}

case "${1:-}" in
  start) start_service ;;
  stop) stop_service ;;
  restart) stop_service; start_service ;;
  status) status_service ;;
  test) test_service ;;
  logs) tail -80 "$LOG_FILE" ;;
  *) usage; exit 2 ;;
esac
