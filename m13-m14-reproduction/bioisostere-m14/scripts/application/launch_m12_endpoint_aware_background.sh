#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
RESULT_ROOT="$PROJECT_ROOT/results/application/modeling/m12_endpoint_aware_full"
RUN_SCRIPT="$PROJECT_ROOT/scripts/application/run_m12_endpoint_aware_background.sh"
CONSOLE_LOG="$RESULT_ROOT/background_console.log"
PID_FILE="$RESULT_ROOT/background.pid"

mkdir -p "$RESULT_ROOT"
if [[ -f "$PID_FILE" ]]; then
  EXISTING_PID="$(tr -cd '0-9' < "$PID_FILE")"
  if [[ -n "$EXISTING_PID" ]] && kill -0 "$EXISTING_PID" 2>/dev/null; then
    echo "M12 后台任务已在运行，PID=$EXISTING_PID" >&2
    exit 1
  fi
fi

setsid nohup "$RUN_SCRIPT" > "$CONSOLE_LOG" 2>&1 < /dev/null &
BACKGROUND_PID=$!
printf '%s\n' "$BACKGROUND_PID" > "$PID_FILE"
echo "M12 后台任务已启动：PID=$BACKGROUND_PID"
echo "日志：$CONSOLE_LOG"

