#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
RESULT_ROOT="$PROJECT_ROOT/results/application/modeling/m11_on_m12_cuda7_bs8192"
RUN_SCRIPT="$PROJECT_ROOT/scripts/application/run_m11_on_m12_cuda7_bs8192_background.sh"
CONSOLE_LOG="$RESULT_ROOT/background_console.log"
PID_FILE="$RESULT_ROOT/background.pid"

mkdir -p "$RESULT_ROOT"
if [[ -e "$RESULT_ROOT/COMPLETE" ]]; then
  echo "M11-on-M12 已完成，拒绝重复提交" >&2
  exit 40
fi
if [[ -f "$PID_FILE" ]]; then
  EXISTING_PID="$(tr -cd '0-9' < "$PID_FILE")"
  if [[ -n "$EXISTING_PID" ]] && kill -0 "$EXISTING_PID" 2>/dev/null; then
    echo "M11-on-M12 后台任务已在运行，PID=$EXISTING_PID" >&2
    exit 41
  fi
fi
if [[ -s "$RESULT_ROOT/train/last.pt" ]]; then
  echo "检测到部分训练状态，请使用恢复脚本，拒绝从头覆盖" >&2
  exit 42
fi

setsid nohup "$RUN_SCRIPT" >> "$CONSOLE_LOG" 2>&1 < /dev/null &
BACKGROUND_PID=$!
printf '%s\n' "$BACKGROUND_PID" > "$PID_FILE"
echo "M11-on-M12 后台任务已提交：PID=$BACKGROUND_PID"
echo "日志：$CONSOLE_LOG"

