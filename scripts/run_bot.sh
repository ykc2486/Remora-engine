#!/usr/bin/env bash
# Quick single-instance launcher for the Remora lichess-bot daemon.
# Usage:
#   ./scripts/run_bot.sh          # run in foreground (Ctrl+C to stop)
#   ./scripts/run_bot.sh bg       # run in background (nohup)
#   ./scripts/run_bot.sh stop     # stop running instance
#   ./scripts/run_bot.sh status   # show running status
#   ./scripts/run_bot.sh log      # tail live log

set -euo pipefail

BOT_PY="/home/ykc2486/lichess-bot/.venv/bin/python"
BOT_SCRIPT="/home/ykc2486/lichess-bot/lichess-bot.py"
BOT_CONFIG="/home/ykc2486/lichess-bot/config.yml"
LOG_FILE="/home/ykc2486/draw-chess/runs/lichess_bot.log"
PID_FILE="/home/ykc2486/draw-chess/runs/lichess_bot.pid"

mkdir -p "$(dirname "$LOG_FILE")"

stop_existing() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "Stopping lichess-bot (PID $pid)..."
      kill "$pid" 2>/dev/null || true
      sleep 1
    fi
    rm -f "$PID_FILE"
  fi
  if pgrep -f "$BOT_SCRIPT" >/dev/null 2>&1; then
    echo "Stopping stray lichess-bot processes..."
    pkill -f "$BOT_SCRIPT" 2>/dev/null || true
    sleep 1
  fi
}

cmd="${1:-fg}"

case "$cmd" in
  stop)
    stop_existing
    echo "Bot stopped."
    ;;
  status)
    if pgrep -af "$BOT_SCRIPT" >/dev/null 2>&1; then
      pgrep -af "$BOT_SCRIPT"
    else
      echo "Bot is not running."
    fi
    ;;
  log)
    tail -n 30 -f "$LOG_FILE"
    ;;
  bg)
    stop_existing
    nohup "$BOT_PY" "$BOT_SCRIPT" --config "$BOT_CONFIG" --logfile "$LOG_FILE" >/dev/null 2>&1 &
    echo $! > "$PID_FILE"
    echo "Bot started in background (PID $!). Log: $LOG_FILE"
    ;;
  fg|start)
    stop_existing
    exec "$BOT_PY" "$BOT_SCRIPT" --config "$BOT_CONFIG" --logfile "$LOG_FILE"
    ;;
  *)
    echo "Usage: $0 {fg|bg|stop|status|log}"
    exit 1
    ;;
esac
