#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
BACKEND="${BACKEND:-deepseek-flash}"
METHOD="${METHOD:-polymind}"
MODEL="${MODEL:-deepseek-flash}"
VENV_DIR="${VENV_DIR:-$APP_DIR/.venv}"

cd "$APP_DIR"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install -r requirements.txt
"$VENV_DIR/bin/pip" install --no-deps -e .

if [ "${DEPLOY_MODE:-foreground}" = "systemd" ]; then
  sudo cp deploy/polymind.service /etc/systemd/system/polymind.service
  sudo systemctl daemon-reload
  sudo systemctl enable --now polymind.service
  sudo systemctl status polymind.service --no-pager
elif [ "${DEPLOY_MODE:-foreground}" = "docker" ]; then
  docker compose up -d --build
else
  set -a
  [ -f ".env" ] && . ./.env
  set +a
  exec "$VENV_DIR/bin/polymind-serve" \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --method "$METHOD" \
    --host "$HOST" \
    --port "$PORT"
fi
