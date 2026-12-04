#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export QT_AUTO_SCREEN_SCALE_FACTOR=1
exec "$HOME/venvs/venv-qt6/bin/python" ./tcview.py "$@"
