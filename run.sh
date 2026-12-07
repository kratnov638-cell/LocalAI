#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"

# Text inference is provided by the Go engine on every platform.
if command -v go >/dev/null 2>&1; then
    mkdir -p build
    go build -o build/localai-engine ./cmd/localai-engine
elif [ ! -x build/localai-engine ]; then
    echo "Go 1.23+ is required to build the LocalAI inference engine." >&2
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi

if ! .venv/bin/python -c "import PySide6.QtWidgets; import PIL.Image" >/dev/null 2>&1; then
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python main.py
