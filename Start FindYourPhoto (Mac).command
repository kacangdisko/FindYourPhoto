#!/usr/bin/env bash
set -u

cd "$(dirname "$0")"
if [ -d ".runtime/app" ]; then
    cd ".runtime"
fi

pause_and_exit() {
    local code="${1:-1}"
    echo ""
    read -r -p "Press Enter to close this window..."
    exit "$code"
}

echo "========================================="
echo "  FindYourPhoto"
echo "========================================="
echo ""

VENV_PY=".venv/bin/python"

find_python() {
    local candidates=(
        "/opt/homebrew/bin/python3.12"
        "/opt/homebrew/bin/python3.13"
        "/opt/homebrew/bin/python3.11"
        "/opt/homebrew/bin/python3"
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
        "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
        "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"
        "/usr/local/bin/python3"
    )
    for name in python3.12 python3.13 python3.11 python3.10; do
        if command -v "$name" >/dev/null 2>&1; then
            candidates+=("$(command -v "$name")")
        fi
    done
    # Only test /usr/bin/python3 if Xcode Command Line Tools are already installed,
    # otherwise macOS pops up an unwanted install prompt.
    if xcode-select -p >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
        candidates+=("$(command -v python3)")
    fi

    for py in "${candidates[@]}"; do
        if [ -x "$py" ] && "$py" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
            echo "$py"
            return 0
        fi
    done
    return 1
}

find_uv() {
    for candidate in "$(command -v uv 2>/dev/null || true)" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -c "import gradio, torch, transformers" >/dev/null 2>&1; then
    echo "First-time setup: preparing FindYourPhoto on this Mac."
    echo "This takes a few minutes once. Future launches will open in seconds."
    echo ""

    PYTHON_BIN="$(find_python || true)"
    if [ -n "$PYTHON_BIN" ]; then
        echo "Using Python: $PYTHON_BIN"
        if [ ! -x "$VENV_PY" ]; then
            "$PYTHON_BIN" -m venv .venv || {
                echo "Could not create the local Python environment."
                pause_and_exit 1
            }
        fi
        "$VENV_PY" -m pip install --upgrade pip || true
        echo "Installing photo search libraries..."
        "$VENV_PY" -m pip install torch torchvision || {
            echo "Could not install PyTorch. Check your internet connection and try again."
            pause_and_exit 1
        }
        "$VENV_PY" -m pip install -r app/requirements.txt || {
            echo "Could not install required packages. Check your internet connection and try again."
            pause_and_exit 1
        }
        "$VENV_PY" -m pip install pillow-heif >/dev/null 2>&1 || true
    else
        echo "Python 3.10+ was not found. Installing a private Python automatically via uv..."
        UV_BIN="$(find_uv || true)"
        if [ -z "$UV_BIN" ]; then
            curl -LsSf https://astral.sh/uv/install.sh | sh || {
                echo "Automatic Python download failed."
                echo "Please install Python 3.12 from https://www.python.org/downloads/macos/ and double-click this file again."
                pause_and_exit 1
            }
            UV_BIN="$(find_uv || true)"
        fi
        if [ -z "$UV_BIN" ]; then
            echo "Could not find uv after installation."
            echo "Please install Python 3.12 from https://www.python.org/downloads/macos/ and double-click this file again."
            pause_and_exit 1
        fi
        "$UV_BIN" venv --python 3.12 .venv || {
            echo "Could not set up the local Python environment."
            pause_and_exit 1
        }
        echo "Installing photo search libraries..."
        "$UV_BIN" pip install --python "$VENV_PY" torch torchvision || {
            echo "Could not install PyTorch. Check your internet connection and try again."
            pause_and_exit 1
        }
        "$UV_BIN" pip install --python "$VENV_PY" -r app/requirements.txt || {
            echo "Could not install required packages. Check your internet connection and try again."
            pause_and_exit 1
        }
        "$UV_BIN" pip install --python "$VENV_PY" pillow-heif >/dev/null 2>&1 || true
    fi
    echo ""
fi

"$VENV_PY" -m app.launcher
status=$?
if [ "$status" -ne 0 ]; then
    pause_and_exit "$status"
fi
