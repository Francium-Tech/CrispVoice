#!/bin/sh
# One-shot setup: builds the two project environments inside this folder.
# Python and uv come from mise only, pinned in mise.toml; uv is never allowed
# to download an interpreter itself. ./uninstall.sh removes everything.
#
# Requirements: mise (https://mise.jdx.dev) and curl.
# Tested on macOS (Apple Silicon); Linux x86_64 should work (CPU wheels).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

command -v mise >/dev/null 2>&1 || {
    echo "error: mise is required; it provides Python and uv for this project."
    echo "  https://mise.jdx.dev/getting-started.html"
    exit 1
}

echo "==> [1/4] Installing the pinned toolchain from mise.toml (Python, uv)"
mise trust --quiet "$DIR/mise.toml"
mise install
# Put mise's Python and uv first on PATH for the rest of this script, and
# forbid uv from fetching an interpreter of its own.
eval "$(mise env)"
export UV_PYTHON_DOWNLOADS=never
PY="$(mise which python)"
echo "    python: $PY"
echo "    uv:     $(mise which uv)"

if [ "$(uname)" = "Linux" ]; then
    TORCH_INDEX="--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple"
else
    TORCH_INDEX=""
fi

echo "==> [2/4] Main environment (.venv): pipeline + ClearerVoice clarity stage"
uv venv --python "$PY" .venv
# Versions pinned to the set the current pipeline was A/B tested with.
uv pip install --python .venv/bin/python $TORCH_INDEX \
    "torch==2.15.0" "torchaudio==2.11.1" "numpy==1.26.4" \
    "clearvoice==0.1.2" "soundfile" "imageio-ffmpeg"
# The MossFormer2_SE_48K checkpoint (~211 MB) downloads into
# models/clearvoice on first run.

echo "==> [3/4] DeepFilterNet environment (.venv-dfn; needs an older torch)"
uv venv --python "$PY" .venv-dfn
uv pip install --python .venv-dfn/bin/python $TORCH_INDEX \
    "deepfilternet==0.5.6" "torch==2.1.2" "torchaudio==2.1.2" "numpy<2" soundfile

echo "==> [4/4] Verifying installation"
.venv/bin/python -c "import clearvoice, imageio_ffmpeg, soundfile; print('ok: main env')"
.venv-dfn/bin/deepFilter --help >/dev/null && echo "ok: deepFilter"
chmod +x enhance uninstall.sh

echo
echo "Done. Try it:  ./enhance your_recording.mp3"
