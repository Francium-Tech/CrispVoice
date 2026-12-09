#!/bin/sh
# One-shot setup: builds the project environment inside this folder.
# Python and uv come from mise only, pinned in mise.toml; uv is never allowed
# to download an interpreter itself. ./uninstall.sh removes everything.
#
# Requirements: mise (https://mise.jdx.dev).
# Tested on macOS (Apple Silicon); Linux x86_64 should work (CPU wheels).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

command -v mise >/dev/null 2>&1 || {
    echo "error: mise is required; it provides Python and uv for this project."
    echo "  https://mise.jdx.dev/getting-started.html"
    exit 1
}

echo "==> [1/5] Installing the pinned toolchain from mise.toml (Python, uv, deep-filter)"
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

echo "==> [2/5] Main environment (.venv): pipeline + ClearerVoice clarity stage"
uv venv --clear --python "$PY" .venv
# Versions pinned to the set the current pipeline was A/B tested with.
uv pip install --python .venv/bin/python $TORCH_INDEX \
    "torch==2.15.0" "torchaudio==2.11.1" "numpy==1.26.4" \
    "clearvoice==0.1.2" "soundfile" "imageio-ffmpeg"

echo "==> [3/5] Linking DeepFilterNet (Rust build from mise) into .venv/bin"
ln -sf "$(mise which deep-filter)" .venv/bin/deep-filter

echo "==> [4/5] Fetching the MossFormer2 checkpoint (~211 MB, one time)"
# Runs never touch the network: warm the model on one second of silence so
# ClearVoice downloads its checkpoint into models/clearvoice now.
SIL="$(mktemp -t crispvoice).wav"
.venv/bin/python -c "import numpy, soundfile, sys; soundfile.write(sys.argv[1], numpy.zeros(48000, 'float32'), 48000)" "$SIL"
.venv/bin/python cv_runner.py "$SIL" "$SIL.out.wav" >/dev/null
rm -f "$SIL" "$SIL.out.wav"

echo "==> [5/5] Verifying installation"
.venv/bin/python -c "import clearvoice, imageio_ffmpeg, soundfile; print('ok: main env')"
.venv/bin/deep-filter --version
chmod +x enhance uninstall.sh

echo
echo "Done. Try it:  ./enhance your_recording.mp3"
