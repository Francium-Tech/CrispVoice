#!/bin/sh
# Nuke button: removes everything this project installed, in one go.
# Everything lives in this folder plus the uv download cache (shared wheel
# cache in ~/.cache/uv). Python, uv and deep-filter belong to mise and may be
# shared with other projects, so they are left alone; drop them with
# `mise uninstall python@3.11.18 uv@0.13.13 github:Rikorose/DeepFilterNet@0.5.6`
# if nothing else uses them.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "This will delete the entire project folder:"
echo "  $DIR"
echo "(venv, model weights, scripts, and any audio files in it)"
printf "Continue? [y/N] "
read -r answer
case "$answer" in
    y|Y|yes|YES) ;;
    *) echo "aborted"; exit 1 ;;
esac

# Drop the cached wheels uv downloaded for this project (torch etc., ~1 GB)
if command -v mise >/dev/null 2>&1; then
    mise exec -C "$DIR" -- uv cache clean torch torchaudio clearvoice librosa \
        imageio-ffmpeg numpy scipy 2>/dev/null || true
fi

# Older versions ran DeepFilterNet's Python package, which cached its model
# in the user cache dir.
rm -rf "$HOME/.cache/DeepFilterNet" 2>/dev/null || true

cd /
rm -rf "$DIR"
echo "done - everything removed."
