#!/usr/bin/env bash
# Build the Cardinal wheel, install it into an empty venv and run it end to end.
#
#   scripts/check_wheel.sh
#
# The venv gets only the wheel and its runtime dependencies, at the versions in
# uv.lock (exported as constraints), so a missing dependency or a file left out of
# the wheel fails here. The smoke run (scripts/wheel_smoke.py) is offline and uses
# no model weights. Needs ffmpeg and ffprobe on PATH for the documentary.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cd "$repo"
rm -rf dist
uv build --quiet
wheel="$(ls dist/cardinal_vlm-*.whl)"
echo "wheel: $wheel ($(du -h "$wheel" | cut -f1))"

uv export --frozen --no-dev --no-emit-project --no-hashes --quiet \
    --format requirements.txt -o "$work/constraints.txt"
uv venv --quiet --python 3.12 "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" -c "$work/constraints.txt" "$wheel"

# Run from the work folder, away from the repo, so nothing imports the source tree.
cd "$work"
"$work/venv/bin/cardinal" --version
"$work/venv/bin/python" -I "$repo/scripts/wheel_smoke.py" "$work/smoke"
