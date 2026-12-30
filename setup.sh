#!/bin/sh
# Install the exact benchmark outside the policy. Never overwrite a developer's checkout.
set -eu
cd "$(dirname "$0")"
revision=3887a7df8eb57c78dc201614e3feb0b73075d23f
if [ ! -e external/2265 ]; then
    mkdir -p external
    temp=$(mktemp -d external/source.XXXXXXXX)
    git init -q "$temp"
    git -C "$temp" remote add origin https://github.com/brian-muen/2265.git
    git -C "$temp" fetch --depth=1 origin "$revision"
    git -C "$temp" checkout -q --detach FETCH_HEAD
    mv "$temp" external/2265
fi
if [ "$(git -C external/2265 rev-parse HEAD)" != "$revision" ]; then
    echo "Expected the pinned 2265 revision in external/2265" >&2
    exit 1
fi
git -C external/2265 diff --quiet HEAD -- benchmark main.py
if command -v uv >/dev/null 2>&1; then
    uv sync --frozen
elif [ -x .bootstrap/bin/uv ]; then
    .bootstrap/bin/uv sync --frozen
else
    python3 -m venv .bootstrap
    .bootstrap/bin/python -m pip install uv==0.14.0
    .bootstrap/bin/uv sync --frozen
fi
.venv/bin/python -c 'from duel import fingerprint; print(fingerprint()["policies"])'
