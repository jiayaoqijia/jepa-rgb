#!/bin/bash
# Run from the project root. Use an extracted vendor folder or download the specified archive.
set -euo pipefail
repo=$PWD/external/code-to-jepa-without-nn
sim=$repo/sim
uv=${UV:-uv}
if ! test -x "$repo/.venv/bin/python";then "$uv" venv --python 3.12 "$repo/.venv";fi
py=$repo/.venv/bin/python
"$uv" pip install --python "$py" -r "$repo/requirements-mac.txt"
src=${1:-$repo/assets/original}
if [ $# -eq 0 ] && ! test -d "$src";then
  mkdir -p "$repo/assets"
  file="$repo/assets/luna.rar"
  if ! test -f "$file"; then
    curl -fL --retry 2 'https://drive.usercontent.google.com/download?id=1O-KZ_nv5eilIdw5XLhxaK69tu2DX7ET1&export=download&confirm=t' -o "$file"
  fi
  "$py" - "$file" <<'PY'
import hashlib,sys,pathlib
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()!='be5cf83a1fa9c7ae526411aa0f765c797ca7b2bde1c0b7a9fcaf6ee805ec0673':
    raise SystemExit('Luna archive mismatch')
PY
  mkdir -p "$src"
  bsdtar -xf "$file" -C "$src"
fi
src=$(cd "$src" && pwd)
cd "$sim"
if ! test -f piper/piper.xml;then "$py" -m zipfile -e piper.zip .;fi
if ! test -f luna/links.json;then "$py" convert_luna.py "$src";fi
for t in jepa tracking cube marker airpods;do
  if ! test -f "$t.xml";then "$py" build.py "$t";fi
done
