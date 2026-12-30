#!/usr/bin/env bash
# Re-score the final release on the same draw, keeping the archive unchanged.
set -euo pipefail
cd "$(dirname "$0")"
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $(uname -s) == Linux ]]; then
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
python=.venv/bin/python
dest=runs/confirmation
if [[ ! -d "$dest" ]];then
    "$python" duel.py freeze "$dest" --seed 242723279453954506963714948000239779546 -n 150 --focus 300
fi
"$python" - <<'PY'
from pathlib import Path
from duel import verify, require
release=verify(Path("results/match"))[0]
other=verify(Path("runs/confirmation"))[0]
require(release["manifest"]==other["manifest"],"Unexpected draw")
PY
"$python" duel.py run "$dest" --jobs "${1:-4}"
"$python" stats.py --folder "$dest"
