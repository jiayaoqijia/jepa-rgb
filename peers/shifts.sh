#!/bin/bash
set -euo pipefail
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
root=$PWD
label=$1
jobs=$2
out=$root/results/native/$label
case "$label" in
  zhao) repo=myjepa;;
  gao) repo=code-solve-jepa;;
  lon) repo=5kb-robot;;
  *) exit 1;;
esac
cd "external/$repo"
UV=${UV:-uv}
if [ ! -e .venv/bin/python ];then
 case $label in
   lon) "$UV" sync --frozen;;
   *) py=3.12
   if [ "$label" = zhao ];then py=3.13;fi
   "$UV" venv --python "$py" .venv
   "$UV" pip install --python .venv/bin/python -r requirements.txt;;
 esac
fi
.venv/bin/python -u "$root/peers/shifts.py" "$label" "$out" "$out/extra.jsonl" "$jobs"
