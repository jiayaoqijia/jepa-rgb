#!/bin/bash
set -eou pipefail
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
root=$PWD
label=$1
jobs=$2
out=$root/results/native/$label
mkdir -p "$out"
case "$label" in
  zhao) repo=myjepa;;
  gao) repo=code-solve-jepa;;
  lon) repo=5kb-robot;;
  cai|cai-old) repo=copula-new;;
  li) repo=code-to-jepa-without-nn;;
  *) exit 1;;
esac
cd "external/$repo"
UV=${UV:-uv}
if [ ! -e .venv/bin/python ];then
 case $label in
   lon) "$UV" sync --frozen;;
   *) py=3.12; req=requirements.txt
   if [ "$label" = li ];then req=requirements-mac.txt;fi
   if [ "$label" = zhao ];then py=3.13;fi
   "$UV" venv --python "$py" .venv
   "$UV" pip install --python .venv/bin/python -r "$req";;
 esac
fi
source .venv/bin/activate
python -c 'import sys,mujoco,numpy;print(sys.version,mujoco.__version__,numpy.__version__)' >"$out/runtime.txt"
case "$label" in
  zhao)
    python -u -m rgb.evaluate test -n 40 -j "$jobs" --root 209130820559869979751544878221508519254 || [ -f "$(ls -dt runs/rgb-test-*|head -1)/summary.json" ]
    dir=$(ls -dt runs/rgb-test-*|head -1)
    cp "$dir"/{results.jsonl,manifest.jsonl,summary.json,config.json} "$out"/;;
  gao)
    python -u fresh.py --key 3394a5eba1e41ad52282573b45117e64 -j "$jobs" -n 40
    cp runs/fresh-1365138155-40.csv "$out/rows.csv"
    cp runs/fresh-1365138155-40.txt "$out/key.txt";;
  *) python -u "$root/peers/run.py" "$label" "$jobs" "$out";;
esac
