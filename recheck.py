"""Apply the frozen release to every recovery trial in the earlier experiment.

The retrospective cases stay out of the new score. Each retains its original
index in the earlier manifest, including the cases used during development.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import os
import numpy
import mujoco
import duel
import early
from benchmark import scene

ROOT = duel.ROOT


def design():
    current = duel.fingerprint()
    with early.use_earlier() as root:
        plan, cases = duel.verify(root / "results/match")
    tasks = [
        (i, r["scene"])
        for i, r in enumerate(cases)
        if r["scene"]["task"] == "jepa_perturbation"
    ]
    meta = dict(
        manifest=plan["manifest"],
        entry=current["policies"]["entry"],
        script=duel.digest(Path(__file__).read_bytes()),
    )
    return tasks, meta


def run_one(item):
    i, row = item
    try:
        result = scene.run(row, duel.policies["entry"])
        duel.encode(result)
    except Exception as exc:
        result = dict(success=False, error=repr(exc))
    return dict(index=i, seed=row["seed"], entry=result)


def run(out, start, stop, jobs):
    tasks, meta = design()
    if stop is None:
        stop = len(tasks)
    duel.require(0 <= start < stop <= len(tasks), "Range")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"recovery-{start}-{stop}.jsonl"
    meta.update(
        start=start,
        stop=stop,
        jobs=jobs,
        platform=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        mujoco=mujoco.__version__,
        numpy=numpy.__version__,
        gl=os.environ.get("MUJOCO_GL", "default"),
    )
    with (
        dest.open("xb") as log,
        ProcessPoolExecutor(jobs, initializer=duel.init) as pool,
    ):
        for score in pool.map(run_one, tasks[start:stop]):
            log.write(duel.encode(score))
            log.flush()
    meta["sha256"] = duel.digest(dest.read_bytes())
    dest.with_suffix(".json").write_bytes(duel.encode(meta))


def collect(folder):
    tasks, meta = design()
    found = {}
    for log in folder.glob("recovery-*.jsonl"):
        spec = json.loads(log.with_suffix(".json").read_bytes())
        duel.require(all(spec[key] == v for key, v in meta.items()), "Wrong source")
        raw = log.read_bytes()
        duel.require(spec["sha256"] == duel.digest(raw), "Corrupt recheck")
        lines = raw.splitlines()
        duel.require(len(lines) == spec["stop"] - spec["start"], "Partial recheck")
        for j, line in enumerate(lines, spec["start"]):
            row = json.loads(line)
            i, scene_row = tasks[j]
            duel.require(
                i == row["index"]
                and i not in found
                and row["seed"] == scene_row["seed"],
                "Recheck index",
            )
            duel.require(type(row["entry"]["success"]) is bool, "Invalid score")
            found[i] = row
    duel.require(len(found) == len(tasks) == 1880, "Missing recovery scores")
    return [found[i] for i, _ in tasks]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "check"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/recovery")
    a = parser.parse_args()
    if a.action == "run":
        run(a.out, a.start, a.stop, a.jobs)
    else:
        rows = collect(a.out)
        print(sum(x["entry"]["success"] for x in rows), "of", len(rows))
