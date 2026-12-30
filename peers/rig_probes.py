"""Apply the translation probes to the three RGB-only entries on the 2265 rig.

Translated placements are created at reset, before the first requested image.
There is no state feedback to the controllers. Stop at the first gripper closing
below 50 mm and measure the tip midpoint, without scoring task completion.
"""

import json, random, math, sys, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import duel
from benchmark import scene
import numpy as np

TASKS = {
    "letters": "jepa",
    "push": "jepa_perturbation",
    "bud": "airpods_insertion",
    "cube": "cube_turn",
    "marker": "marker_insertion",
}
NAMES = {
    "letters": "JEPA",
    "push": "JEPA",
    "cube": ["cube"],
    "marker": ["black", "red"],
    "bud": ["bud", "mate", "case"],
}


def trial(task, seed, offset, policy):
    native = TASKS[task]
    row = next(
        r for r in duel.generate.generate(seed, 0, 1)["test"] if r["task"] == native
    )
    original = scene.setup

    def placed(r, rng):
        poses = original(r, rng)
        for name in NAMES[task]:
            p, a = poses[name]
            poses[name] = p + offset, a
        return poses

    with patch.object(scene, "setup", placed):
        sim = scene.Scene(row)
    control = policy()
    answer = None
    last = np.array([0.035, 0.035])
    try:
        for _ in range(30000):
            cmd = control.send(answer)
            if type(cmd) is int:
                answer = sim.see(cmd)
                continue
            answer = None
            sim.step(cmd)
            gaps = cmd[6::7].copy()
            for i in range(2):
                if last[i] - gaps[i] > 1e-8:
                    x, y, z = sim._tip_world(i) * 1000
                    if z < 50:
                        return complex(x, y)
            last = gaps
        raise ValueError("no close")
    finally:
        if sim.renderer is not None:
            sim.renderer.close()
        control.close()


def one(row):
    name, t, seed, origin, delta = row
    fn = duel.policies[name]
    d = complex(*delta)
    result = dict(name=name, task=t, seed=seed, origin=origin, shift=delta)
    try:
        a, b = (trial(t, seed, complex(*origin) + x, fn) for x in (0j, d))
        e = abs(b - a - d)
        return dict(
            **result,
            a=[a.real, a.imag],
            b=[b.real, b.imag],
            residual_mm=e,
            tracked=e <= 2.5,
        )
    except Exception as exc:
        return dict(**result, tracked=False, error=repr(exc))


def jobs():
    for r in map(
        json.loads, (ROOT / "results/probes/rows.jsonl").read_bytes().splitlines()
    ):
        if r["name"] == "evan":
            for name in ["entry", "previous", "baseline"]:
                yield name, r["task"], r["seed"], r["origin"], r["shift"]


if __name__ == "__main__":
    base = ROOT / "results/rig_probes"
    base.mkdir(exist_ok=False)
    plan = duel.fingerprint()
    plan.update(
        jobs=list(jobs()),
        script=duel.digest(Path(__file__).read_bytes()),
        platform=platform.system(),
        python=platform.python_version(),
    )
    (base / "plan.json").write_bytes(duel.encode(plan))
    with (
        ProcessPoolExecutor(int(sys.argv[1]), initializer=duel.init) as pool,
        (base / "rows.jsonl").open("wb") as out,
    ):
        for i, r in enumerate(pool.map(one, plan["jobs"]), 1):
            out.write(duel.encode(r))
            if i % 100 == 0:
                out.flush()
                print(i, flush=True)
