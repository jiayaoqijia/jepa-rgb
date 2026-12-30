"""Frozen, paired MuJoCo tests. The submitted policy never imports this module."""

import argparse
import json
import platform
import random
import secrets
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

import duel
from benchmark import scene
from goal_jepa import sim
from goal_jepa.evaluate import template, TRAIN
from .rail import Rail, moments

HERE = Path(__file__).resolve().parent
KINDS = ("velocity", "preload", "impact")
METHODS = ("jepa", "rgb", "latest", "constant", "linear", "clipped")
DATA = HERE / "results"


def draw(seed):
    rng = random.Random(seed)
    source = sim.cases(rng.getrandbits(128), 3, False)
    count = {}
    for c in source:
        key = (c["scene"]["task"], c["goal"])
        i = count.get(key, 0)
        count[key] = i + 1
        c.update(kind=KINDS[i], rail=rng.getrandbits(63))
    checks = sim.cases(rng.getrandbits(128), 2, False)
    for c in checks:
        c["kind"] = "photo"
    legacy = duel.draw(rng.getrandbits(128), 10, 0.2, 0)
    for c in legacy:
        c["kind"] = "legacy"
    rows = source + checks + legacy
    rng.shuffle(rows)
    return rows


def validate(rows):
    duel.validate(rows)
    earlier = []
    for path in [
        "results/match/cases.jsonl",
        "studies/two_scans/results/match/cases.jsonl",
        "goal_jepa/training/train.jsonl",
        "goal_jepa/results/test.jsonl",
        "goal_jepa/confirmation/test.jsonl",
    ]:
        earlier.extend(
            json.loads(s)["scene"] for s in (duel.ROOT / path).read_bytes().splitlines()
        )
    duel.evaluate.validate_splits(earlier, [c["scene"] for c in rows])
    with np.load(HERE / "guide-train.npz", allow_pickle=False) as d:
        seen = set(d["seeds"].tolist()) | set(range(72))
    ids = [r["rail"] for r in rows if "rail" in r]
    duel.require(
        not set(ids) & seen and len(ids) == len(set(ids)), "Guide seed overlap"
    )


def files():
    names = [
        "entry.py",
        "bench.py",
        "rail.py",
        "weights.json",
        "guide-train.npz",
        "../goal_jepa/evaluate.py",
        "../goal_jepa/sim.py",
        "../goal_jepa/camera.py",
        "../goal_jepa/training/transitions.npz",
        "../policy_src.py",
        "../duel.py",
    ]
    return {p: duel.digest((HERE / p).read_bytes()) for p in names}


def freeze(folder, seed):
    from .build import make

    entry = make()["entry.py"]
    duel.require(
        entry == (HERE / "entry.py").read_bytes() and len(entry) < 2000, "Invalid build"
    )
    fingerprint = files()
    seed = secrets.randbits(128) if seed is None else seed
    rows = draw(seed)
    validate(rows)
    manifest = b"".join(map(duel.encode, rows))
    spec = {
        "seed": seed,
        "cases": len(rows),
        "manifest": duel.digest(manifest),
        "revision": duel.REV,
        "files": fingerprint,
        "bytes": len(entry),
    }
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "cases.jsonl").write_bytes(manifest)
    (folder / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(seed, spec["manifest"], len(rows))


def load(folder):
    s = json.loads((folder / "plan.json").read_bytes())
    b = (folder / "cases.jsonl").read_bytes()
    rows = draw(s["seed"])
    duel.require(
        s["files"] == files() and s["revision"] == duel.REV, "Code or weights changed"
    )
    duel.require(
        b == b"".join(map(duel.encode, rows)) and duel.digest(b) == s["manifest"],
        "Manifest mismatch",
    )
    return rows


@lru_cache(maxsize=1)
def predictors():
    p = json.loads((HERE / "weights.json").read_bytes())
    w = np.array(p["guide"]) / 1e4
    with np.load(HERE / "guide-train.npz", allow_pickle=False) as d:
        z = d["inputs"] @ w
    x, y = z[:, :3], z[:, 3]
    linear = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = linear
    for _ in range(24):
        keep = abs(x @ fitted) < 20
        fitted = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
    return p, w, linear, fitted


def forecasts(past):
    # Readable model for diagnostics only. The packed file computes its own shift.
    p, w, linear, fitted = predictors()
    z = moments(past) @ w
    h = z @ p["projection"] / 1e4
    b = np.array(p["bias"]) / 1e3
    y = (np.tanh(h + b) + np.tanh(h - b)) @ p["output"] / 100
    out = [y, 0, z[2], 3 * z[2] - 2 * z[1], z @ linear, z @ fitted]
    return {
        k: float(v if k == "jepa" else np.clip(v, -20, 20))
        for k, v in zip(METHODS, out, strict=True)
    }


@lru_cache(maxsize=1)
def agents():
    packed = {"__name__": "submitted"}
    entry = HERE / "entry.py"
    exec(compile(entry.read_bytes(), str(entry), "exec"), packed)
    # Give every template variant the identical v3 motion generator. Only the
    # destination column and horizontal aim point differ.
    baseline = {"__name__": "template_control"}
    src = (duel.ROOT / "policy_src.py").read_text()
    src = src.replace("def policy():", "def policy(columns,shift):")
    src = src.replace("P(v+90*j-135-75j", "P(v+90*columns[j]+shift-135-75j")
    exec(compile(src, "template_control", "exec"), baseline)
    return packed["policy"], baseline["policy"]


class Table(sim.GoalScene):
    # Apply the label only after the last action. The physics, cameras and
    # disturbance logic always use the original, untranslated coordinate system.
    origin = 0

    def pose(self, name):
        pos, angle = super().pose(name)
        return pos - self.origin, angle


def run(case, factory, offset, observer=None):
    world = Table(case["scene"], observer)
    try:
        control = factory()
        reply = None
        while True:
            try:
                req = control.send(reply)
            except StopIteration:
                world.origin = offset
                return world.score_word(case["goal"])
            if type(req) is int and req in (0, 1, 2):
                if sum(world.frames) >= 100:
                    raise TimeoutError
                reply = world.see(req)
            else:
                world.step(req)
                reply = None
    except TimeoutError:
        return {"success": False, "error": "timeout"}
    finally:
        if world.renderer is not None:
            world.renderer.close()


def trial(pair):
    i, case = pair
    kind = case["kind"]
    policy, base = agents()
    if kind == "legacy":
        return {"i": i, "score": scene.run(case["scene"], policy)}
    photo = sim.photograph(case)
    if kind == "photo":
        return {"i": i, "score": run(case, lambda: policy(photo.copy()), 0)}
    match = template(photo, TRAIN / "transitions.npz")
    columns = [match(None, j) for j in range(4)]
    rig = Rail()
    try:
        clips = rig.twins(kind, case["rail"])
    finally:
        rig.close()
    pair_rows = []
    for frames, x, contact in clips:
        # Copy guarantees that .base cannot expose the hidden frame.
        history = frames[:3].copy()
        predictions = forecasts(history)
        scores = {}
        for method in METHODS:
            if method == "jepa":
                factory = lambda: policy(photo.copy(), history.copy())
            else:
                factory = lambda: base(columns, predictions[method])
            scores[method] = run(case, factory, x[-1])
        pair_rows.append(
            {
                "trajectory": x,
                "contact": contact,
                "forecast": predictions,
                "rgb": [duel.digest(f.tobytes()) for f in frames],
                "score": scores,
            }
        )
    return {
        "i": i,
        "columns": columns,
        "goal_rgb": duel.digest(photo.tobytes()),
        "twins": pair_rows,
    }


def benchmark(folder, start, stop, jobs):
    rows = load(folder)
    stop = len(rows) if stop is None else stop
    duel.require(0 <= start < stop <= len(rows), "Bad interval")
    cases = list(enumerate(rows[start:stop], start))
    name = folder / f"part-{start}-{stop}"
    log = name.with_suffix(".jsonl")
    with ProcessPoolExecutor(jobs) as pool, log.open("xb") as f:
        for n, result in enumerate(pool.map(trial, cases), 1):
            f.write(duel.encode(result))
            f.flush()
            if "twins" in result:
                print(
                    n,
                    result["i"],
                    [
                        sum(t["score"][m]["success"] for t in result["twins"])
                        for m in METHODS
                    ],
                    flush=True,
                )
    spec = {
        "start": start,
        "stop": stop,
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "manifest": duel.digest((folder / "cases.jsonl").read_bytes()),
        "scores": duel.digest(log.read_bytes()),
    }
    name.with_suffix(".json").write_text(json.dumps(spec, indent=2) + "\n")
    print(spec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=["freeze", "run"])
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    a = p.parse_args()
    if a.op == "freeze":
        freeze(a.folder, a.seed)
    else:
        benchmark(a.folder, a.start, a.stop, a.jobs)
