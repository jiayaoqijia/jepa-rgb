"""Sample each published simulator natively, preserving individual trial outcomes."""

import os, sys, json, random, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache

label, workers, folder = sys.argv[1:]
out = Path(folder)
sys.path.insert(0, str(Path.cwd()))
root = 16241368513231335798114582562639415544
rng = random.Random(root)
if label == "lon":
    sys.path.insert(0, str(Path.cwd() / "targets"))
    import holdout, certify

    jobs = [
        (t, "holdout", int(s))
        for i, (t, s) in enumerate(holdout.plan(root))
        if i % 1000 < 40
    ]
    sources = [
        "targets/brain.py",
        "targets/eye.py",
        "targets/certify.py",
        "targets/holdout.py",
        "targets/world.py",
    ]
elif label.startswith("cai"):
    if label == "cai-old":
        import importlib.util

        path = Path.cwd().parent / "intact-zero-hl/sim/policy.py"
        spec = importlib.util.spec_from_file_location("sim.policy", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["sim.policy"] = module
        spec.loader.exec_module(module)
    from sim import env, eval as benchmark
    from eval import shifted
    import sim.policy as current

    if label == "cai-old":
        assert current.Policy is shifted.Policy and Path(current.__file__) == path
    sources = [
        str(Path(current.__file__).relative_to(Path.cwd().parent)),
        "sim/env.py",
        "sim/eval.py",
        "eval/shifted.py",
    ]
    sources[0] = "../" + sources[0]
    seeds = iter(rng.sample(range(2**32, 2**53), 400))
    jobs = [
        (t, s, next(seeds))
        for i in range(40)
        for t in env.TASKS
        for s in ("standard", "5mm")
    ]
elif label == "li":
    from validation import holdout

    tasks = holdout.TASKS[:5]
    seeds = iter(rng.sample(holdout.UNUSED, 400))
    jobs = [
        (t, s, next(seeds))
        for i in range(40)
        for t in tasks
        for s in ("standard", "shifted")
    ]
    sources = [
        "sim/policy.py",
        "tracking.py",
        "docking.py",
        "sim/evaluate.py",
        "validation/holdout.py",
    ] + ["sim/" + t + ".xml" for t in tasks]
else:
    raise ValueError(label)


@lru_cache(1)
def camera(task):
    m = certify.make(task)
    return m, certify.eye.Camera(m)


def one(job):
    task, condition, seed = job
    row = dict(task=task, condition=condition, seed=seed)
    try:
        if label == "lon":
            r = certify.run(*camera(task), task, seed)
            ok = r["ok"]
        elif label.startswith("cai"):
            r = (
                shifted.run((task, seed, 5.0))
                if condition == "5mm"
                else benchmark.trial((task, seed, "JEPA"))
            )
            ok = r["passed"]
        else:
            r = holdout.run(job)
            ok = r["passed"]
        return json.dumps(
            dict(**row, success=bool(ok), diagnostics=r), default=float, allow_nan=False
        )
    except Exception as exc:
        return json.dumps(dict(**row, success=False, error=repr(exc)))


def hashes():
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources}


if __name__ == "__main__":
    before = hashes()
    (out / "plan.json").write_text(
        json.dumps(dict(root=root, label=label, source=before, jobs=jobs), indent=1)
        + "\n"
    )
    if label == "li":
        jobs = jobs[int(os.getenv("FIRST", "0")) : int(os.getenv("LAST", "400"))]
    tally = Counter()
    start = time.monotonic()
    with ProcessPoolExecutor(int(workers)) as pool, (out / "rows.jsonl").open("w") as f:
        for i, line in enumerate(pool.map(one, jobs, chunksize=5), 1):
            f.write(line + "\n")
            r = json.loads(line)
            if "error" in r and i <= 4:
                print("host error", r)
            tally[r["task"], r["condition"]] += int(r["success"])
            if i % 100 == 0:
                print(
                    i,
                    len(jobs),
                    round(time.monotonic() - start, 1),
                    sum(tally.values()),
                    flush=True,
                )
                f.flush()
    assert hashes() == before
    print(tally)
