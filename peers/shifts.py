"""Paired starts in three native rigs. Only intervene before simulation begins."""

import concurrent.futures, json, random, math, functools, sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
label, original, destination, workers = sys.argv[1:]
source = Path(original)
if label == "zhao":
    import rgb.evaluate as zhao
    from jointed.layout import sample

    zhao.compile_native()
    jobs = [
        (r["task"], r["seed"])
        for r in map(json.loads, (source / "manifest.jsonl").open())
    ]
elif label == "lon":
    sys.path.insert(0, str(Path.cwd() / "targets"))
    import certify, letters, trial

    initial, start, generate = trial.initial, trial.start, letters.generate
    jobs = [
        (t, s) for t, _, s in json.loads((source / "plan.json").read_text())["jobs"]
    ]
elif label == "gao":
    import evaluate, csv

    evaluate.read()
    jobs = [
        (r["task"], int(r["seed"]))
        for r in csv.DictReader((source / "rows.csv").open())
    ]
else:
    raise ValueError(label)


@functools.lru_cache(1)
def camera(task):
    m = certify.make(task)
    return m, certify.eye.Camera(m)


def run(job):
    i, (task, seed) = job
    theta = random.Random(seed ^ 21877846).uniform(-math.pi, math.pi)
    x, y = 0.005 * math.cos(theta), 0.005 * math.sin(theta)
    record = dict(task=task, seed=seed, condition="5mm", offset_m=[x, y])
    try:
        if label == "zhao":
            layout = sample(task, "test", seed)
            for p in layout["poses"]:
                p[0] += x
                p[1] += y
            if task == "cube":
                layout["goal"][:2] = layout["poses"][0][:2]
            r = zhao.trial((task, seed, layout))
            ok = r["ok"]
        elif label == "lon":
            # The same vector for all loose items preserves pairwise spacing.
            def shifted(s):
                return [(a + x, b + y, c) for a, b, c in generate(s)]

            def shifted_start(m, t, s, c):
                data = start(m, t, s, c)
                for j in [16] if task == "cube" else [16, 23]:
                    data.qpos[j : j + 2] += [x, y]
                trial.mj.mj_forward(m, data)
                return data

            with (
                patch.object(letters, "generate", shifted),
                patch.object(trial, "start", shifted_start),
            ):
                r = certify.run(*camera(task), task, seed)
            ok = r["ok"]
        else:
            # The published fresh.py always selects the 1.5x stress sampler.
            # Run its normal counterpart on the very same seeds.
            record.update(condition="standard", offset_m=None)
            constructor = evaluate.Trial
            with patch.object(
                evaluate, "Trial", lambda t, s, stress: constructor(t, s, stress=False)
            ):
                r = evaluate.trial((task, seed, i // 5, False))
            ok = r["passed"]
        record.update(success=bool(ok), diagnostics=r)
        return json.dumps(record, allow_nan=False, default=float)
    except Exception as exc:
        return json.dumps(dict(**record, success=False, error=repr(exc)))


if __name__ == "__main__":
    with (
        concurrent.futures.ProcessPoolExecutor(int(workers)) as pool,
        Path(destination).open("x") as out,
    ):
        for i, row in enumerate(pool.map(run, enumerate(jobs), chunksize=5), 1):
            out.write(row + "\n")
            if i % 100 == 0:
                print(label, i, len(jobs), flush=True)
