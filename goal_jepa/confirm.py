"""Fresh paired confirmation for two changes motivated by the first evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import adaptive, evaluate
from .model import HERE
from .sim import photograph, run
import duel

FOLDER = HERE / "confirmation"


def source():
    return {
        p: duel.digest((HERE / p).read_bytes()) for p in ("adaptive.py", "confirm.py")
    }


def freeze(folder):
    evaluate.freeze(folder, 1830016831816388354, 4)
    (folder / "source.json").write_bytes(duel.encode(source()))
    load(folder)


def load(folder):
    duel.require(
        json.loads((folder / "source.json").read_bytes()) == source(),
        "Changed follow-up",
    )
    first = evaluate.load(evaluate.RESULTS)
    second = evaluate.load(folder)
    duel.evaluate.validate_splits(
        [r["scene"] for r in first], [r["scene"] for r in second]
    )
    return second


def trial(pair):
    i, case = pair
    goal = photograph(case)
    result = {"index": i}
    for method in adaptive.VARIANTS:
        agent = adaptive.Monitor(goal, method)
        result[method] = {"score": run(case, agent.policy), "history": agent.history}
    return result


def score(folder, start, stop, jobs):
    rows = load(folder)
    stop = len(rows) if stop is None else stop
    duel.require(0 <= start < stop <= len(rows), "Invalid bounds")
    result = folder / f"part-{start}-{stop}.jsonl"
    with ProcessPoolExecutor(max_workers=jobs) as pool, result.open("xb") as log:
        wins = {k: 0 for k in adaptive.VARIANTS}
        for row in pool.map(trial, enumerate(rows[start:stop], start)):
            log.write(duel.encode(row))
            for k in wins:
                wins[k] += row[k]["score"]["success"]
            if (row["index"] + 1) % 12 == 0:
                print(row["index"] + 1 - start, wins, flush=True)
    print(result, duel.digest(result.read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["freeze", "run"])
    p.add_argument("folder", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.folder)
    else:
        score(a.folder, a.start, a.stop, a.jobs)
