"""Paired physical rollouts on unseen permutations, outside the release benchmark."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial

import mujoco
import numpy as np

import controller
import duel
from .camera import patches
from .collect import Recorder
from .model import HERE, WEIGHTS, Model
from .sim import cases, photograph, run

TRAIN = HERE / "training"
RESULTS = HERE / "results"
METHODS = ("forward", "direct", "template", "fixed")


def template(goal, data):
    """Non-neural reference. Match each letter to its mean training crop."""
    with np.load(data, allow_pickle=False) as d:
        y = d["y"][np.arange(len(d["slot"])), d["slot"]]
        letter = d["letter"]
        means = np.stack([y[letter == i].mean(0) for i in range(4)])
    target = patches(goal)
    assignment = np.square(means[:, None] - target[None]).sum(-1).argmin(1)
    return lambda head, letter: int(assignment[letter])


def identity():
    words = (
        "controller.py",
        "entry.py",
        "goal_jepa/model.py",
        "goal_jepa/camera.py",
        "goal_jepa/sim.py",
        "goal_jepa/collect.py",
        "goal_jepa/evaluate.py",
        "goal_jepa/weights.npz",
        "goal_jepa/training/transitions.npz",
    )
    return {name: duel.digest((duel.ROOT / name).read_bytes()) for name in words}


def freeze(folder, seed, repeats):
    trials = cases(seed, repeats, train=False)
    train = [json.loads(r) for r in (TRAIN / "train.jsonl").read_bytes().splitlines()]
    duel.validate(train + trials)
    previous = [
        json.loads(r)["scene"]
        for p in [
            duel.ROOT / "results/match/cases.jsonl",
            duel.ROOT / "studies/two_scans/results/match/cases.jsonl",
        ]
        for r in p.read_bytes().splitlines()
    ]
    duel.evaluate.validate_splits(previous, [r["scene"] for r in train + trials])
    if {r["goal"] for r in train} & {r["goal"] for r in trials}:
        raise ValueError("Train/test permutation overlap")
    manifest = b"".join(map(duel.encode, trials))
    plan = {
        "seed": seed,
        "repeats": repeats,
        "sha256": duel.digest(manifest),
        "benchmark": duel.REV,
        "files": identity(),
    }
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "test.jsonl").write_bytes(manifest)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(len(trials), "test cases", plan["sha256"])


def load(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    manifest = (folder / "test.jsonl").read_bytes()
    rows = cases(plan["seed"], plan["repeats"], train=False)
    duel.require(
        plan["files"] == identity() and plan["benchmark"] == duel.REV,
        "Plan or code mismatch",
    )
    duel.require(
        duel.digest(manifest) == plan["sha256"]
        and manifest == b"".join(map(duel.encode, rows)),
        "Test manifest changed",
    )
    return rows


def original():
    ns = {"__name__": "fixed"}
    file = duel.ROOT / "entry.py"
    exec(compile(file.read_bytes(), str(file), "exec"), ns)
    return ns["policy"]


def rollout(case, method):
    if method == "fixed":
        return run(case, original()), [], None
    goal = photograph(case)
    if method == "template":
        decide = template(goal, TRAIN / "transitions.npz")
    else:
        decide = Model(WEIGHTS).planner(goal, method)
    recorder = Recorder(decide)
    score = run(case, lambda: controller.policy(recorder.choose), recorder)
    return score, recorder.samples, patches(goal)


def evaluate(folder, method, jobs):
    planned = load(folder)
    data, goals = [], []
    passed = 0
    path = folder / (method + ".jsonl")
    with ProcessPoolExecutor(max_workers=jobs) as pool, path.open("xb") as log:
        for i, (score, samples, goal) in enumerate(
            pool.map(partial(rollout, method=method), planned)
        ):
            commands = [[int(letter), int(slot)] for _, letter, slot, _ in samples]
            log.write(duel.encode({"index": i, "score": score, "commands": commands}))
            passed += score["success"]
            if method == "forward":
                data.extend((i, *s) for s in samples)
                goals.append(goal)
            if (i + 1) % 24 == 0:
                print(method, i + 1, "episodes", passed, "passes", flush=True)
    if method == "forward":
        episode, x, letter, slot, y = map(np.asarray, zip(*data))
        np.savez_compressed(
            folder / "rollouts.npz",
            episode=episode,
            x=x,
            y=y,
            letter=letter,
            slot=slot,
            goal=goals,
        )
    record = {
        "method": method,
        "successes": passed,
        "episodes": len(planned),
        "scores_sha256": duel.digest(path.read_bytes()),
        "arch": platform.machine(),
        "os": platform.system(),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
    }
    (folder / (method + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["freeze", *METHODS])
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=3447924480521009948)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.method == "freeze":
        freeze(args.folder, args.seed, args.repeats)
    else:
        evaluate(args.folder, args.method, args.jobs)
