"""Recompute decisions, controls and paired simulation summaries from the archive."""

import argparse
import json
from collections import Counter

import numpy as np

import duel
from . import adaptive, confirm
from .demo import replay
from .evaluate import METHODS, RESULTS, TRAIN, load
from .model import HERE, NOOP, WEIGHTS, Model
from .sim import LETTERS, cases, orders

REPORT = RESULTS / "summary.json"


def read(file):
    return [json.loads(r) for r in file.read_bytes().splitlines()]


def summary(cases, logs):
    out = {}
    for condition in ("jepa", "jepa_perturbation", "all"):
        samples = [
            row
            for case, row in zip(cases, logs, strict=True)
            if condition == "all" or case["scene"]["task"] == condition
        ]
        out[condition] = {
            "episodes": len(samples),
            "passed": sum(r["score"]["success"] for r in samples),
            "seconds": round(
                sum(r["score"].get("steps", 30000) for r in samples)
                / 500
                / len(samples),
                6,
            ),
            "max_mm": round(
                max(r["score"]["mm"] for r in samples if "mm" in r["score"]), 4
            ),
        }
    return out


def primary(rows):
    out = {}
    for key in METHODS:
        path = RESULTS / f"{key}.jsonl"
        log = read(path)
        meta = json.loads(path.with_suffix(".json").read_bytes())
        duel.require(
            meta["scores_sha256"] == duel.digest(path.read_bytes()), "Log checksum"
        )
        duel.require([r["index"] for r in log] == list(range(len(rows))), "Trial order")
        scores = summary(rows, log)
        duel.require(
            scores["all"]["passed"] == meta["successes"]
            and len(rows) == meta["episodes"],
            "Totals diverged",
        )
        out[key] = scores
    return out


def count_correct(slot, choices):
    return int((slot == np.asarray(choices)).sum())


def diagnostics(rows):
    with np.load(RESULTS / "rollouts.npz", allow_pickle=False) as d:
        x, y, letter, slot, episode, goal = (
            d[k] for k in ("x", "y", "letter", "slot", "episode", "goal")
        )
    logs = read(RESULTS / "forward.jsonl")
    expected = np.array([(r["index"], a, s) for r in logs for a, s in r["commands"]])
    np.testing.assert_array_equal(expected, np.stack([episode, letter, slot], axis=1))
    targets = np.array(
        [
            rows[i]["goal"].index(LETTERS[a])
            for i, a in zip(episode, letter, strict=True)
        ]
    )
    op = np.full(x.shape[:2], NOOP)
    op[np.arange(len(x)), slot] = letter
    model = Model()
    z = model.encode(x)
    t = model.encode(y)
    g = model.encode(goal)[episode]
    pred = model.predict(z, op)
    alternatives = {
        "forward": pred,
        "unchanged": z,
        "wrong_column": model.predict(z, np.roll(op, 1, axis=1)),
        "rotated_context": model.predict(np.roll(z, 1, axis=1), op),
    }
    tasks = np.array([rows[i]["scene"]["task"] for i in episode])
    errors = {}
    for task in sorted(set(tasks)):
        keep = tasks == task
        errs = {
            k: round(float(np.square(p[keep] - t[keep]).mean()), 5)
            for k, p in alternatives.items()
        }
        errors[task] = {"moves": int(keep.sum()), "mse": errs}
    choices = {}
    controls = ("initial", "model-23", "model-41", "no-inverse")
    for file in [WEIGHTS, *(HERE / "controls" / f"{tag}.npz" for tag in controls)]:
        n = Model(file)
        contexts = n.encode(x)
        goals = n.encode(goal)[episode]
        picked = [
            n.costs(c, b, job).argmin()
            for c, b, job in zip(contexts, goals, letter, strict=True)
        ]
        if file == WEIGHTS:
            np.testing.assert_array_equal(picked, slot)
        choices[file.stem] = count_correct(targets, picked)
    choices["zero_context"] = count_correct(
        targets,
        [
            model.costs(np.zeros_like(c), b, job).argmin()
            for c, b, job in zip(z, g, letter, strict=True)
        ],
    )
    choices["rotated_goal"] = count_correct(
        targets,
        [
            model.costs(c, np.roll(b, 1, axis=0), job).argmin()
            for c, b, job in zip(z, g, letter, strict=True)
        ],
    )
    choices["original_direct"] = count_correct(
        targets,
        [model.direct(c, b, job) for c, b, job in zip(z, g, letter, strict=True)],
    )
    choices["softmax_direct"] = count_correct(
        targets,
        [
            adaptive.direct_slot(model, c, b, job)
            for c, b, job in zip(z, g, letter, strict=True)
        ],
    )
    spectrum = np.linalg.eigvalsh(np.cov(z.reshape(-1, 4).T))
    fraction = spectrum / spectrum.sum()
    return {
        "decisions": len(x),
        "correct": choices,
        "future_embedding": errors,
        "coordinate_std": [round(float(v), 4) for v in z.std(axis=(0, 1))],
        "effective_rank": round(float(np.exp(-np.sum(fraction * np.log(fraction)))), 4),
    }


def followup():
    rows = confirm.load(confirm.FOLDER)
    logs = sorted(
        [r for p in confirm.FOLDER.glob("part-*.jsonl") for r in read(p)],
        key=lambda r: r["index"],
    )
    duel.require(
        [r["index"] for r in logs] == list(range(len(rows))),
        "Missing or repeated trial",
    )
    out = {m: summary(rows, [r[m] for r in logs]) for m in adaptive.VARIANTS}
    alarms = Counter()
    saved = []
    for case, r in zip(rows, logs, strict=True):
        a, b = r["full"], r["adaptive"]
        hist = b["history"]
        duel.require(hist == a["history"][: len(hist)], "Policies differ before stop")
        ready = [max(v[2:]) < adaptive.TOLERANCE for v in a["history"]]
        expected = ready.index(True) + 1 if any(ready) else len(ready)
        duel.require(len(hist) == expected, "Unexpected early stop")
        saved.append(a["score"]["steps"] - b["score"]["steps"])
        alarm = any(m[2] >= adaptive.TOLERANCE for m in a["history"])
        if alarm:
            alarms[case["scene"]["task"]] += 1
    out["flagged"] = {k: alarms[k] for k in ("jepa", "jepa_perturbation")}
    out["steps_saved"] = {str(k): v for k, v in sorted(Counter(saved).items())}
    out["sim_seconds_saved_per_trial"] = round(sum(saved) / len(saved) / 500, 6)
    return out


def build():
    train = read(TRAIN / "train.jsonl")
    duel.require(train == cases(2847094, 16, True), "Training split changed")
    rows = load(RESULTS)
    fresh = confirm.load(confirm.FOLDER)
    duel.validate(train + rows + fresh)
    duel.require(
        not set(orders(True)).intersection(orders(False)), "Overlapping orders"
    )
    with np.load(TRAIN / "transitions.npz", allow_pickle=False) as d:
        duel.require(
            len(d["episode"])
            == sum(r["transitions"] for r in read(TRAIN / "scores.jsonl")),
            "Lost transition",
        )
        for episode, letter, slot in zip(
            d["episode"], d["letter"], d["slot"], strict=True
        ):
            duel.require(
                train[episode]["goal"][slot] == LETTERS[letter], "Action mismatch"
            )
    return {
        "primary": primary(rows),
        "offline": diagnostics(rows),
        "confirmation": followup(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report = build()
    if args.check:
        duel.require(report == json.loads(REPORT.read_bytes()), "Summary changed")
        replay(HERE / "evidence")
        print(
            "Verified both goal manifests, simulation logs, model decisions and demos."
        )
    else:
        REPORT.write_text(json.dumps(report, indent=2) + "\n")
        print(REPORT)
