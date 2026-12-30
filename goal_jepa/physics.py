"""Drive the simulator with saved joint targets, independently of the learned policy."""

import argparse
import json
from pathlib import Path

import numpy as np

import capture
import duel
from .evaluate import RESULTS, load
from .demo import select
from .sim import photograph, run


def check(folder):
    rows = load(RESULTS)
    audit = {}
    for i in select(rows):
        case = rows[i]
        photo = np.load(folder / f"goal-{i}.npy", allow_pickle=False)
        np.testing.assert_array_equal(photo, photograph(case))
        with np.load(folder / f"trial-{i}.npz", allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            tape = {
                k: d[k] for k in ("rgb", "view", "request", "ctrl", "step", "state")
            }

        def drive():
            frame = 0
            for j in range(len(tape["ctrl"]) + 1):
                while frame < len(tape["view"]) and tape["request"][frame] == j:
                    yield int(tape["view"][frame])
                    frame += 1
                if j < len(tape["ctrl"]):
                    yield tape["ctrl"][j]
            duel.require(frame == len(tape["view"]), "Incomplete commands")

        rec = capture.Recorder()
        score = run(case, drive, rec)
        if rec.samples[-1] != len(rec.controls):
            rec.sample(rec.last)
        duel.require(score == meta["score"], "Physics outcome mismatch")
        for k, reconstructed in [
            ("step", rec.samples),
            ("state", rec.states),
            ("rgb", rec.images),
            ("request", rec.requests),
            ("view", rec.views),
            ("ctrl", rec.controls),
        ]:
            np.testing.assert_array_equal(tape[k], reconstructed, err_msg=k)
        audit[str(i)] = {
            "frames": len(rec.images),
            "poses": len(rec.states),
            "steps": len(rec.controls),
            "score_match": True,
            "goal_match": True,
        }
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.folder), indent=2))
