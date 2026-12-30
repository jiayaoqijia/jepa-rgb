"""Save and audit the first preload and the first impact pair in manifest order."""

import argparse
import json
from pathlib import Path

import numpy as np

import capture
import duel
from goal_jepa.sim import photograph
from .bench import agents, run, DATA, HERE, Rail, forecasts, load


def selected():
    rows = load(DATA)
    for kind in ("preload", "impact"):
        i = next(i for i, r in enumerate(rows) if r["kind"] == kind)
        yield i, rows[i]


def record(folder):
    folder.mkdir(exist_ok=False, parents=True)
    rig = Rail()
    policy = agents()[0]
    try:
        for i, c in selected():
            photo = photograph(c)
            for k, (f, x, hit) in enumerate(rig.twins(c["kind"], c["rail"])):
                key = f"{i}-{k}"
                cam = capture.Recorder()
                score = run(c, lambda: policy(photo.copy(), f[:3].copy()), x[-1], cam)
                meta = {
                    "row": c["scene"],
                    "goal": c["goal"],
                    "index": i,
                    "twin": k,
                    "kind": c["kind"],
                    "score": score,
                    "contact": hit,
                    "trajectory": x,
                    "predictions": forecasts(f[:3]),
                }
                cam.save(folder / f"arm-{key}.npz", meta)
                np.savez_compressed(folder / f"guide-{key}.npz", photo=photo, guide=f)
                print(key, score, flush=True)
    finally:
        rig.close()


def audit(folder, simulate=False):
    policy = agents()[0]
    logs = {
        r["i"]: r
        for p in DATA.glob("part-*.jsonl")
        for r in map(json.loads, p.read_bytes().splitlines())
    }
    counts = {}
    for i, case in selected():
        for k in (0, 1):
            key = f"{i}-{k}"
            with np.load(folder / f"arm-{key}.npz", allow_pickle=False) as file:
                arm = dict(file)
            with np.load(folder / f"guide-{key}.npz", allow_pickle=False) as file:
                photo, frames = file["photo"], file["guide"]
            meta = json.loads(str(arm["meta"]))
            row = logs[i]["twins"][k]
            duel.require(
                row["score"]["jepa"] == meta["score"]
                and row["trajectory"] == meta["trajectory"],
                "Scored trial mismatch",
            )
            duel.require(
                [duel.digest(f.tobytes()) for f in frames] == row["rgb"]
                and duel.digest(photo.tobytes()) == logs[i]["goal_rgb"],
                "RGB digest mismatch",
            )
            agent = policy(photo.copy(), frames[:3].copy())
            tick = cam = 0
            actions = []
            reply = None
            while True:
                try:
                    item = agent.send(reply)
                except StopIteration:
                    break
                reply = None
                if type(item) is int:
                    duel.require(
                        arm["request"][cam] == tick and arm["view"][cam] == item,
                        "Request mismatch",
                    )
                    reply = arm["rgb"][cam].copy()
                    cam += 1
                else:
                    tick += 1
                    actions.append(item.copy())
            duel.require(
                cam == len(arm["view"]) and tick == len(arm["ctrl"]),
                "Truncated recording",
            )
            np.testing.assert_allclose(
                actions, arm["ctrl"], atol=0 if simulate else 1e-10, rtol=0
            )
            counts[key] = {"rgb": cam, "steps": tick, "poses": len(arm["state"])}
            if simulate:
                rig = Rail()
                try:
                    f, x, hit = rig.twins(case["kind"], case["rail"])[k]
                    np.testing.assert_array_equal(f, frames)
                    np.testing.assert_array_equal(photograph(case), photo)
                finally:
                    rig.close()

                def drive():
                    j = 0
                    for step in range(tick + 1):
                        while j < cam and arm["request"][j] == step:
                            yield int(arm["view"][j])
                            j += 1
                        if step < tick:
                            yield arm["ctrl"][step]

                tape = capture.Recorder()
                verdict = run(case, drive, x[-1], tape)
                if tape.samples[-1] != tick:
                    tape.sample(tape.last)
                duel.require(verdict == meta["score"], "Replay score mismatch")
                for field, values in [
                    ("rgb", tape.images),
                    ("state", tape.states),
                    ("step", tape.samples),
                ]:
                    np.testing.assert_array_equal(arm[field], values)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=["record", "check", "physics"])
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "evidence")
    a = p.parse_args()
    if a.op == "record":
        record(a.folder)
    else:
        print(json.dumps(audit(a.folder, a.op == "physics"), indent=2))
