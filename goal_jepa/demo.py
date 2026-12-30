"""Record two predetermined Linux trials. Replay the policy from its RGB inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

import capture
import controller
import duel
from .camera import patches
from .evaluate import RESULTS, load
from .model import Model, policy
from .sim import LETTERS, photograph, run


def select(rows):
    for task in ("jepa", "jepa_perturbation"):
        yield next(
            i
            for i, c in enumerate(rows)
            if c["goal"] != LETTERS and c["scene"]["task"] == task
        )


def record(out):
    out.mkdir(parents=True, exist_ok=False)
    rows = load(RESULTS)
    net = Model()
    for i in select(rows):
        case = rows[i]
        goal = photograph(case)
        target = net.encode(patches(goal))
        tape = capture.Recorder()
        decisions = []

        def choose(head, letter):
            costs = net.costs(net.encode(patches(head)), target, letter)
            slot = int(costs.argmin())
            decisions.append(
                {
                    "tick": len(tape.controls),
                    "letter": letter,
                    "slot": slot,
                    "costs": costs.tolist(),
                }
            )
            return slot

        score = run(case, lambda: controller.policy(choose), tape)
        meta = {
            "index": i,
            "goal": case["goal"],
            "row": case["scene"],
            "score": score,
            "decisions": decisions,
        }
        tape.save(out / f"trial-{i}.npz", meta)
        np.save(out / f"goal-{i}.npy", goal, allow_pickle=False)
        print(i, case["goal"], score, flush=True)


def replay(folder, exact=False):
    rows = load(RESULTS)
    logs = [
        json.loads(r) for r in (RESULTS / "forward.jsonl").read_bytes().splitlines()
    ]
    for i in select(rows):
        goal = np.load(folder / f"goal-{i}.npy", allow_pickle=False)
        agent = policy(goal)
        with np.load(folder / f"trial-{i}.npz", allow_pickle=False) as tape:
            meta = json.loads(str(tape["meta"]))
            rgb, view, request, ctrl = [
                tape[k] for k in ("rgb", "view", "request", "ctrl")
            ]
        duel.require(
            meta["score"] == logs[i]["score"]
            and meta["goal"] == rows[i]["goal"]
            and meta["row"] == rows[i]["scene"]
            and meta["index"] == i,
            "Wrong demo trial",
        )
        emitted = []
        frame = 0
        reply = None
        while True:
            try:
                item = agent.send(reply)
            except StopIteration:
                break
            reply = None
            if type(item) is int:
                duel.require(
                    item == view[frame] and len(emitted) == request[frame],
                    "Camera mismatch",
                )
                reply = rgb[frame]
                frame += 1
            else:
                emitted.append(item.copy())
        duel.require(
            frame == len(view) == len(request) == len(rgb)
            and len(emitted) == len(ctrl),
            "Incomplete demo",
        )
        np.testing.assert_allclose(emitted, ctrl, rtol=0, atol=0 if exact else 1e-11)
        decisions = meta["decisions"]
        duel.require(
            [[d["letter"], d["slot"]] for d in decisions] == logs[i]["commands"],
            "Command mismatch",
        )
        net = Model()
        for d in decisions:
            prev = np.flatnonzero((view == 0) & (request <= d["tick"]))[-1]
            z = net.encode(patches(rgb[prev]))
            costs = net.costs(z, net.encode(patches(goal)), d["letter"])
            np.testing.assert_allclose(costs, d["costs"], atol=1e-4, rtol=1e-5)
            duel.require(costs.argmin() == d["slot"], "Wrong selection")
        print("Replayed", i, len(emitted), "steps", frame, "camera frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["record", "replay"])
    p.add_argument("folder", type=Path)
    p.add_argument("--exact", action="store_true")
    args = p.parse_args()
    if args.command == "record":
        record(args.folder)
    else:
        replay(args.folder, args.exact)
