"""Collect RGB transitions under random goal permutations, without success filtering."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import controller
import duel

from .camera import patches
from .sim import LETTERS, cases, run


class Recorder:
    def __init__(self, decide):
        self.decide = decide
        self.pending = None
        self.samples = []

    def choose(self, head, letter):
        slot = self.decide(head, letter)
        if self.pending is not None:
            raise ValueError("No post-action frame")
        self.pending = (patches(head), letter, slot)
        return slot

    def __call__(self, model, data):
        pass  # The observer API also calls this on every physics step.

    def on_frame(self, camera, frame):
        if self.pending is not None:
            if camera != 0:
                raise ValueError("Expected a parked-arm head frame after a placement")
            self.samples.append((*self.pending, patches(frame)))
            self.pending = None


def rollout(case):
    word = case["goal"]
    rec = Recorder(lambda head, letter: word.index(LETTERS[letter]))
    score = run(case, lambda: controller.policy(rec.choose), rec)
    return score, rec.samples


def collect(folder, seed, repeats, jobs):
    planned = cases(seed, repeats, train=True)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "train.jsonl").write_bytes(b"".join(map(duel.encode, planned)))
    data, passed = [], 0
    with (
        ProcessPoolExecutor(max_workers=jobs) as pool,
        (folder / "scores.jsonl").open("wb") as log,
    ):
        for index, (score, samples) in enumerate(pool.map(rollout, planned)):
            log.write(
                duel.encode(dict(index=index, score=score, transitions=len(samples)))
            )
            passed += score["success"]
            data.extend((index, *r) for r in samples)
            if (index + 1) % 24 == 0:
                print(
                    index + 1,
                    "episodes",
                    passed,
                    "passes",
                    len(data),
                    "transitions",
                    flush=True,
                )
    episode, x, letter, slot, y = map(np.asarray, zip(*data))
    np.savez_compressed(
        folder / "transitions.npz", episode=episode, x=x, letter=letter, slot=slot, y=y
    )
    print(len(planned), "training episodes", passed, "passes", len(x), "transitions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    collect(**vars(args))
