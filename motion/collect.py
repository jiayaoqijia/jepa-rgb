"""Training set. Export RGB statistics, with no simulator positions or labels."""

import argparse
import random
from pathlib import Path

import numpy as np
from .rail import Rail, moments


def collect(path, seed, n):
    rig = Rail()
    try:
        rng = random.Random(seed)
        ids = [rng.getrandbits(63) for _ in range(n)]
        sequences = []
        for index, i in enumerate(ids):
            if index % 3 == 2:
                both = rig.twins("impact", i)
                sequences.append(moments(both[0][0]))
                continue
            gen = random.Random(i)
            while True:
                width = gen.uniform(6, 18.8)
                state = rig.inverse @ [gen.uniform(-width, width) for _ in range(3)]
                if np.abs(rig.past @ state).max() < 19.8:
                    break
            frames, _, _ = rig.clip(state, i)
            sequences.append(moments(frames))
        np.savez_compressed(
            path,
            inputs=np.stack(sequences),
            calibration=moments(rig.calibrate()),
            seeds=ids,
        )
    finally:
        rig.close()
    print("Guide training clips", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=7547902384103172)
    p.add_argument("--n", type=int, default=3072)
    collect(**vars(p.parse_args()))
