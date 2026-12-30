"""Independently drive MuJoCo with the archived action tape. Linux x86-64/OSMesa.

This audit never imports or runs a controller. It compares every captured image
and every recorded pose with a new simulation, then compares the final score.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from duel import ROOT, require
from benchmark import scene


def replay(path):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        images, views, requests, controls, steps, states = (
            f[k] for k in ("rgb", "view", "request", "ctrl", "step", "state")
        )
    sim = scene.Scene(meta["row"])
    pose = frame = 0
    try:
        for tick in range(len(controls) + 1):
            while frame < len(requests) and requests[frame] == tick:
                rgb = sim.see(int(views[frame]))
                require(
                    np.array_equal(rgb, images[frame]),
                    f"{path.name} RGB mismatch at tick {tick}",
                )
                frame += 1
            if tick == len(controls):
                break
            sim.step(controls[tick])
            if pose < len(steps) and steps[pose] == tick + 1:
                d = sim.d
                state = np.r_[d.qpos, d.mocap_pos.ravel(), d.mocap_quat.ravel()]
                require(
                    np.array_equal(state, states[pose]),
                    f"{path.name} pose mismatch at tick {tick + 1}",
                )
                pose += 1
        require(
            pose == len(states) == len(steps)
            and frame == len(images) == len(views) == len(requests),
            "Incomplete tape",
        )
        require(sim.score() == meta["score"], f"{path.name} score mismatch")
    finally:
        if sim.renderer is not None:
            sim.renderer.close()
    return dict(steps=len(controls), poses=pose, frames=frame, score_match=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "evidence")
    a = p.parse_args()
    files = sorted(a.folder.glob("*.npz"))
    require(len(files) > 0, "No records")
    report = {f.stem: replay(f) for f in files}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
