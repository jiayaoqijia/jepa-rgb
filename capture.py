"""Record observations and actions from deterministic reruns of specified trials.

The observer is downstream of the simulator. Its only output is the recording.
"""

import argparse
import json
import platform
from pathlib import Path

import mujoco
import numpy as np

import duel
from benchmark import scene

OLD_INDEX = 4552
HZ = 500
STRIDE = 20
TASKS = [
    "jepa",
    "jepa_perturbation",
    "cube_turn",
    "marker_insertion",
    "airpods_insertion",
]


class Recorder:
    def __init__(self):
        self.controls = []
        self.images = []
        self.views = []
        self.requests = []
        self.samples = []
        self.states = []

    def on_frame(self, camera, frame):
        self.views.append(camera)
        self.requests.append(len(self.controls))
        self.images.append(frame)

    def __call__(self, model, data):
        self.controls.append(data.ctrl.copy())
        if len(self.controls) % STRIDE == 1:
            self.sample(data)
        self.last = data

    def sample(self, data):
        self.samples.append(len(self.controls))
        self.states.append(
            np.r_[data.qpos, data.mocap_pos.ravel(), data.mocap_quat.ravel()]
        )

    def save(self, path, meta):
        if self.samples[-1] != len(self.controls):
            self.sample(self.last)
        np.savez_compressed(
            path,
            meta=json.dumps(meta, sort_keys=True, allow_nan=False),
            view=self.views,
            request=self.requests,
            rgb=self.images,
            ctrl=self.controls,
            step=self.samples,
            state=self.states,
        )


def select(cases):
    # Pick with manifest order alone. Never consult scores in the selection step.
    for task in TASKS:
        i = next(
            i
            for i, x in enumerate(cases)
            if x["condition"] == "shifted" and x["scene"]["task"] == task
        )
        yield task, "entry", i, cases[i]["scene"]
    regressions = json.loads((duel.ROOT / "regressions.json").read_text())
    if regressions[1]["seed"] == 7795224921231598583:
        yield "late_entry", "entry", 75, regressions[1]
    else:
        yield "late_entry", "entry", 75, cases[75]["scene"]
    regression = regressions[0]
    for policy in ("previous", "entry"):
        yield "repair_" + policy, policy, OLD_INDEX, regression


def record(folder, out):
    plan, cases = duel.verify(folder)
    duel.init()
    out.mkdir(parents=True, exist_ok=False)
    for tag, policy, i, row in select(cases):
        recorder = Recorder()
        score = scene.run(row, duel.policies[policy], recorder)
        info = dict(
            policy=policy,
            index=i,
            row=row,
            score=score,
            source=plan["policies"][policy]["sha256"],
            hz=HZ,
            manifest=None
            if tag.startswith("repair_")
            or (tag == "late_entry" and cases[i]["scene"] != row)
            else plan["manifest"],
            platform=platform.system(),
            arch=platform.machine(),
            python=platform.python_version(),
            mujoco=mujoco.__version__,
            numpy=np.__version__,
        )
        recorder.save(out / f"{tag}.npz", info)
        print(tag, i, row["seed"], score, flush=True)


def check(folder, out):
    plan, cases = duel.verify(folder)
    pairs = duel.collect(folder)
    regression = json.loads((folder.parent / "regression.json").read_bytes())["results"]
    for tag, policy, i, row in select(cases):
        with np.load(out / f"{tag}.npz", allow_pickle=False) as f:
            info = json.loads(str(f["meta"]))
            repair = tag.startswith("repair_") or (
                tag == "late_entry" and cases[i]["scene"] != row
            )
            score = (regression[int(tag == "late_entry")] if repair else pairs[i])[
                policy
            ]
            duel.require(
                info["row"] == row and info["index"] == i and info["policy"] == policy,
                tag,
            )
            duel.require(
                info["source"] == plan["policies"][policy]["sha256"], "Policy changed"
            )
            duel.require(
                info["manifest"] == (None if repair else plan["manifest"]),
                "Manifest changed",
            )
            duel.require(
                info["score"] == score and len(f["ctrl"]) == score["steps"],
                "Different score",
            )
            duel.require(
                np.bincount(f["view"], minlength=3).tolist() == score["frames"],
                "Camera count",
            )
            duel.require(
                f["step"].tolist()
                == sorted(set(range(1, score["steps"] + 1, STRIDE)) | {score["steps"]}),
                "Missing states",
            )
            duel.require(
                len(f["state"]) == len(f["step"]) and np.isfinite(f["state"]).all(),
                "Bad state",
            )
            print(tag, i, score["success"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("record", "check"))
    p.add_argument("--folder", type=Path, default=duel.ROOT / "results/match")
    p.add_argument("--out", type=Path, default=duel.ROOT / "evidence")
    args = p.parse_args()
    (record if args.action == "record" else check)(args.folder, args.out)
