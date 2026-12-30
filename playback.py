"""Replay only sensor bytes in a policy, with no simulator import.

Run with Python's -I switch. No task label, seed, joint position, motion helper
or file handle is sent to the generator. The saved actions are used to check
each reply after it has been produced.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def require(value, reason):
    if not value:
        raise ValueError(reason)


def test(file, trace, exact=False):
    ns = {"__name__": "standalone"}
    exec(compile(file.read_bytes(), str(file), "exec"), ns)
    controller = ns["policy"]()
    with np.load(trace, allow_pickle=False) as data:
        rgb, request, view, ctrl = (data[s] for s in ["rgb", "request", "view", "ctrl"])
    require(
        rgb.shape == (len(view), 240, 320, 3) and rgb.dtype == np.uint8, "Bad pixels"
    )
    require(ctrl.shape[1:] == (14,) and np.isfinite(ctrl).all(), "Bad saved controls")
    frames = 0
    actions = []
    reply = None
    while True:
        try:
            output = controller.send(reply)
        except StopIteration:
            break
        reply = None
        if type(output) is int:
            require(
                frames < len(view)
                and view[frames] == output
                and request[frames] == len(actions),
                f"Camera mismatch at request {frames}",
            )
            reply = rgb[frames].copy()
            frames += 1
        else:
            require(
                len(actions) < len(ctrl) and output.shape == (14,), "Unexpected action"
            )
            actions.append(output.copy())
    require(
        frames == len(view) and len(actions) == len(ctrl), "Wrong action or frame count"
    )
    actions = np.array(actions)
    err = float(np.max(np.abs(actions - ctrl)))
    require(
        err <= (0 if exact else 1e-11),
        f"Action mismatch {trace.name} {file.name} {err}",
    )
    return dict(
        steps=len(actions),
        frames=frames,
        max_error=err,
        sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
    )


def verify(folder, root=ROOT, exact=False):
    result = {}
    for file in sorted(folder.glob("*.npz")):
        if file.stem == "repair_previous":
            programs = [ROOT / "previous/main.py"]
        else:
            programs = [
                root / name
                for name in (
                    "entry.py",
                    "main.py",
                    "compact.py",
                    "policy_src.py",
                    "controller.py",
                )
                if (root / name).exists()
            ]
            require(len(programs) >= 4, "Missing policy files")
        outcomes = {str(p): test(p, file, exact) for p in programs}
        require(
            len({v["sha256"] for v in outcomes.values()}) == 1,
            "Policy variants disagree",
        )
        result[file.stem] = next(iter(outcomes.values()))
    require(len(result) == 8, "Incomplete set of recordings")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--folder", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, exact=args.exact), indent=2))
