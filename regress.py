"""Replay previously seen hard scenes. Do not add these to a fresh success rate."""

import json, platform, sys
from concurrent.futures import ProcessPoolExecutor
import numpy, mujoco
import duel

FAILURES = {
    4276219867594591861,
    1368355277447771521,
    4880175472409860849,
    9019426008920276751,
}


def main():
    data = json.loads((duel.ROOT / "regressions.json").read_bytes())
    spec = duel.fingerprint()
    spec.update(
        python=platform.python_version(),
        system=platform.system(),
        mujoco=mujoco.__version__,
        numpy=numpy.__version__,
    )
    with ProcessPoolExecutor(6, initializer=duel.init) as pool:
        rows = list(pool.map(duel.pair, enumerate(dict(scene=r) for r in data)))
    for row in rows:
        row["v1_earbud_miss"] = row["seed"] in FAILURES
    spec.update(results=rows)
    print(json.dumps(spec, indent=1, allow_nan=False))
    historic = [r for r in rows if r["v1_earbud_miss"]]
    assert len(historic) == 4 and all(r["entry"]["success"] for r in historic)


if __name__ == "__main__":
    main()
