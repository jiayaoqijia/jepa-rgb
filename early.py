"""Point the identical frozen evaluator at the two-scan development experiment."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import duel

STUDY = duel.ROOT / "studies/two_scans"


@contextmanager
def use_earlier():
    orig, file = duel.ROOT, duel.FILES["entry"]
    try:
        duel.ROOT = STUDY
        duel.FILES["entry"] = STUDY / "entry.py"
        yield STUDY
    finally:
        duel.ROOT = orig
        duel.FILES["entry"] = file


_initialize = duel.init


def init_earlier():
    # Spawned workers start with default paths, even if the parent has
    # already switched the entry to the archived two-scan build.
    with use_earlier():
        _initialize()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "rerun", "one", "capture"])
    p.add_argument("--index", type=int, default=75)
    p.add_argument("--out", type=Path, default=duel.ROOT / "runs/two_scans")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    with use_earlier() as root:
        source = root / "results/match"
        plan, cases = duel.verify(source)
        if a.action == "verify":
            print(len(duel.collect(source)), "pairs verified")
        elif a.action == "one":
            if not 0 <= a.index < len(cases):
                p.error("Invalid index")
            duel.init()
            print(duel.pair((a.index, cases[a.index])))
        elif a.action == "capture":
            import capture

            capture.record(source, a.out)
        else:
            if not a.out.exists():
                duel.freeze(
                    a.out, plan["n"], plan["extra"], plan["seed"], plan["focus"]
                )
            if duel.verify(a.out)[0]["manifest"] != plan["manifest"]:
                raise ValueError("Manifest mismatch")
            duel.init = init_earlier
            duel.run(a.out, a.jobs, 0, None)
            print(len(duel.collect(a.out)), "pairs verified")
