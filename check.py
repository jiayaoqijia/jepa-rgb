"""Run unchanged upstream tests or the official command from the 2265 repo in an isolated directory."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from duel import ROOT, UP, fingerprint, pair, init, verify


def read_cases(folder):
    """Load either experiment and check the stored policy and case hashes."""
    return verify(folder)


def stage(dest):
    shutil.copy2(ROOT / "main.py", dest / "main.py")
    shutil.copytree(
        UP / "benchmark",
        dest / "benchmark",
        ignore=shutil.ignore_patterns("__pycache__", "results"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["test", "train", "confirm", "tests", "one"])
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/match")
    args = parser.parse_args()
    fingerprint()
    if args.action == "one":
        _, cases = read_cases(args.folder)
        if args.index < 0 or args.index >= len(cases):
            parser.error("Trial index outside the manifest")
        init()
        print(
            json.dumps(
                {**cases[args.index], **pair((args.index, cases[args.index]))}, indent=2
            )
        )
        return
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        stage(dest)
        if args.action == "tests":
            cmd = [
                "unittest",
                "-v",
                "benchmark.test_policy",
                "benchmark.test_scene",
                "benchmark.test_studio",
            ]
        else:
            cmd = [
                "benchmark.evaluate",
                "--split",
                args.action,
                "--jobs",
                str(args.jobs),
            ]
            if args.limit:
                cmd.extend(["--limit", str(args.limit)])
            if args.out:
                if args.out.exists():
                    parser.error("Output already exists. Choose a new path.")
                args.out.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--out", str(args.out.resolve())])
        subprocess.run([sys.executable, "-m", *cmd], cwd=dest, check=True)


if __name__ == "__main__":
    main()
