"""Freeze, run and verify a paired RGB-only MuJoCo comparison.

A worker always evaluates all three policies on the same scene, starting over from
the same row each time. No simulator code or scores are exposed to the policy.
"""

import argparse
import ast
import zlib
import hashlib
import json
import os
import platform
import random
import secrets
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UP = ROOT / "external" / "2265"
REV = "3887a7df8eb57c78dc201614e3feb0b73075d23f"
FILES = {
    "entry": ROOT / "entry.py",
    "baseline": UP / "main.py",
    "previous": ROOT / "previous/main.py",
}
sys.path.append(str(UP))
from benchmark import evaluate, generate, unpack


def require(test, msg):
    if not test:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(row):
    return (
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def unpack_entry(code):
    """Check the exact decoder shape without running the entry."""
    start = b"#coding:L1\nimport zlib;exec(zlib.decompress(\x27\x27\x27"
    end = b"\x27\x27\x27.encode('L1'),-9))"
    require(code.startswith(start) and code.endswith(end), "Unrecognized entry format")
    value = ast.literal_eval(code[len(start) - 3 : 3 - len(end)].decode("latin1"))
    payload = value.encode("latin1")
    unpacker = zlib.decompressobj(-9)
    source = unpacker.decompress(payload) + unpacker.flush()
    require(unpacker.eof and not unpacker.unused_data, "Invalid compressed stream")
    require(
        source == (ROOT / "compact.py").read_bytes(), "Packed and plain files differ"
    )
    return source


def fingerprint():
    rev = subprocess.check_output(
        ["git", "-C", UP, "rev-parse", "HEAD"], text=True
    ).strip()
    require(rev == REV, "Wrong benchmark revision")
    subprocess.run(
        ["git", "-C", UP, "diff", "--quiet", "HEAD", "--", "benchmark", "main.py"],
        check=True,
    )
    files = {}
    for name, path in FILES.items():
        code = path.read_bytes()
        plain = unpack_entry(code) if name == "entry" else unpack.unpack(code)
        if name == "entry":
            require(
                plain == unpack.unpack((ROOT / "main.py").read_bytes()),
                "Packed and plain files differ",
            )
        files[name] = dict(
            bytes=len(code),
            sha256=digest(code),
            plain_bytes=len(plain),
            plain_sha256=digest(plain),
        )
    return dict(
        revision=rev,
        policies=files,
        runner=digest(Path(__file__).read_bytes()),
        canonical=digest((ROOT / "main.py").read_bytes()),
        prior=digest((ROOT / "prior.json").read_bytes()),
    )


def draw(seed, n, extra, count=800):
    # Sample all cells with independent generator seeds. Shift only initial
    # normalized XY offsets. Keep the perturbation and the physics unchanged.
    rng = random.Random(seed)
    cases = []
    special = {"earbud": "airpods_insertion", "recovery": "jepa_perturbation"}
    for condition in ("standard", "shifted", *special):
        total = count if condition in special else n
        rows = generate.generate(rng.getrandbits(128), 0, total)["test"]
        if condition in special:
            rows = [r for r in rows if r["task"] == special[condition]]
        for row in rows:
            if condition != "standard":
                for name, xy in row["offsets"].items():
                    row["offsets"][name] = [
                        round(v + rng.choice([-extra, extra]), 6) for v in xy
                    ]
            cases.append(dict(condition=condition, scene=row))
    rng.shuffle(cases)
    return cases


def freeze(folder, n, extra, seed, focus):
    require(n > 0 and extra > 0, "Use a positive count and shift")
    spec = fingerprint()
    seed = secrets.randbits(128) if seed is None else seed
    cases = draw(seed, n, extra, focus)
    validate(cases)
    manifest = b"".join(map(encode, cases))
    spec.update(
        seed=seed,
        n=n,
        extra=extra,
        focus=focus,
        manifest=digest(manifest),
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "cases.jsonl").write_bytes(manifest)
    (folder / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(spec)


def validate(cases):
    history = [
        r
        for split in ["train", "test", "confirm"]
        for r in evaluate.load_jsonl(UP / "benchmark/trials" / (split + ".jsonl"))
    ]
    # Previous studies and every local development layout stay out of this draw.
    prior = {
        k: set(v) for k, v in json.loads((ROOT / "prior.json").read_text()).items()
    }
    fresh = [c["scene"] for c in cases]
    evaluate.validate_splits(history, fresh)
    for item in fresh:
        require(
            str(item["seed"]) not in prior["seeds"]
            and digest(evaluate._layout_key(item).encode()) not in prior["layouts"],
            "Development overlap",
        )


def verify(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    for key, val in fingerprint().items():
        require(plan[key] == val, f"{key} changed after freeze")
    cases = draw(plan["seed"], plan["n"], plan["extra"], plan["focus"])
    data = (folder / "cases.jsonl").read_bytes()
    require(
        digest(data) == plan["manifest"] and data == b"".join(map(encode, cases)),
        "Manifest mismatch",
    )
    validate(cases)
    return plan, cases


def init():
    global policies
    policies = {}
    for name, src in FILES.items():
        ns = {"__name__": name}
        exec(compile(src.read_bytes(), str(src), "exec"), ns)
        policies[name] = ns["policy"]


def pair(args):
    from benchmark import scene

    i, case = args
    row = case["scene"]
    scores = dict(index=i, seed=row["seed"])
    for key in FILES:
        try:
            result = scene.run(row, policies[key])
            encode(result)
        except Exception as exc:
            # A failed episode stays in the denominator. No resets.
            result = dict(success=False, error=repr(exc))
        scores[key] = result
    return scores


def run(folder, jobs, start, stop):
    import mujoco
    import numpy

    plan, cases = verify(folder)
    stop = len(cases) if stop is None else stop
    require(0 <= start < stop <= len(cases), "Bad range")
    require(
        mujoco.__version__ == "4.2.0" and numpy.__version__ == "2.6.0",
        "Use pinned dependencies",
    )
    dest = folder / f"pairs-{start}-{stop}.jsonl"
    metadata = dict(
        manifest=plan["manifest"],
        python=platform.python_version(),
        platform=platform.system(),
        arch=platform.machine(),
        mujoco=mujoco.__version__,
        numpy=numpy.__version__,
        gl=os.environ.get("MUJOCO_GL", "default"),
        start=start,
        stop=stop,
        jobs=jobs,
    )
    processed = start
    if dest.exists():
        for line in dest.read_bytes().splitlines():
            item = json.loads(line)
            require(
                item["index"] == processed
                and item["seed"] == cases[processed]["scene"]["seed"],
                "Bad partial run",
            )
            processed += 1
    tic = time.monotonic()
    print(metadata, "resuming at", processed, flush=True)
    with dest.open("ab") as log, ProcessPoolExecutor(jobs, initializer=init) as pool:
        it = enumerate(cases[processed:stop], processed)
        for item in pool.map(pair, it, chunksize=1):
            log.write(encode(item))
            log.flush()
            if (item["index"] - processed + 1) % 100 == 0:
                print(
                    item["index"] + 1,
                    "/",
                    stop,
                    round(time.monotonic() - tic, 2),
                    flush=True,
                )
    require(fingerprint()["policies"] == plan["policies"], "Policy changed during run")
    metadata["sha256"] = digest(dest.read_bytes())
    dest.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Complete", dest, metadata["sha256"], flush=True)


def collect(folder):
    plan, cases = verify(folder)
    seen = {}
    for path in sorted(folder.glob("pairs-*.jsonl")):
        meta = json.loads(path.with_suffix(".json").read_bytes())
        data = path.read_bytes()
        require(
            meta["manifest"] == plan["manifest"] and digest(data) == meta["sha256"],
            "Shard mismatch",
        )
        parts = data.splitlines()
        require(len(parts) == meta["stop"] - meta["start"], "Partial shard")
        for i, line in enumerate(parts, meta["start"]):
            item = json.loads(line)
            require(
                item["index"] == i
                and i not in seen
                and item["seed"] == cases[i]["scene"]["seed"],
                "Unexpected pair",
            )
            for key in FILES:
                require(type(item[key]["success"]) is bool, "Missing score")
            seen[i] = dict(**cases[i], **item)
    require(len(seen) == len(cases), "Missing pairs")
    return [seen[i] for i in range(len(cases))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "-n", type=int, default=540, help="episodes per task per condition"
    )
    parser.add_argument("--focus", type=int, default=800)
    parser.add_argument("--extra", type=float, default=0.22)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    a = parser.parse_args()
    if a.action == "freeze":
        freeze(a.folder, a.n, a.extra, a.seed, a.focus)
    elif a.action == "run":
        run(a.folder, a.jobs, a.start, a.stop)
    else:
        print(len(collect(a.folder)), "pairs verified")
