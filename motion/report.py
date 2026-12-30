"""Compute task scores and paired comparisons from raw simulation logs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from duel import digest, require
from .bench import load, validate, METHODS, KINDS, DATA, HERE
from .build import make


def read_logs(folder):
    cases = load(folder)
    validate(cases)
    manifest = digest((folder / "cases.jsonl").read_bytes())
    logs = {}
    for path in folder.glob("part-*.jsonl"):
        info = json.loads(path.with_suffix(".json").read_bytes())
        content = path.read_bytes()
        require(
            info["manifest"] == manifest and info["scores"] == digest(content),
            "Bad log digest",
        )
        interval = range(info["start"], info["stop"])
        for i, line in zip(interval, content.splitlines(), strict=True):
            result = json.loads(line)
            require(result["i"] == i and i not in logs, "Wrong or repeated case")
            logs[i] = result
    require(set(logs) == set(range(len(cases))), "Incomplete benchmark")
    return [(case, logs[i]) for i, case in enumerate(cases)]


def metrics(rows, method):
    targets = [t for r in rows for t in r["twins"]]
    scores = [t["score"][method] for t in targets]
    errors = [abs(t["forecast"][method] - t["trajectory"][-1]) for t in targets]
    return {
        "passed": sum(s["success"] for s in scores),
        "runs": len(scores),
        "pairs_solved": sum(
            all(t["score"][method]["success"] for t in r["twins"]) for r in rows
        ),
        "mean_absolute_forecast_mm": round(float(np.mean(errors)), 4),
        "max_absolute_forecast_mm": round(max(errors), 4),
        "max_letter_mm": round(max(s.get("mm", 0) for s in scores), 4),
    }


def compare(rows, method):
    # The two histories of a single table layout are related. Give that layout
    # one vote based on how many of the two episodes each policy solved.
    def successes(r, key):
        return sum(t["score"][key]["success"] for t in r["twins"])

    margins = [successes(r, "jepa") - successes(r, method) for r in rows]
    wins = sum(d > 0 for d in margins)
    losses = sum(d < 0 for d in margins)
    n = wins + losses
    p = min(1, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(rows) - n,
        "two_sided_sign_test": p,
    }


def build(folder=DATA):
    for name, code in make().items():
        require(code == (HERE / name).read_bytes(), f"Bad {name} rebuild")
    require((HERE / "entry.py").stat().st_size < 2000, "Size limit")
    all_rows = read_logs(folder)
    pairs = [(c, r) for c, r in all_rows if c["kind"] in KINDS]
    distances = []
    for c, r in pairs:
        a, b = r["twins"]
        n = 2 if c["kind"] == "preload" else 1
        require(
            a["rgb"][3 - n : 3] == b["rgb"][3 - n : 3] and a["rgb"][0] != b["rgb"][0],
            "Frame identities changed",
        )
        require(
            r["columns"] == [c["goal"].index(k) for k in "JEPA"],
            "Template missed goal order",
        )
        distances.append(abs(a["trajectory"][-1] - b["trajectory"][-1]))
        for t in (a, b):
            for m in METHODS:
                s = t["score"][m]
                if s["success"]:
                    require(
                        s["mm"] < 5
                        and s["degrees"] < 5
                        and s["moves"]
                        == (2 if c["scene"]["task"] == "jepa_perturbation" else 0),
                        "Score mismatch",
                    )
    require(min(distances) > 10, "Twin success windows overlap")
    dynamic = {}
    for kind in (*KINDS, "all"):
        rows = [r for c, r in pairs if kind == "all" or c["kind"] == kind]
        dynamic[kind] = {m: metrics(rows, m) for m in METHODS}
        dynamic[kind]["episodes_with_contact"] = sum(
            t["contact"] for r in rows for t in r["twins"]
        )
    checks = {}
    for c, r in all_rows:
        if "score" in r:
            key = c["kind"] + "/" + c["scene"]["task"]
            row = checks.setdefault(key, {"passed": 0, "runs": 0})
            row["runs"] += 1
            row["passed"] += r["score"]["success"]
    rows = [r for _, r in pairs]
    return {
        "entry_bytes": (HERE / "entry.py").stat().st_size,
        "pairs": len(rows),
        "min_target_separation_mm": round(min(distances), 4),
        "dynamic": dynamic,
        "paired": {k: compare(rows, k) for k in METHODS[1:]},
        "other_checks": checks,
        "jepa_misses": [
            [r["i"], k]
            for r in rows
            for k, t in enumerate(r["twins"])
            if not t["score"]["jepa"]["success"]
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DATA)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    report = build(a.folder)
    out = a.folder / "summary.json"
    if a.check:
        require(json.loads(out.read_bytes()) == report, "Report mismatch")
    else:
        out.write_text(json.dumps(report, indent=2) + "\n")
    for key, row in report["dynamic"]["all"].items():
        print(key, row)
    print(report["paired"])
    print(report["other_checks"], "misses", report["jepa_misses"])
