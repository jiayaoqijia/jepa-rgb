"""Check raw logs and rebuild the two separate reports. Never pool the draws."""

import argparse
import hashlib
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import duel
from duel import FILES, ROOT, require, evaluate
import early
import recheck


def exact_p(wins, losses):
    """Two-sided exact McNemar test on discordant outcomes only."""
    count = wins + losses
    k = min(wins, losses)
    if count == 0 or 2 * k == count:
        return 1.0
    return min(1, (2 * sum(math.comb(count, j) for j in range(k + 1))) / (1 << count))


def check_score(task, score):
    # Recheck the parts of the upstream scoring rule exposed in the output.
    if not score["success"]:
        return
    correct = (
        score["stable"] and sum(score["frames"]) <= 100 and score["steps"] <= 30000
    )
    correct &= score["seconds"] == round(score["steps"] * 0.002, 3)
    if task.startswith("jepa"):
        correct &= (
            score["mm"] < 5
            and score["deg"] < 5
            and score["shifts"] == 2 * int(task.endswith("perturbation"))
        )
    elif task == "cube_turn":
        correct &= (
            score["bimanual"]
            and abs(score["turn"] - 90) < 5
            and abs(score["z"] - 28.5) < 2
        )
    elif task == "marker_insertion":
        correct &= all(64 < score[x + "_z"] < 74 for x in ("black", "red"))
    else:
        correct &= max(abs(score["x"]), abs(score["y"])) < 2.5 and abs(score["lid"]) < 5
    require(correct, f"Score contradicts exposed diagnostics for {task}")


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def accuracy(rows):
    n = len(rows)
    counts = {p: sum(row[p]["success"] for row in rows) for p in FILES}
    return dict(n=n, **counts)


def comparison(rows, other):
    paired = [r for r in rows if r["entry"]["success"] and r[other]["success"]]
    wins = sum(r["entry"]["success"] and not r[other]["success"] for r in rows)
    losses = sum(r[other]["success"] and not r["entry"]["success"] for r in rows)
    report = dict(
        wins=wins,
        losses=losses,
        both=len(paired),
        neither=len(rows) - len(paired) - wins - losses,
        exact_mcnemar_p=exact_p(wins, losses),
    )
    if paired:
        for k in ["entry", other]:
            report[k] = dict(
                mean_seconds=round(
                    statistics.fmean(r[k]["seconds"] for r in paired), 6
                ),
                mean_frames=round(
                    statistics.fmean(sum(r[k]["frames"]) for r in paired), 6
                ),
            )
    return report


def study(base):
    plan, cases = duel.verify(base / "match")
    rows = duel.collect(base / "match")
    require(len(rows) == 10 * plan["n"] + 2 * plan["focus"], "Sample size changed")
    for meta in (base / "match").glob("pairs-*.json"):
        data = json.loads(meta.read_bytes())
        require(
            [data[k] for k in ("platform", "arch", "mujoco", "numpy", "gl")]
            == ["Linux", "x86_64", "4.2.0", "2.6.0", "osmesa"],
            "Platform mismatch",
        )
    by_task = defaultdict(list)
    groups = defaultdict(list)
    for row in rows:
        task, condition = row["scene"]["task"], row["condition"]
        for key in FILES:
            check_score(task, row[key])
        groups["all"].append(row)
        groups[condition].append(row)
        by_task[task].append(row)
        if condition in ("standard", "shifted"):
            groups["balanced"].append(row)
            groups[condition + "/" + task].append(row)
    summary = {"manifest": plan["manifest"], "task": {}, "sample": {}}
    for task, items in sorted(by_task.items()):
        summary["task"][task] = accuracy(items)
    for label, items in sorted(groups.items()):
        stats = accuracy(items)
        if "/" in label:
            require(len(items) == plan["n"], "Wrong cell size")
            stats["entry_lower_95"] = round(
                evaluate.binom_lower_95(stats["entry"], len(items)), 7
            )
        stats["compared_with"] = {
            p: comparison(items, p) for p in ("previous", "baseline")
        }
        summary["sample"][label] = stats
    regression = json.loads((base / "regression.json").read_bytes())
    tests = json.loads((base.parent / "regressions.json").read_bytes())
    require(
        all(regression[k] == v for k, v in duel.fingerprint().items()),
        "Different regression policy",
    )
    observed = regression["results"]
    require(
        [t["seed"] for t in tests] == [r["seed"] for r in observed],
        "Missing regressions",
    )
    for t, r in zip(tests, observed, strict=True):
        for k in FILES:
            check_score(t["task"], r[k])
    summary["regressions_only"] = accuracy(observed)
    misses = [r for r in rows if not all(r[k]["success"] for k in FILES)]
    return summary, misses, cases


def count(rows):
    return {"passed": sum(x["success"] for x in rows), "n": len(rows)}


def scores(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    return {
        c: dict(
            **count(g),
            by_task={
                t: count([i for i in g if i["task"] == t])
                for t in sorted(set(i["task"] for i in g))
            },
        )
        for c, g in grouped.items()
    }


def native():
    out = {}
    base = ROOT / "results/native"
    prior = json.loads((ROOT / "peers/prior.json").read_bytes())
    for label in ("zhao", "gao", "lon", "li", "cai-old", "cai"):
        path = base / label
        if label == "gao":
            with (path / "rows.csv").open() as f:
                data = [
                    dict(
                        task=r["task"],
                        seed=int(r["seed"]),
                        condition="stress",
                        success=bool(int(r["passed"])),
                    )
                    for r in csv.DictReader(f)
                ]
            seeds = random.Random((path / "key.txt").read_text().strip()).sample(
                range(10**9, 2 * 10**9), 40
            )
            expected = [
                [t, s]
                for s in seeds
                for t in ("jepa", "cube", "marker", "airpods", "tracking")
            ]
        elif label == "zhao":
            data = [
                dict(task=r["task"], seed=r["seed"], condition="test", success=r["ok"])
                for r in lines(path / "results.jsonl")
            ]
            expected = [[r["task"], r["seed"]] for r in lines(path / "manifest.jsonl")]
            cfg = json.loads((path / "config.json").read_text())
            require(
                cfg["manifest"]
                == hashlib.sha256((path / "manifest.jsonl").read_bytes()).hexdigest(),
                "Zhao manifest",
            )
        else:
            plan = json.loads((path / "plan.json").read_text())
            if label == "li" and (path / "part-0-200.jsonl").exists():
                data = []
                for p in sorted(
                    path.glob("part-*.jsonl"), key=lambda p: int(p.stem.split("-")[1])
                ):
                    _, lo, hi = p.stem.split("-")
                    require(len(data) == int(lo), "Unexpected part start")
                    data += lines(p)
                    require(len(data) == int(hi), "Incomplete part")
            else:
                data = lines(path / "rows.jsonl")
            require(
                [[r["task"], r["condition"], r["seed"]] for r in data] == plan["jobs"],
                "Native job order",
            )
            expected = [[t, s] for t, c, s in plan["jobs"]]
        require(
            expected == [[r["task"], r["seed"]] for r in data],
            "Native results differ from plan",
        )
        require(
            not set(prior[label]).intersection(str(r["seed"]) for r in data),
            "Native seed reused",
        )
        if label in ("gao", "zhao", "lon"):
            extra = lines(path / "extra.jsonl")
            require(
                [[r["task"], r["seed"]] for r in extra] == expected, "Different seeds"
            )
            data += extra
        for r in data:
            require(type(r["success"]) is bool, "Non-Boolean score")
            if "diagnostics" in r:
                d = r["diagnostics"]
                require(
                    r["success"] == bool(d.get("ok", d.get("passed"))),
                    "Native diagnostic disagrees",
                )
        results = scores(data)
        for c, target in results.items():
            require(
                len(target["by_task"]) == (6 if label == "lon" else 5), "Task count"
            )
            require(
                all(v["n"] == 40 for v in target["by_task"].values()),
                "Incomplete task",
            )
        require(len(results) == 2, "Missing condition")
        out[label] = dict(
            **count(data), conditions=results, errors=sum("error" in r for r in data)
        )
    return out


def probes():
    """Check matched translations, keeping each interface and metric separate."""
    base = ROOT / "results"
    data = lines(base / "probes/rows.jsonl")
    plan = json.loads((base / "probes/plan.json").read_bytes())
    rng = random.Random(plan["seed"])
    expected = []
    for task in ("letters", "push", "cube", "marker", "bud"):
        for _ in range(100):
            seed = rng.getrandbits(63)
            for name in ("cheng", "evan", "tang"):
                expected.append([name, task, seed])
    require(
        expected == plan["jobs"] == [[r["name"], r["task"], r["seed"]] for r in data],
        "Different source probes",
    )
    output = {}
    references = [row for row in data if row["name"] == "evan"]
    old = None
    for kind, names in [
        ("probes", ["cheng", "evan", "tang"]),
        ("rig_probes", ["entry", "previous", "baseline"]),
        ("release_probes", ["entry"]),
    ]:
        spec = json.loads((base / kind / "plan.json").read_bytes())
        require(
            duel.digest((ROOT / "peers" / (kind + ".py")).read_bytes())
            == spec["script"],
            "Changed probe",
        )
        logs = lines(base / kind / "rows.jsonl")
        if kind != "probes":
            root = early.STUDY if kind == "rig_probes" else ROOT
            match = json.loads((root / "results/match/plan.json").read_bytes())
            require(spec["policies"] == match["policies"], "Probe policy hash mismatch")
            require(
                spec["jobs"]
                == [
                    [row[k] for k in ("name", "task", "seed", "origin", "shift")]
                    for row in logs
                ],
                "Probe manifest mismatch",
            )
        require(len(logs) == 500 * len(names), "Wrong count")
        for i, row in enumerate(logs):
            ref = references[i // len(names)]
            require(
                row["name"] == names[i % len(names)]
                and all(row[k] == ref[k] for k in ("seed", "origin", "shift", "task")),
                "Different target shifts",
            )
            require(abs(math.hypot(*row["shift"]) - 10) < 1e-8, "Wrong translation")
            if "error" in row:
                require(not row["tracked"], "Error marked as tracked")
            else:
                diff = math.dist(
                    [b - a for a, b in zip(row["a"], row["b"])], row["shift"]
                )
                require(
                    abs(diff - row["residual_mm"]) < 1e-8
                    and row["tracked"] == (diff <= 2.5),
                    "Wrong approach score",
                )
        for name in names:
            group = [r for r in logs if r["name"] == name]
            label = "two_scans" if name == "entry" and kind == "rig_probes" else name
            if label == "two_scans":
                old = group
            if label == "entry":
                require(old == group, "First approach changed")
            output[label] = dict(
                n=len(group),
                tracked=sum(r["tracked"] for r in group),
                errors=sum("error" in r for r in group),
                by_task={
                    task: sum(r["tracked"] for r in group if r["task"] == task)
                    for task in sorted({r["task"] for r in group})
                },
            )
    return output


def save(path, value, check):
    text = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if check:
        require(path.read_text() == text, f"Stale output at {path}")
    else:
        path.write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Compare computed results with the archive"
    )
    p.add_argument("--folder", type=Path, help="Show counts for another completed draw")
    args = p.parse_args()
    if args.folder:
        rows = duel.collect(args.folder)
        for row in rows:
            for name in FILES:
                check_score(row["scene"]["task"], row[name])
        print(accuracy(rows))
        return
    with early.use_earlier() as root:
        earlier, misses, old_cases = study(root / "results")
        rows = duel.collect(root / "results/match")
        save(root / "results/summary.json", earlier, args.check)
        save(root / "results/misses.json", misses, args.check)
    summary, misses, cases = study(ROOT / "results")
    duel.evaluate.validate_splits(
        [v["scene"] for v in old_cases], [v["scene"] for v in cases]
    )
    old_rows = {r["index"]: r for r in rows}
    retest = recheck.collect(ROOT / "results/recovery")
    changed = []
    for r in retest:
        check_score("jepa_perturbation", r["entry"])
        prev = old_rows[r["index"]]["entry"]
        if not (prev["success"] and r["entry"]["success"]):
            changed.append(
                dict(
                    index=r["index"], seed=r["seed"], two_scans=prev, release=r["entry"]
                )
            )
    summary["retrospective_recovery"] = dict(
        n=len(retest),
        passed=sum(r["entry"]["success"] for r in retest),
        exceptions=changed,
    )
    summary["tracking_only"] = probes()
    summary["native"] = native()
    save(ROOT / "results/summary.json", summary, args.check)
    save(ROOT / "results/misses.json", misses, args.check)
    for name, record in (("Two scans", earlier), ("Release", summary)):
        print(name)
        for k in ["all", "standard", "shifted", "earbud", "recovery"]:
            print(
                k,
                {n: v for n, v in record["sample"][k].items() if n != "compared_with"},
            )
    print(
        "Tracked out of 500",
        {key: item["tracked"] for key, item in summary["tracking_only"].items()},
    )


if __name__ == "__main__":
    main()
