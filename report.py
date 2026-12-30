"""Make a local HTML report with a chapter player, optionally embedding the MP4s."""

import argparse
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "jepa": "Arrange JEPA",
    "jepa_perturbation": "Recover moved letters",
    "cube_turn": "Turn the cube",
    "marker_insertion": "Place two markers",
    "airpods_insertion": "Dock an earbud",
}
VIDEOS = ("five-tasks", "recovery")


def read(path):
    return json.loads((ROOT / path).read_bytes())


def row(name, group):
    fields = "".join(
        f"<td>{group[k]:,}</td>" for k in ("n", "entry", "previous", "baseline")
    )
    return f"<tr><th scope='row'>{name}</th>{fields}</tr>"


def page(portable=False):
    report = read("results/summary.json")
    early = read("studies/two_scans/results/summary.json")
    scores = report["sample"]["all"]
    first = early["sample"]["all"]
    compared = scores["compared_with"]["baseline"]
    rows = [row(title, report["task"][task]) for task, title in TASKS.items()]
    sources = []
    for name in VIDEOS:
        file = f"media/{name}.mp4"
        if portable:
            file = (
                "data:video/mp4;base64,"
                + base64.b64encode((ROOT / file).read_bytes()).decode()
            )
        sources.append(file)
    chapters = read("media/chapters.json")
    buttons = []
    for i, c in enumerate(chapters, 1):
        title = TASKS[c["task"]]
        buttons.append(
            f"""<button data-clip="0" data-start="{c["start"]}" data-stop="{c["stop"]}"><span>0{i}</span>{title}</button>"""
        )
    poster = "media/preview.jpg"
    if portable:
        poster = (
            "data:image/jpeg;base64,"
            + base64.b64encode((ROOT / poster).read_bytes()).decode()
        )
    data = {
        "POSTER": poster,
        "TASKS": "".join(rows),
        "OVERALL": row("All starts", scores),
        "CHAPTERS": "".join(buttons),
        "RATE": f"{scores['entry']:,} / {scores['n']:,}",
        "OLD": f"{first['entry']:,} of {first['n']:,}",
        "PAIRED": f"{compared['wins']} wins and {compared['losses']} losses",
        "P": f"{compared['exact_mcnemar_p']:.3g}",
        "FIRST": sources[0],
        "SECOND": sources[1],
    }
    html = (ROOT / "docs/report.template.html").read_text()
    for name, value in data.items():
        html = html.replace(f"@@{name}@@", value)
    if "@@" in html:
        raise ValueError("Unresolved field")
    return html


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portable", type=Path)
    a = p.parse_args()
    out = a.portable or ROOT / "report.html"
    out.write_text(page(bool(a.portable)))
    print(out, out.stat().st_size, "bytes")
