"""Make a silent 2× replay from saved MuJoCo states, RGB frames and model scores."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import (
    ACCENT,
    BG,
    GRAY,
    PANEL,
    SIZE,
    WHITE,
    WARM,
    Take,
    indices,
    text,
    video,
)
from .demo import select
from .evaluate import RESULTS, load
from .sim import LETTERS


def panel(take, goal, chapter, i):
    main, step = take.at(i)
    img = Image.new("RGB", SIZE, BG)
    img.paste(main, (0, 81))
    d = ImageDraw.Draw(img)
    text(d, 28, 42, f"0{chapter} / 02", 22, ACCENT)
    title = "Match the goal photo" if chapter == 1 else "Recover after two moves"
    text(d, 163, 42, title, 38, WHITE, False)
    text(d, 1208, 42, "MuJoCo simulation   /   2×", 20, GRAY, True, "rm")
    x = 1256
    text(d, x, 42, "GOAL IMAGE", 21, ACCENT)
    img.paste(Image.fromarray(goal[174:238, 80:240]).resize((320, 128)), (x, 80))
    head = np.flatnonzero((take.requests <= step) & (take.views == 0))[-1]
    text(d, x, 252, "HEAD CAMERA", 19, ACCENT)
    text(d, 1576, 252, f"{take.requests[head] / 500:.2f} s", 17, WHITE, True, "rm")
    img.paste(Image.fromarray(take.frames[head]), (x, 278))
    history = [m for m in take.info["decisions"] if m["tick"] <= step]
    text(d, x, 566, "LAST DECISION", 19, ACCENT)
    if history:
        move = history[-1]
        label = LETTERS[move["letter"]]
        text(d, x, 610, f"Place {label} in slot {move['slot'] + 1}", 29, WHITE, False)
        costs = move["costs"]
        for col, c in enumerate(costs):
            y = 659 + 39 * col
            tint = ACCENT if col == move["slot"] else GRAY
            text(d, x, y, f"{col + 1}", 19, tint)
            d.rectangle((x + 30, y - 4, x + 222, y + 4), fill=PANEL)
            d.rectangle(
                (x + 30, y - 4, x + 30 + int(192 * c / max(costs)), y + 4), fill=tint
            )
            text(d, 1576, y, f"{c:.2f}", 18, tint, True, "rm")
        text(d, x, 820, "Latent error, lower wins", 17, GRAY)
    else:
        text(d, x, 615, "Scanning the row", 27, WHITE, False)
    d.rectangle((0, 856, round(1600 * step / take.ctrl_len), 859), fill=ACCENT)
    if step == take.ctrl_len:
        ok = take.score["success"]
        text(d, 28, 880, "PASS" if ok else "MISS", 22, ACCENT if ok else WARM)
        text(
            d,
            145,
            880,
            f"Worst letter error    {take.score['mm']:.2f} mm    /    {take.score['degrees']:.2f}°",
            21,
            WHITE,
            False,
        )
    else:
        text(
            d,
            28,
            880,
            "Goal JEPA    /    Learned slot choice    /    Hand-coded arm motion",
            19,
            WHITE,
        )
    text(
        d,
        1574,
        880,
        f"Trial {take.info['index']}    /    {step / 500:05.2f} s",
        19,
        GRAY,
        True,
        "rm",
    )
    return img


def movie(folder, out):
    with video(out) as emit:
        for number, i in enumerate(select(load(RESULTS)), 1):
            take = Take(folder / f"trial-{i}.npz", 1232, 774)
            try:
                goal = np.load(folder / f"goal-{i}.npy", allow_pickle=False)
                for j in indices(len(take.steps), 2):
                    frame = panel(take, goal, number, j)
                    emit(frame)
                emit(frame, 37)
                if number == 2:
                    frame.save(out.with_suffix(".jpg"), quality=91)
                print("Rendered trial", i, flush=True)
            finally:
                take.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    movie(a.folder, a.out)
