"""Paired MuJoCo replay with input crops and measured final errors. No interpolation."""

import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import Take, video, SIZE
from .bench import HERE
from .demo import selected

INK = "#09141e"
PAPER = "#f1f6fb"
MUTED = "#acbfce"
MINT = "#73e6c1"
ORANGE = "#ffb958"
LINE = "#314452"
TILE = "#132533"
RED = "#fc8267"
RATE = 3
HOLD = 46
INTRO = 38


@lru_cache(None)
def font(size, bold, mono):
    if mono:
        paths = ["/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf"]
    elif bold:
        paths = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "DejaVuSans-Bold.ttf",
        ]
    else:
        paths = ["/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"]
    for name in paths:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def title(d, x, y, s, size=20, color=PAPER, bold=False, mono=False, anchor="lm"):
    d.text((x, y), s, font=font(size, bold, mono), fill=color, anchor=anchor)


def camera_tiles(tape):
    with np.load(tape, allow_pickle=False) as z:
        return [
            Image.fromarray(f[95:145, 112:208]).resize(
                (156, 82), Image.Resampling.LANCZOS
            )
            for f in z["guide"]
        ]


def base(chapter, case):
    bg = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(bg)
    title(
        d,
        31,
        33,
        f"0{chapter} / 02    JEPA RGB    /    1,951 BYTES",
        19,
        MINT,
        mono=True,
    )
    title(
        d,
        1569,
        33,
        "MuJoCo simulation    /    3× playback",
        18,
        MUTED,
        mono=True,
        anchor="rm",
    )
    headline = (
        "The last two inputs are identical"
        if chapter == 1
        else "The guide hits a stop and rebounds"
    )
    title(d, 28, 85, headline, 43, bold=True)
    title(d, 1568, 83, "Arrange " + case["goal"], 31, PAPER, True, anchor="rm")
    d.line((800, 128, 800, 824), fill=LINE, width=2)
    return bg


def frame(bg, takes, tiles, idx, shown, end):
    img = bg.copy()
    d = ImageDraw.Draw(img)
    for k, (take, crops) in enumerate(zip(takes, tiles, strict=True)):
        left = 28 + 798 * k
        right = left + 746
        main, step = take.at(idx)
        img.paste(main, (left, 255))
        title(d, left, 142, f"RUN {'AB'[k]}", 21, PAPER, True)
        title(d, left, 180, "GUIDE", 16, ORANGE, mono=True)
        title(d, left, 203, "CROPS", 16, ORANGE, mono=True)
        for j in range(4):
            x = left + 78 + 165 * j + (17 if j == 3 else 0)
            title(
                d,
                x + 78,
                141,
                ["−240 ms", "−120 ms", "0 ms", "+240 ms"][j],
                17,
                MUTED if j < 3 else MINT,
                mono=True,
                anchor="mm",
            )
            if j < shown:
                img.paste(crops[j], (x, 159))
                d.line((x + 78, 159, x + 78, 166), fill=LINE, width=2)
                d.line((x + 78, 234, x + 78, 240), fill=LINE, width=2)
            else:
                d.rectangle((x, 159, x + 155, 240), fill=TILE)
                title(
                    d,
                    x + 78,
                    201,
                    "HIDDEN" if j == 3 else "·",
                    17,
                    MUTED,
                    mono=True,
                    anchor="mm",
                )
        d.line((left + 579, 129, left + 579, 240), fill=LINE, width=2)
        p = take.info["predictions"]["jepa"]
        t = take.info["trajectory"][-1]
        for x, label, v, col, show in [
            (left, "JEPA forecast", p, MINT, shown >= 3),
            (left + 258, "Actual shift", t, PAPER, shown >= 4),
        ]:
            title(d, x, 752, label, 21, MUTED)
            title(d, x, 791, f"{v:+.1f} mm" if show else "…", 31, col, True)
        if end:
            color = MINT if take.score["success"] else RED
            title(d, right, 752, "Worst letter error", 21, MUTED, anchor="rm")
            title(
                d,
                right,
                791,
                f"{take.score['mm']:.2f} mm",
                31,
                color,
                True,
                anchor="rm",
            )
        else:
            title(d, right, 752, "Simulated time", 21, MUTED, anchor="rm")
            title(d, right, 791, f"{step / 500:.2f} s", 28, PAPER, True, anchor="rm")
        d.rectangle((left, 822, right, 825), fill=LINE)
        d.rectangle(
            (left, 822, left + round(746 * step / take.ctrl_len), 825), fill=MINT
        )
    footer = (
        "The robot sees three frames. The fourth reveals the target after the prediction."
        if not end
        else "Each letter must land within 5 mm of its target."
    )
    if step < 1800:
        footer = "Predict where the orange guide will be in 240 ms. Center the letters there."
    title(d, 800, 864, footer, 25, PAPER, anchor="mm")
    return img


def movie(folder, out, preview=False):
    with ExitStack() as stack:
        if not preview:
            emit = stack.enter_context(video(out))
        for chapter, (idx, case) in enumerate(selected(), 1):
            with ExitStack() as scenes:
                takes = []
                tiles = []
                for j in (0, 1):
                    take = Take(folder / f"arm-{idx}-{j}.npz", 746, 470)
                    scenes.callback(take.close)
                    takes.append(take)
                    tiles.append(camera_tiles(folder / f"guide-{idx}-{j}.npz"))
                bg = base(chapter, case)
                n = max(len(t.steps) for t in takes)
                if preview:
                    frame(bg, takes, tiles, n - 1, 4, True).save(
                        out / f"preview{chapter}.jpg", quality=92
                    )
                    continue
                for shown, duration in [(1, 11), (2, 11), (3, INTRO - 22)]:
                    emit(frame(bg, takes, tiles, 0, shown, False), duration)
                for j in range(0, n - 1, RATE):
                    emit(frame(bg, takes, tiles, j, 4, False))
                last = frame(bg, takes, tiles, n - 1, 4, True)
                emit(last, HOLD)
                if chapter == 1:
                    last.save(out.with_suffix(".jpg"), quality=92)
                print("Episode", idx, "rendered", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE / "evidence")
    p.add_argument("--out", type=Path, default=HERE / "motion.mp4")
    p.add_argument("--preview", action="store_true")
    movie(**vars(p.parse_args()))
