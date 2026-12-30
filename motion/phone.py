"""Reframe the audited 25 fps movie for a phone, retaining every simulation frame."""

import argparse
from pathlib import Path
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw
import numpy as np

from .bench import DATA, HERE
from .demo import selected
from .movie import INK, MINT, MUTED, PAPER, LINE, ORANGE, TILE, INTRO, HOLD, RATE, title
from .report import build, read_logs

SIZE = (900, 1600)
CARD = 80


def header():
    page = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(page)
    title(d, 36, 56, "RGB JEPA   /   1,951 BYTES", 25, MINT, mono=True)
    title(d, 864, 56, "MuJoCo simulation", 26, MUTED, anchor="rm")
    return page, d


def panel(source, chapter, case, targets, i, length):
    page, d = header()
    heading = (
        ("Same last two frames.", "Targets 39 mm apart.")
        if chapter == 1
        else ("The guide hits a stop.", "Where will it rebound?")
    )
    for k, text in enumerate(heading):
        title(d, 33, 129 + 67 * k, text, 60, PAPER if k == 0 else MINT, True)
    end = i >= length - HOLD
    for j, row in enumerate(targets):
        y = 255 + 609 * j
        left = 28 + 798 * j
        title(d, 36, y + 23, "RUN " + "AB"[j], 27, PAPER, True)
        title(d, 36, y + 82, case["goal"], 28, ORANGE, True)
        for k, label in enumerate(["−240 ms", "−120 ms", "0 ms", "+240 ms"]):
            x = 154 + 175 * k + (24 if k == 3 else 0)
            title(
                d,
                x + 80,
                y + 23,
                label,
                24,
                MINT if k == 3 else MUTED,
                mono=True,
                anchor="mm",
            )
            start = left + 78 + 165 * k + (17 if k == 3 else 0)
            page.paste(source.crop((start, 159, start + 156, 241)), (x + 2, y + 45))
        # A fixed crop omits the unused table margin above and below the arms.
        scene = source.crop((left, 302, left + 746, 669)).resize(
            (828, 407), Image.Resampling.LANCZOS
        )
        page.paste(scene, (36, y + 138))
        forecast = f"{row['forecast']['jepa']:+.1f}" if i >= 22 else "…"
        actual = f"{row['trajectory'][-1]:+.1f}" if i >= INTRO else "…"
        title(d, 36, y + 577, "Forecast  " + forecast + " mm", 30, MINT, True)
        title(
            d, 864, y + 577, "Target  " + actual + " mm", 30, PAPER, True, anchor="rm"
        )
        d.line((36, y + 601, 864, y + 601), fill=LINE, width=2)
    note = (
        "Predict frame four from three RGB frames."
        if chapter == 1
        else "A hand moves a letter twice in each run."
    )
    if end:
        worst = max(t["score"]["jepa"]["mm"] for t in targets)
        note = f"Worst letter error   {worst:.2f} mm   /   5 mm limit"
    title(d, 450, 1508, note, 33, MINT if end else PAPER, True, anchor="mm")
    title(
        d,
        450,
        1560,
        f"0{chapter} / 02     •     3× playback     •     240 ms forecast",
        23,
        MUTED,
        mono=True,
        anchor="mm",
    )
    return page


def scorecard(report):
    page, d = header()
    title(d, 35, 175, "144 fresh trials", 77, PAPER, True)
    title(d, 38, 262, "72 pairs   /   Same arm controller", 40, MUTED)
    scores = report["dynamic"]["all"]
    for i, (key, name) in enumerate(
        [
            ("jepa", "Learned JEPA"),
            ("clipped", "RGB + clipped linear fit"),
            ("linear", "RGB + linear fit"),
            ("latest", "RGB + last position"),
            ("constant", "RGB + constant velocity"),
            ("rgb", "Static RGB matcher"),
        ]
    ):
        y = 403 + 148 * i
        color = MINT if i == 0 else PAPER
        s = scores[key]
        title(d, 36, y, name, 39, color, True)
        title(d, 864, y, f"{s['passed']} / {s['runs']}", 39, color, True, anchor="rm")
        d.rounded_rectangle((36, y + 48, 864, y + 68), radius=7, fill=TILE)
        if s["passed"]:
            d.rounded_rectangle(
                (36, y + 48, 36 + round(828 * s["passed"] / s["runs"]), y + 68),
                radius=7,
                fill=MINT if i == 0 else MUTED,
            )
    title(d, 36, 1340, "Velocity   /   Spring preload   /   Impact", 34, MINT, True)
    title(d, 36, 1415, "The model predicts the guide’s motion.", 35)
    title(d, 36, 1464, "Handwritten code moves the arms.", 35)
    title(d, 36, 1542, "github.com/jiayaoqijia/jepa-rgb", 29, MUTED, mono=True)
    return page


def render(source, out):
    logs = read_logs(DATA)
    summary = build()
    frames = ff.read_frames(str(source))
    meta = next(frames)
    if meta["size"] != (1600, 900) or meta["fps"] != 25:
        raise ValueError("Unexpected input video")
    writer = ff.write_frames(
        str(out),
        SIZE,
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "17", "-preset", "fast", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for chapter, (idx, c) in enumerate(selected(), 1):
            n = 0
            for j in (0, 1):
                with np.load(
                    HERE / "evidence" / f"arm-{idx}-{j}.npz", allow_pickle=False
                ) as r:
                    n = max(n, len(r["step"]))
            length = INTRO + len(range(0, n - 1, RATE)) + HOLD
            for i in range(length):
                frame = Image.frombytes("RGB", meta["size"], next(frames))
                writer.send(
                    panel(frame, chapter, c, logs[idx][1]["twins"], i, length).tobytes()
                )
        if next(frames, None) is not None:
            raise ValueError("Unexpected trailing frames")
        card = scorecard(summary).tobytes()
        for _ in range(CARD):
            writer.send(card)
    finally:
        frames.close()
        writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE / "motion.mp4")
    p.add_argument("--out", type=Path, default=HERE / "phone.mp4")
    render(**vars(p.parse_args()))
