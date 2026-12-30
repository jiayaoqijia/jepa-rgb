"""Render sampled MuJoCo poses and display the original camera arrays.

All trajectories come from the Linux NPZ records. This script never runs a
controller. Studio's view is only for presentation.
"""

import argparse
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from functools import lru_cache
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFont, ImageDraw

from duel import ROOT
from benchmark import scene, studio

FPS = 25
SIZE = (1600, 900)
BG = "#101720"
PANEL = "#1b2632"
WHITE = "#f2f6fa"
GRAY = "#afbfcd"
ACCENT = "#73e5c4"
WARM = "#ff9c77"
TITLE = {
    "jepa": "Arrange the letters",
    "jepa_perturbation": "Recover after two relocations",
    "cube_turn": "Turn one face by 90°",
    "marker_insertion": "Place both markers upright",
    "airpods_insertion": "Seat the earbud and close the lid",
}
CAMERAS = ["HEAD", "LEFT WRIST", "RIGHT WRIST"]


@lru_cache(None)
def font(size, mono):
    choices = (
        [("/System/Library/Fonts/Menlo.ttc", 0), ("DejaVuSansMono.ttf", 0)]
        if mono
        else [("/System/Library/Fonts/Avenir Next.ttc", 2), ("DejaVuSans-Bold.ttf", 0)]
    )
    for file, index in choices:
        try:
            return ImageFont.truetype(file, size, index=index)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, x, y, value, size=19, color=WHITE, mono=True, anchor="lm"):
    d.text((x, y), value, font=font(size, mono), fill=color, anchor=anchor)


def metric(task, s):
    if task.startswith("jepa"):
        return f"Worst letter error    {s['mm']:.2f} mm    /    {s['deg']:.2f}°"
    if task == "cube_turn":
        return f"Face turn    {s['turn']:.2f}°     /     Both arms engaged"
    if task == "marker_insertion":
        return f"Marker heights    {s['red_z']:.2f} mm    /    {s['black_z']:.2f} mm"
    return f"Seat offset    {np.hypot(s['x'], s['y']):.3f} mm     /     Lid angle    {abs(s['lid']):.2f}°"


class Take:
    def __init__(self, file, width, height):
        with np.load(file, allow_pickle=False) as data:
            self.info = json.loads(str(data["meta"]))
            self.ctrl_len = len(data["ctrl"])
            self.steps = data["step"]
            self.state = data["state"]
            self.frames = data["rgb"]
            self.views = data["view"]
            self.requests = data["request"]
        self.row = self.info["row"]
        self.task = self.row["task"]
        self.score = self.info["score"]
        self.sim = scene.Scene(self.row)
        self.view = studio.Studio(self.task, self.sim.m, width, height, supersample=1)
        self.view.m.light_castshadow[:] = np.arange(self.view.m.nlight) % 2 == 0
        if self.task == "airpods_insertion":
            self.view.cam.distance = 0.29
            self.view.cam.elevation = -31
        if self.task == "cube_turn":
            self.view.cam.distance = 0.40
        if self.task == "marker_insertion":
            self.view.cam.distance = 0.68

    def at(self, i):
        i = min(i, len(self.steps) - 1)
        pose = self.state[i]
        d = self.sim.d
        q = d.qpos.size
        m = d.mocap_pos.size
        d.qpos[:] = pose[:q]
        d.mocap_pos[:] = pose[q : q + m].reshape(-1, 3)
        d.mocap_quat[:] = pose[q + m :].reshape(-1, 4)
        return Image.fromarray(self.view.render(d)), int(self.steps[i])

    def close(self):
        self.view.close()


@contextmanager
def video(file):
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(file),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:

        def output(image, count=1):
            raw = image.tobytes()
            for _ in range(count):
                ff.stdin.write(raw)

        try:
            yield output
        finally:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("Video encoding failed")


def panel(take, number, i, rate):
    main, step = take.at(i)
    end = step == take.ctrl_len
    img = Image.new("RGB", SIZE, BG)
    img.paste(main, (0, 81))
    d = ImageDraw.Draw(img)
    text(d, 27, 42, f"0{number} / 05", 22, ACCENT)
    text(d, 166, 42, TITLE[take.task], 36, WHITE, False)
    text(d, 1200, 42, "MuJoCo simulation", 21, GRAY, True, "rm")
    text(d, 1255, 42, "RGB INPUT", 20, ACCENT)
    visible = np.flatnonzero(take.requests <= step)
    text(d, 1576, 42, f"{len(visible):02d} frames", 18, WHITE, True, "rm")
    for k, label in enumerate(CAMERAS):
        x, y = 1256, 92 + 262 * k
        d.rectangle((x, y, x + 319, y + 239), fill=PANEL)
        frames = [j for j in visible if take.views[j] == k]
        if frames:
            j = frames[-1]
            img.paste(Image.fromarray(take.frames[j]), (x, y))
            stamp = f"{take.requests[j] / 500:.2f} s"
        else:
            text(d, x + 160, y + 120, "No request", 18, GRAY, True, "mm")
            stamp = ""
        d.rectangle((x, y - 22, x + 319, y - 1), fill=BG)
        text(d, x + 6, y - 11, label, 16)
        text(d, x + 314, y - 11, stamp, 16, ACCENT, True, "rm")
    d.rectangle((0, 856, round(1600 * step / take.ctrl_len), 859), fill=ACCENT)
    if end:
        passed = take.score["success"]
        text(d, 26, 880, "PASS" if passed else "MISS", 23, ACCENT if passed else WARM)
        text(d, 131, 880, metric(take.task, take.score), 22, WHITE, False)
        text(
            d, 1574, 880, f"Simulated time    {step / 500:.3f} s", 19, GRAY, True, "rm"
        )
    else:
        text(d, 26, 880, "1,593 B    /    RGB only", 19, WHITE)
        text(
            d,
            412,
            880,
            f"Shifted #{take.info['index']}    /    Seed {take.row['seed']}",
            18,
            GRAY,
        )
        text(
            d,
            1574,
            880,
            f"{step / 500:05.2f} s    /    {rate}× playback",
            19,
            WHITE,
            True,
            "rm",
        )
    return img


def indices(length, rate):
    return sorted(set(range(0, length, rate)) | {length - 1})


def showcase(out, preview):
    chapters = []
    frame = 0
    with video(out / "five-tasks.mp4") as emit:
        for num, task in enumerate(TITLE, 1):
            take = Take(ROOT / "evidence" / f"{task}.npz", 1232, 774)
            rate = 3 if task.startswith("jepa") else 2
            chapter = dict(
                task=task,
                index=take.info["index"],
                seed=take.row["seed"],
                start=frame / FPS,
                rate=rate,
            )
            try:
                shots = indices(len(take.steps), rate)
                if preview:
                    shots = shots[:: max(1, len(shots) // 3)] + [shots[-1]]
                for i in shots:
                    image = panel(take, num, i, rate)
                    count = 36 if i == shots[-1] else 1
                    if preview or i == shots[-1]:
                        image.save(out / f"{task}-{'end' if i == shots[-1] else i}.png")
                    emit(image, count)
                    frame += count
                chapters.append(dict(**chapter, stop=frame / FPS))
                print(task, frame, flush=True)
            finally:
                take.close()
    (out / "chapters.json").write_text(json.dumps(chapters, indent=2) + "\n")


def comparison(out, preview):
    first = ROOT / "evidence"
    studies = ROOT / "studies/two_scans/evidence"
    clips = [
        (
            4552,
            "Placing A before P",
            "1,996 B    /    Original order",
            first / "repair_previous.npz",
            first / "repair_entry.npz",
        ),
        (
            75,
            "Catching a late move",
            "1,596 B    /    Two scans",
            studies / "late_entry.npz",
            first / "late_entry.npz",
        ),
    ]
    with video(out / "recovery.mp4") as emit:
        for index, title, old, left, right in clips:
            takes = [Take(f, 792, 609) for f in (left, right)]
            if takes[0].row != takes[1].row:
                raise ValueError("Different layouts")
            try:
                shots = indices(max(len(t.steps) for t in takes), 3)
                if preview:
                    shots = shots[:: max(1, len(shots) // 3)] + [shots[-1]]
                for i in shots:
                    img = Image.new("RGB", SIZE, BG)
                    d = ImageDraw.Draw(img)
                    text(d, 28, 50, f"#{index}", 25, ACCENT)
                    text(d, 170, 50, title, 39, WHITE, False)
                    text(
                        d,
                        1570,
                        50,
                        "MuJoCo simulation    /    3× playback",
                        20,
                        GRAY,
                        True,
                        "rm",
                    )
                    for k, t in enumerate(takes):
                        x = k * 808
                        text(
                            d, x + 29, 112, [old, "1,593 B    /    Three scans"][k], 23
                        )
                        pic, step = t.at(i)
                        img.paste(pic, (x, 146))
                        finished = step == t.ctrl_len
                        color = (
                            (ACCENT if t.score["success"] else WARM)
                            if finished
                            else GRAY
                        )
                        d.rectangle(
                            (x, 756, x + round(792 * step / t.ctrl_len), 759),
                            fill=color,
                        )
                        if finished:
                            text(
                                d,
                                x + 28,
                                805,
                                "PASS" if t.score["success"] else "MISS",
                                24,
                                color,
                            )
                            text(
                                d,
                                x + 140,
                                805,
                                f"Worst error    {t.score['mm']:.2f} mm    /    {t.score['deg']:.2f}°",
                                23,
                                WHITE,
                                False,
                            )
                        else:
                            text(
                                d,
                                x + 28,
                                805,
                                f"{step / 500:05.2f} s    /    {sum(t.requests <= step)} RGB frames",
                                21,
                                WHITE,
                            )
                    text(
                        d,
                        28,
                        867,
                        "Same start    /    The arms trigger the two relocations",
                        19,
                        GRAY,
                    )
                    text(
                        d,
                        1572,
                        867,
                        f"Seed {takes[0].row['seed']}",
                        18,
                        GRAY,
                        True,
                        "rm",
                    )
                    if preview or i == shots[-1]:
                        img.save(
                            out / f"trial-{index}-{'end' if i == shots[-1] else i}.png"
                        )
                    emit(img, 50 if i == shots[-1] else 1)
                print(index, "done", flush=True)
            finally:
                for t in takes:
                    t.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/videos")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    showcase(args.out, args.preview)
    comparison(args.out, args.preview)
