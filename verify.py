"""Check archive integrity, metrics, camera playback and movie duration."""

import hashlib
import json
import numpy as np
import subprocess
import sys
import imageio_ffmpeg
import capture
import early
from duel import ROOT, require


def check_files():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), "Unsafe checksum path")
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == want, f"Corrupt {name}"
        )


def check_physics_log(base):
    log = json.loads((base / "results/physics.json").read_bytes())
    require(len(log) == 8, "Incomplete physics replay log")
    for name, row in log.items():
        with np.load(base / "evidence" / (name + ".npz"), allow_pickle=False) as f:
            require(
                row
                == dict(
                    steps=len(f["ctrl"]),
                    frames=len(f["rgb"]),
                    poses=len(f["state"]),
                    score_match=True,
                ),
                f"Bad replay totals for {name}",
            )


def main():
    check_files()
    check_physics_log(ROOT)
    check_physics_log(early.STUDY)
    for command in (
        ["test_project.py"],
        ["stats.py", "--check"],
        ["-m", "unittest", "goal_jepa.test_goal"],
        ["-m", "goal_jepa.report", "--check"],
        ["-m", "unittest", "motion.test_motion"],
    ):
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
    with early.use_earlier() as directory:
        capture.check(directory / "results/match", directory / "evidence")
    capture.check(ROOT / "results/match", ROOT / "evidence")
    for name, count in [("recovery", 652), ("five-tasks", 1121)]:
        file = ROOT / "media" / f"{name}.mp4"
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(file))
        require(frames == count and abs(seconds - count / 25) < 0.02, "Movie duration")
        print(name, frames, "frames", seconds, "seconds")
    movie = ROOT / "goal_jepa/goal-jepa.mp4"
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
    require(frames == 723 and abs(seconds - frames / 25) < 0.02, "Goal movie duration")
    for name, count in [("motion", 607), ("phone", 687)]:
        movie = ROOT / "motion" / f"{name}.mp4"
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
        require(
            frames == count and abs(seconds - frames / 25) < 0.02, name + " duration"
        )
    print("Verified release studies, goal and motion experiments and all five movies.")


if __name__ == "__main__":
    main()
