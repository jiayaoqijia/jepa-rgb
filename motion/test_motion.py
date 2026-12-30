"""Regression tests using the same packed controller as the Linux trials."""

import json
import unittest

import numpy as np
import playback
from .bench import HERE, DATA, agents, forecasts
from .build import make
from .demo import audit
from .report import build


class MotionTests(unittest.TestCase):
    def test_single_file(self):
        entry = (HERE / "entry.py").read_bytes()
        self.assertLess(len(entry), 2000)
        self.assertEqual(len(entry), 1951)
        for file, contents in make().items():
            self.assertEqual((HERE / file).read_bytes(), contents)
        weights = json.loads((HERE / "weights.json").read_bytes())
        self.assertEqual(sum(np.size(x) for x in weights.values()), 57)

    def test_logged_results(self):
        self.assertEqual(build(), json.loads((DATA / "summary.json").read_bytes()))

    def test_controller(self):
        folder = HERE / "evidence"
        self.assertEqual(
            audit(folder), json.loads((DATA / "physics.json").read_bytes())
        )
        policy = agents()[0]
        for path in folder.glob("guide-*.npz"):
            with self.subTest(path=path), np.load(path, allow_pickle=False) as f:
                history = f["guide"][:3].copy()
                self.assertIsNone(history.base)
                agent = policy(f["photo"].copy(), history)
                self.assertEqual(next(agent), 0)
                self.assertAlmostEqual(
                    agent.gi_frame.f_locals["N"], forecasts(history)["jepa"], places=10
                )

    def test_no_goal_replays(self):
        traces = sorted(
            p
            for p in (HERE.parent / "evidence").glob("*.npz")
            if p.stem != "repair_previous"
        )
        self.assertEqual(len(traces), 7)
        for path in traces:
            with self.subTest(path=path):
                playback.test(HERE / "entry.py", path)


if __name__ == "__main__":
    unittest.main()
