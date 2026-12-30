"""Small invariants that do not require a GPU, renderer or PyTorch."""

import itertools
import json
import unittest

import numpy as np

from . import adaptive
from .camera import patches
from .evaluate import RESULTS, load
from .model import HERE, Model, actions
from .sim import LETTERS, orders


class GoalTests(unittest.TestCase):
    def test_no_missing_or_seen_orders(self):
        train, test = (set(orders(t)) for t in (True, False))
        self.assertFalse(train & test)
        self.assertEqual(
            train | test, {"".join(p) for p in itertools.permutations(LETTERS)}
        )
        for words in (train, test):
            for pos, letter in itertools.product(range(4), LETTERS):
                self.assertEqual(sum(word[pos] == letter for word in words), 3)

    def test_shared_crops(self):
        frame = np.full((240, 320, 3), 100, dtype=np.uint8)
        frame[192:232, 120:160, 1] = 150
        view = patches(frame)
        self.assertEqual(view.shape, (4, 75))
        np.testing.assert_array_equal(view[[0, 2, 3]], 0)
        np.testing.assert_array_equal(view[1].reshape(-1, 3)[:, 1], 0.5)
        with self.assertRaises(ValueError):
            patches(frame[:, :, 0])

    def test_goal_image_changes_choice(self):
        model = Model()
        root = HERE / "evidence"
        with np.load(root / "trial-1.npz", allow_pickle=False) as tape:
            same_head = tape["rgb"][0]
        for i in (1, 7):
            goal = np.load(root / f"goal-{i}.npy", allow_pickle=False)
            choose = model.planner(goal)
            result = [choose(same_head, i) for i in range(4)]
            self.assertEqual(
                result, [load(RESULTS)[i]["goal"].index(c) for c in LETTERS]
            )

    def test_one_slot_changes(self):
        for letter in range(4):
            a = actions(letter)
            np.testing.assert_array_equal(np.diag(a), letter)
            np.testing.assert_array_equal(a[~np.eye(4, dtype=bool)], 4)

    def test_direct_recovery_regression(self):
        # Trial zero, fifth pick. The first direct rule sent A to P's column.
        with np.load(RESULTS / "rollouts.npz", allow_pickle=False) as d:
            self.assertEqual((d["episode"][4], d["letter"][4]), (0, 3))
            net = Model()
            z, g = net.encode(d["x"][4]), net.encode(d["goal"][0])
        self.assertEqual(net.direct(z, g, 3), 2)
        self.assertEqual(adaptive.direct_slot(net, z, g, 3), 3)
        self.assertEqual(int(net.costs(z, g, 3).argmin()), 3)

    def test_recorded_physics_counts(self):
        evidence = HERE / "evidence"
        log = json.loads((RESULTS / "physics.json").read_text())
        self.assertEqual(set(log), {"1", "7"})
        for i, metrics in log.items():
            with np.load(evidence / f"trial-{i}.npz", allow_pickle=False) as d:
                self.assertEqual(
                    metrics,
                    {
                        "score_match": True,
                        "goal_match": True,
                        "frames": len(d["rgb"]),
                        "steps": len(d["ctrl"]),
                        "poses": len(d["state"]),
                    },
                )


if __name__ == "__main__":
    unittest.main()
