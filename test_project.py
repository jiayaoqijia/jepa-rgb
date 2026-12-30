"""Fast checks for reproducibility and the policy interface."""

import ast
import json
import unittest
import numpy as np
import build
import duel
import early
import playback

ROOT = duel.ROOT


class ProjectTests(unittest.TestCase):
    def test_standalone_and_native(self):
        for root, alphabet, expected in [
            (ROOT, build.MAPPING, (1593, 1837)),
            (early.STUDY, build.TRIAL_MAPPING, (1596, 1836)),
        ]:
            files = build.build(root, alphabet)
            self.assertEqual(
                tuple(len(files[k]) for k in ("entry.py", "main.py")), expected
            )
            for file, code in files.items():
                self.assertEqual(code, (root / file).read_bytes())
            self.assertEqual(duel.unpack.unpack(files["main.py"]), files["compact.py"])
        self.assertEqual(
            duel.unpack_entry((ROOT / "entry.py").read_bytes()),
            (ROOT / "compact.py").read_bytes(),
        )
        with self.assertRaises(ValueError):
            duel.unpack_entry((ROOT / "entry.py").read_bytes() + b"\npass")

    def test_policy_interface(self):
        tree = ast.parse((ROOT / "compact.py").read_bytes())
        self.assertEqual(
            [type(n) for n in tree.body], [ast.ImportFrom, ast.FunctionDef]
        )
        self.assertEqual(tree.body[0].module, "numpy")
        self.assertEqual(tree.body[1].name, "policy")
        self.assertEqual(ast.unparse(tree.body[1].args), "")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(
                    node.id,
                    {
                        "open",
                        "exec",
                        "eval",
                        "__import__",
                        "globals",
                        "locals",
                        "getattr",
                    },
                )
            if isinstance(node, ast.Attribute):
                self.assertFalse(node.attr.startswith("__"))
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.assertIs(node, tree.body[0])
        duel.init()
        agent = duel.policies["entry"]()
        self.assertEqual(next(agent), 0)
        with self.assertRaises(StopIteration):
            agent.send(np.full((240, 320, 3), 128, dtype=np.uint8))

    def test_draw_and_history(self):
        with early.use_earlier() as root:
            _, old = duel.verify(root / "results/match")
        _, new = duel.verify(ROOT / "results/match")
        self.assertEqual((len(old), len(new)), (7000, 2100))
        duel.evaluate.validate_splits(
            [r["scene"] for r in old], [r["scene"] for r in new]
        )
        reg = json.loads((ROOT / "regressions.json").read_bytes())
        self.assertEqual(reg[1], old[75]["scene"])
        self.assertEqual(reg[0]["seed"], 4762469525182649334)

    def test_sensor_only_playback(self):
        current = playback.verify(ROOT / "evidence")
        linux = json.loads((ROOT / "results/playback.json").read_bytes())
        for key, metrics in current.items():
            self.assertEqual(metrics["steps"], linux[key]["steps"])
            self.assertEqual(metrics["frames"], linux[key]["frames"])
            self.assertEqual(linux[key]["max_error"], 0)
            if metrics["max_error"] == 0:
                self.assertEqual(metrics["sha256"], linux[key]["sha256"])
        playback.verify(early.STUDY / "evidence", early.STUDY)

    def test_known_failures(self):
        old = json.loads((early.STUDY / "results/regression.json").read_bytes())[
            "results"
        ]
        new = json.loads((ROOT / "results/regression.json").read_bytes())["results"]
        self.assertTrue(all(r["entry"]["success"] for r in new))
        self.assertFalse(old[0]["previous"]["success"])
        self.assertTrue(new[0]["entry"]["success"])
        self.assertEqual(new[1]["entry"]["shifts"], 2)
        self.assertEqual(len(new), 30)
        self.assertEqual(len(old), 29)


if __name__ == "__main__":
    unittest.main(verbosity=2)
