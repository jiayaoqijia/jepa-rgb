"""Experimental goal-conditioned task and independent MuJoCo scoring."""

import itertools
import random

import mujoco as mj

import duel
from benchmark import evaluate, generate, scene

LETTERS = "JEPA"


def orders(train):
    # One parity per split. Each letter appears in each slot three times per split.
    for p in itertools.permutations(range(4)):
        odd = sum(x > y for i, x in enumerate(p) for y in p[i + 1 :]) % 2
        if odd == int(train):
            yield "".join(LETTERS[i] for i in p)


def cases(seed, repeats, train):
    words = list(orders(train)) * repeats
    if not words:
        raise ValueError("Repeats must be positive")
    rng = random.Random(seed)
    rows = generate.generate(rng.getrandbits(128), 0, len(words))["test"]
    result = []
    tasks = ["jepa"] if train else ["jepa", "jepa_perturbation"]
    for task in tasks:
        rng.shuffle(words)
        for word, row in zip(
            words, (r for r in rows if r["task"] == task), strict=True
        ):
            result.append(dict(scene=row, goal=word, camera_seed=rng.getrandbits(63)))
    rng.shuffle(result)
    evaluate.validate_splits([], [c["scene"] for c in result])
    return result


def photograph(case):
    """Render an independent reference image. No test-state pixels are copied."""
    row = dict(
        task="jepa", seed=case["camera_seed"], offsets={n: [0, 0] for n in LETTERS}
    )
    s = scene.Scene(row)
    try:
        for col, n in enumerate(case["goal"]):
            j = s.m.body(n).jntadr[0]
            adr = s.m.jnt_qposadr[j]
            s.d.qpos[adr : adr + 7] = [0.09 * col - 0.135, -0.075, 0.006, 1, 0, 0, 0]
        mj.mj_forward(s.m, s.d)
        return s.see(0)
    finally:
        if s.renderer is not None:
            s.renderer.close()


class GoalScene(scene.Scene):
    def score_word(self, word):
        """Reuse all upstream checks. Only the x target of each letter changes."""
        raw = super().score()
        error = max(
            abs(self.pose(n)[0] - (90 * i - 135 - 75j)) for i, n in enumerate(word)
        )
        ids = {self.m.body(n).id for n in LETTERS}
        touching = any(
            set(self.m.geom_bodyid[c.geom]) & ids
            and set(self.m.geom_bodyid[c.geom]) & self.robot_bodies
            for c in self.d.contact
        )
        success = bool(
            error < 5
            and raw["deg"] < 5
            and raw["stable"]
            and min(self.lift.values()) > 50
            and all(
                abs(self.d.body(n).xpos[2] * 1000 - 6) < 1
                and self.d.body(n).xmat[8] > 0.99
                for n in LETTERS
            )
            and (not self.shift or self.displaced == 2)
            and not self.d.warning.number.any()
            and not touching
            and min(self._tip_world(i)[2] for i in range(2)) > 0.12
        )
        if word == LETTERS:
            duel.require(
                success == raw["success"] and error == raw["mm"], "Score mismatch"
            )
        return dict(
            success=success,
            mm=float(error),
            degrees=raw["deg"],
            moves=self.displaced,
            steps=self.steps,
            frames=self.frames,
        )


def run(case, policy, observer=None):
    """Same 500 Hz loop, time and frame limits as benchmark.scene.run."""
    s = GoalScene(case["scene"], observer)
    try:
        commands = policy()
        reply = None
        while True:
            try:
                request = commands.send(reply)
            except StopIteration:
                return s.score_word(case["goal"])
            if type(request) is int and request in (0, 1, 2):
                if sum(s.frames) >= 100:
                    raise TimeoutError
                reply = s.see(request)
            else:
                s.step(request)
                reply = None
    except TimeoutError:
        return dict(success=False, error="timeout")
    finally:
        if s.renderer is not None:
            s.renderer.close()
