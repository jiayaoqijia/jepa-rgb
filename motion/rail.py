"""Four rendered RGB observations of an unactuated MuJoCo spring carriage.

A white reference board would leak the future target if left visible. A shutter
closes at 240 ms. The index at 480 ms registers the requested row on the table.
Only the scorer and the self-supervised training recorder see the last frame.
"""

import random

import mujoco as mj
import numpy as np

# One pixel per mm. The two outer lamps are independently moving distractors.
XML = """<mujoco>
  <option timestep=".002" gravity="0 0 0"/>
  <visual><global offwidth="320" offheight="240"/>
    <quality offsamples="4"/><headlight active="0"/></visual>
  <asset>
    <material name="rail" rgba=".12 .12 .12 1" emission="1"/>
    <material name="index" rgba="1 .48 .16 1" emission="1"/>
    <material name="other1" rgba=".25 1 .63 1" emission="1"/>
    <material name="other2" rgba=".4 .3 1 1" emission="1"/>
  </asset>
  <worldbody>
    <camera name="guide" pos="0 0 .4" projection="orthographic" fovy=".24"/>
    <geom type="box" pos="0 0 -.02" size=".16 .002 .001" material="rail"/>
    <geom type="box" pos="0 .073 -.02" size=".16 .002 .001" material="rail"/>
    <geom type="box" pos="0 -.073 -.02" size=".16 .002 .001" material="rail"/>
    <body name="guide">
      <joint type="slide" axis="1 0 0" stiffness="64" damping="1.5" limited="true" range="-.02 .02" solreflimit=".005 1.5" />
      <geom type="box" size=".014 .015 .003" mass="1" euler="0 0 13" material="index"/>
    </body>
    <body mocap="true" pos="0 .073 0"><geom type="box" size=".014 .015 .003" euler="0 0 13" material="other1"/></body>
    <body mocap="true" pos="0 -.073 0"><geom type="box" size=".014 .015 .003" euler="0 0 13" material="other2"/></body>
  </worldbody>
</mujoco>"""


def moments(frames):
    # Area times displacement. Constants are folded into the exported encoder.
    return (frames.sum(1).transpose(0, 2, 1) @ (np.arange(320) - 159.5)) / 200000


class Rail:
    def __init__(self):
        self.m = mj.MjModel.from_xml_string(XML)
        self.d = mj.MjData(self.m)
        self.renderer = mj.Renderer(self.m, height=240, width=320)
        # Evaluate the 120 ms state transition on a basis to prepare paired
        # initial conditions only. No transition matrix is sent to a learner.
        self.step_matrix = np.stack([self.advance(*x) for x in np.eye(3)], axis=1)
        self.history = np.stack(
            [np.linalg.matrix_power(self.step_matrix, i)[0] for i in (-2, -1, 0)]
        )
        self.inverse = np.linalg.inv(self.history)
        tick = np.stack([self.advance(*x, ticks=1) for x in np.eye(3)], axis=1)
        self.past = np.stack(
            [np.linalg.matrix_power(tick, i)[0] for i in range(-120, 1)]
        )

    def close(self):
        self.renderer.close()

    def advance(self, x, v, b, ticks=60):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[0] = x / 1000
        self.d.qvel[0] = v / 1000
        self.m.qpos_spring[0] = b / 1000
        mj.mj_step(self.m, self.d, nstep=ticks)
        return [self.d.qpos[0] * 1000, self.d.qvel[0] * 1000, b]

    def image(self, extras):
        self.d.mocap_pos[:, 0] = np.array(extras) / 1000
        mj.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="guide")
        return self.renderer.render()

    def calibrate(self):
        return np.stack([self.stationary(x) for x in (-15, 15)])

    def stationary(self, x):
        self.d.qpos[0] = x / 1000
        return self.image([0, 0])

    def clip(self, state, seed):
        x, v, b = np.linalg.solve(self.step_matrix @ self.step_matrix, state)
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[0] = x / 1000
        self.d.qvel[0] = v / 1000
        self.m.qpos_spring[0] = b / 1000
        rng = random.Random(seed)
        frames = []
        coords = []
        contact = False
        for ticks in (0, 60, 60, 120):
            if ticks == 120:
                for _ in range(ticks):
                    mj.mj_step(self.m, self.d)
                    contact |= bool(self.d.nefc)
            else:
                mj.mj_step(self.m, self.d, nstep=ticks)
            coords.append(float(1000 * self.d.qpos[0]))
            frames.append(self.image([rng.uniform(-95, 95), rng.uniform(-95, 95)]))
        if abs(coords[2] - state[0]) > 1e-6 or max(map(abs, coords)) > 133:
            raise ValueError(coords)
        return np.stack(frames), coords, contact

    def twins(self, kind, seed):
        # Sample from the visible past only. No filtering on policy outcomes.
        rng = random.Random(seed)
        while True:
            x = rng.uniform(-5, 5)
            if kind == "velocity":
                v = rng.uniform(85, 129)
                states = [(x, s * v, x) for s in (-1, 1)]
            elif kind == "preload":
                prev = x + rng.uniform(-5, 5)
                bias = rng.uniform(8, 19)
                a, d, k = self.history[1]
                states = [
                    (x, (prev - a * x - k * b) / d, b) for b in (x - bias, x + bias)
                ]
            elif kind == "impact":
                # Near an end stop, an outward run and an inward return.
                sign = rng.choice([-1, 1])
                x = sign * rng.uniform(10, 17)
                states = [
                    (x, sign * rng.uniform(120, 210), sign * rng.uniform(4, 18)),
                    (x, -sign * rng.uniform(50, 135), -sign * rng.uniform(5, 15)),
                ]
            else:
                raise ValueError(kind)
            if all(np.abs(self.past @ state).max() < 19.8 for state in states):
                break
        rng.shuffle(states)
        clips = [self.clip(state, seed) for state in states]
        first = 1 if kind == "preload" else 2
        np.testing.assert_array_equal(clips[0][0][first:3], clips[1][0][first:3])
        return clips
