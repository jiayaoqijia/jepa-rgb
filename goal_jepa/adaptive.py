"""Follow-up controllers. No simulation state, letters in the goal, or scores."""

import numpy as np

import controller
from .camera import patches
from .model import Model, WEIGHTS, actions

TOLERANCE = 0.01
VARIANTS = ("full", "adaptive", "softmax")


def direct_slot(model, z, target, letter):
    """Normalize against every possible operation at a slot, including no-op."""
    logits = model.mlp("inv", np.concatenate([z, target - z], axis=-1))
    scores = logits[:, letter] - np.logaddexp.reduce(logits, axis=-1)
    return int(scores.argmax())


class Monitor:
    def __init__(self, image, method="adaptive", file=WEIGHTS):
        if method not in VARIANTS:
            raise ValueError(method)
        self.method = method
        self.model = Model(file)
        self.target = self.model.encode(patches(image))
        self.pending = None
        self.history = []

    def choose(self, head, letter):
        z = self.model.encode(patches(head))
        if self.method == "softmax":
            col = direct_slot(self.model, z, self.target, letter)
        else:
            col = int(self.model.costs(z, self.target, letter).argmin())
        self.pending = (letter, col, self.model.predict(z, actions(letter)[col]))
        return col

    def policy(self):
        arm = controller.policy(self.choose)
        reply = None
        while True:
            try:
                request = arm.send(reply)
            except StopIteration:
                return
            reply = yield request
            # After a wrist view and placement, the first head frame shows
            # the outcome. Neither the timestep nor the pass index is needed.
            if type(request) is int and request == 0 and self.pending is not None:
                letter, col, forecast = self.pending
                self.pending = None
                observed = self.model.encode(patches(reply))
                surprise = float(np.square(observed - forecast).mean())
                residual = float(np.square(observed - self.target).mean())
                self.history.append([letter, col, surprise, residual])
                if self.method == "adaptive" and max(surprise, residual) < TOLERANCE:
                    return
