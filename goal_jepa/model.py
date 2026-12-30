"""NumPy deployment of a shared slot encoder, latent forward model and inverse head."""

from pathlib import Path
import numpy as np

from .camera import patches

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights.npz"
NOOP = 4


def actions(letter):
    """Index [candidate column, observed column] gives the local operation."""
    return np.where(np.eye(4, dtype=bool), letter, NOOP)


class Model:
    def __init__(self, file=WEIGHTS):
        with np.load(file, allow_pickle=False) as archive:
            self.params = dict(archive)
        for name, width, dim in (("enc", 75, 4), ("fwd", 9, 4), ("inv", 8, 5)):
            for key, shape in zip(
                ("0.weight", "0.bias", "2.weight", "2.bias"),
                ((24, width), (24,), (dim, 24), (dim,)),
                strict=True,
            ):
                a = self.params[name + "." + key]
                if (
                    a.dtype != np.float32
                    or a.shape != shape
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid {name}.{key}")

    def mlp(self, name, x):
        w = self.params
        h = np.tanh(x @ w[name + ".0.weight"].T + w[name + ".0.bias"])
        return h @ w[name + ".2.weight"].T + w[name + ".2.bias"]

    def encode(self, x):
        return self.mlp("enc", x)

    def predict(self, z, op):
        code = np.eye(5, dtype=np.float32)[op]
        context = np.broadcast_to(z, (*code.shape[:-1], 4))
        return self.mlp("fwd", np.concatenate([context, code], axis=-1))

    def costs(self, z, goal, letter):
        # Compare the predicted *whole row*, including the three unchanged slots.
        future = self.predict(z, actions(letter))
        return np.square(future - goal).sum(axis=(-2, -1))

    def direct(self, z, goal, letter):
        logits = self.mlp("inv", np.concatenate([z, goal - z], axis=-1))
        # For the requested letter, compare the log odds of moving vs doing nothing.
        return int((logits[:, letter] - logits[:, NOOP]).argmax())

    def planner(self, image, method="forward"):
        """Return only a function of the head camera and the requested letter."""
        target = self.encode(patches(image))
        if method not in ("forward", "direct"):
            raise ValueError(method)

        def decide(head, letter):
            z = self.encode(patches(head))
            if method == "direct":
                return self.direct(z, target, letter)
            return int(self.costs(z, target, letter).argmin())

        return decide


def policy(goal_image, file=WEIGHTS, method="forward"):
    """Goal RGB frame in, camera requests and actuator targets out."""
    import controller

    return controller.policy(Model(file).planner(goal_image, method))
