"""Two small joint embedding predictors trained solely from observed transitions."""

from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


def fit_letters():
    # A shared 3 -> 2 visual encoder per slot and an additive action predictor.
    # The only operation label is the macro sent to the robot, never its outcome.
    with np.load(
        HERE.parent / "goal_jepa/training/transitions.npz", allow_pickle=False
    ) as d:
        x, y = [
            torch.tensor(d[k], dtype=torch.double).reshape(-1, 4, 25, 3).mean(2)
            for k in ("x", "y")
        ]
        op = torch.zeros((len(x), 4, 4), dtype=torch.double)
        op[torch.arange(len(x)), d["slot"], d["letter"]] = 1
    E = torch.nn.Parameter(torch.randn(3, 2, dtype=torch.double))
    A = torch.nn.Parameter(torch.randn(4, 2, dtype=torch.double))
    opt = torch.optim.Adam([E, A], lr=0.045)
    for _ in range(1800):
        z = x @ E
        future = y @ E
        pred = z + op @ A
        # Whiten both coordinates to prevent a constant encoding.
        joint = torch.cat((z, future)).reshape(-1, 2)
        whitening = (joint.T.cov() - torch.eye(2)).square().sum()
        loss = F.mse_loss(pred, future) + whitening
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("letters", float(loss.detach()), "latent std", joint.detach().std(0).tolist())
    return (E.detach().numpy() * 20).round().astype(int), (
        A.detach().numpy() * 20
    ).round().astype(int)


def fit_motion(dim):
    # An RGB spatial moment is available on each of three consecutive frames.
    # A shared color projection must select a predictable subspace, ignoring
    # the two independently moving lamps. Target-side gradients are enabled.
    with np.load(HERE / "guide-train.npz", allow_pickle=False) as data:
        x = torch.tensor(data["inputs"], dtype=torch.double)
        calibration = data["calibration"]
    W = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0], dtype=torch.double))
    # The physical task is invariant under horizontal reflection. Tie weights
    # between mirrored hidden units. Jointly update the RGB encoder and rollout.
    torch.manual_seed(84)
    A = torch.nn.Parameter(torch.randn(3, dim, dtype=torch.double) * 0.5)
    b = torch.nn.Parameter(torch.randn(dim, dtype=torch.double))
    c = torch.nn.Parameter(torch.randn(dim, dtype=torch.double) * 0.4)
    opt = torch.optim.Adam([W, A, b, c], lr=0.035)
    for step in range(5200):
        if step in [3200, 4600]:
            opt.param_groups[0]["lr"] *= 0.25
        z = x @ W
        z = z / z.std()
        h = z[:, :3] @ A
        loss = ((torch.tanh(h + b) + torch.tanh(h - b)) @ c - z[:, 3]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("motion", float(loss.detach()), "normalized std", float(z.detach().std()))
    # Fix units after fitting with the ±15 mm stationary images.
    scale = float((calibration[1] - calibration[0]) @ W.detach().numpy()) / 30
    norm = float((x @ W).std().detach()) / scale
    encoder = W.detach().numpy() / scale
    return (
        (encoder * 10000).round().astype(int),
        (A.detach().numpy() * 10000 / norm).round().astype(int),
        (b.detach().numpy() * 1000).round().astype(int),
        (c.detach().numpy() * 100 * norm).round().astype(int),
    )


def train(dim=8):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    e, a = fit_letters()
    w, h, b, c = fit_motion(dim)
    return {
        k: v.tolist()
        for k, v in zip(
            ("rgb", "action", "guide", "projection", "bias", "output"),
            (e, a, w, h, b, c),
            strict=True,
        )
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(train(int(sys.argv[1]) if len(sys.argv) > 1 else 8)))
