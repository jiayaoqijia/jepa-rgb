"""Fit from pooled before/after camera frames and executed macro actions only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import Model, NOOP


def net(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 24), nn.Tanh(), nn.Linear(24, outputs))


def spread(z):
    """VICReg-style variance floor and off-diagonal covariance penalty."""
    centered = z - z.mean(0)
    cov = centered.T @ centered / (len(z) - 1)
    low_std = F.relu(1 - (cov.diag() + 1e-4).sqrt()).mean()
    off_diag = cov - torch.diag(cov.diag())
    return low_std + off_diag.square().sum() / z.shape[1]


def fit(data, file, seed, steps=1200, inverse_weight=0.2):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    with np.load(data, allow_pickle=False) as d:
        x, y, letter, slot = [
            torch.from_numpy(d[k]) for k in ("x", "y", "letter", "slot")
        ]
    # One observation is a row of four crops. A macro affects one of them.
    op = torch.full(x.shape[:2], NOOP, dtype=torch.long)
    op[torch.arange(len(x)), slot] = letter
    op = op.flatten()
    x, y = x.flatten(0, 1), y.flatten(0, 1)
    nets = nn.ModuleDict({"enc": net(75, 4), "fwd": net(9, 4), "inv": net(8, 5)})
    opt = torch.optim.AdamW(nets.parameters(), lr=0.004, weight_decay=0.001)
    for _ in range(steps):
        ids = torch.randint(len(x), (256,))
        a = op[ids]
        z = nets["enc"](x[ids])
        target = nets["enc"](y[ids])
        pred = nets["fwd"](torch.cat([z, F.one_hot(a, 5).float()], 1))
        inv = nets["inv"](torch.cat([z, target - z], 1))
        # Joint training, including gradients through the target embedding.
        loss = (
            F.mse_loss(pred, target)
            + spread(torch.cat([z, target]))
            + inverse_weight * F.cross_entropy(inv, a)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    file.parent.mkdir(exist_ok=True, parents=True)
    params = {k: v.detach().numpy() for k, v in nets.state_dict().items()}
    np.savez(file, **params)
    model = Model(file)
    with torch.no_grad():
        z = nets["enc"](x)
        t = nets["enc"](y)
        pred = nets["fwd"](torch.cat([z, F.one_hot(op, 5).float()], 1))
        logits = nets["inv"](torch.cat([z, t - z], 1))
        zn = model.encode(x.numpy())
        tn = model.encode(y.numpy())
        for a, b in [
            (zn, z),
            (model.predict(zn, op.numpy()), pred),
            (model.mlp("inv", np.concatenate([zn, tn - zn], 1)), logits),
        ]:
            np.testing.assert_allclose(a, b.numpy(), atol=1e-5, rtol=1e-5)
        return {
            "seed": seed,
            "steps": steps,
            "inverse_weight": inverse_weight,
            "parameters": sum(p.numel() for p in nets.parameters()),
            "transitions": len(slot),
            "train_forward_mse": F.mse_loss(pred, t).item(),
            "train_action_accuracy": (logits.argmax(1) == op).float().mean().item(),
            "file_bytes": file.stat().st_size,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("file", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--inverse-weight", type=float, default=0.2)
    print(json.dumps(fit(**vars(p.parse_args())), indent=2))
