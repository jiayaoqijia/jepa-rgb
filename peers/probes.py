"""Paired synthetic translations for the three controllers without public environments.

These measure tracking at the first approach, never contact, rewards or completion.
All dimensions inside this file are millimetres, except the Evan API (metres).
"""

from pathlib import Path
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import sys, random, math, json, platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[1]
PATHS = {
    "cheng": (
        "cheng/policy.py",
        "f34274748530ef92f6d8e7abdb5f6574bacd31a051ed377b9242795296385972",
    ),
    "evan": (
        "code2jepa/code2jepa.py",
        "07a380b1d2962cd1d71981f16c9c22088e6b36819f3b35501c185fb4a6939d78",
    ),
    "tang": (
        "tang/policy.py",
        "30a532c19f684ade7fa4c35daf10e6611bf509d29b1ed4a11a038cab75569aee",
    ),
}


def load(name):
    rel, digest = PATHS[name]
    path = ROOT / "external" / rel
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    spec = spec_from_file_location(name, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cheng, evan, tang = map(load, PATHS)
TASKS = ("letters", "push", "cube", "marker", "bud")
MASTER = 77981492234832258696336677446159159601
RADIUS = 10
TOLERANCE = 2.5


def state_probe(task, origin, delta):
    act = evan.Policy(task)
    for t in range(121):
        z = (origin + (delta if t >= 15 or task != "push" else 0)) / 1000
        if task == "cube":
            obs = (z.real - 0.031, z.imag + 0.018)
        else:
            items = [
                (
                    -0.158 + 0.098 * j + z.real,
                    0.073 + z.imag,
                    0.010,
                    0.1,
                    -0.138 + 0.092 * j,
                    -0.114,
                )
                for j in range(4 if task in TASKS[:2] else 2)
            ]
            obs = items, -1.2
        hands = act(obs, t)
        if not np.isfinite(hands).all():
            raise ValueError("nonfinite")
        if task == "cube" and t == 60 or task != "cube" and hands[0][2] <= 0.01001:
            break
    if task == "cube":
        return 500 * sum(complex(*h[:2]) for h in hands)
    if hands[0][2] > 0.012:
        raise ValueError("no descent")
    return 1000 * complex(*hands[0][:2])


# Reconstruct the public play() callback contract. A surface has a colour index
# and a height. The upper quantile is selected by height with ties retained.
class Cloud:
    def __init__(self, p, h, c):
        self.p, self.h, self.col = p, h, c

    def sel(self, k):
        return Cloud(self.p[k], self.h[k], self.col[k])

    def __call__(self, h):
        return self.sel(abs(self.h - h) < 0.01)

    def mode(self, lo, hi):
        u, n = np.unique(self.h[(self.h >= lo) & (self.h <= hi)], return_counts=True)
        return float(u[np.argmax(n)])

    def r(self, radius):
        return self.sel(abs(self.p) < radius)

    def __getitem__(self, index):
        return self.sel(
            self.p.real < index.stop
            if index.start is None
            else self.p.real >= index.start
        )

    def y(self, sign):
        return self.sel(self.p.imag * sign > 0)

    def rgb(self, key, tolerance):
        return self.sel(abs(self.col - key) <= tolerance)

    def top(self, fraction):
        return self.sel(self.h >= np.quantile(self.h, 1 - fraction))

    def box(self, c, x, y):
        return self.sel((abs((self.p - c).real) < x) & (abs((self.p - c).imag) < y))

    @property
    def c(self):
        return self.p.mean() if len(self.p) else 0j


def surfaces(task, shift):
    parts = []

    def plate(where, w, d, h, colour=1, movable=True):
        x, y = np.mgrid[-w : w + 1, -d : d + 1]
        p = (where + x + 1j * y + (shift if movable else 0j)).ravel()
        parts.append((p, np.full(p.shape, h), np.full(p.shape, colour)))

    if task in TASKS[:2]:
        for j in range(4):
            plate(-138 + j * 87 + 89j, 5 + j, 14 - j, 30)
        plate(-110j, 49, 6, 0, 28, False)
    elif task == "cube":
        plate(0, 21, 21, 54)
    elif task == "marker":
        plate(-115 - 24j, 47, 5, 16)
        plate(121 + 26j, 5, 47, 16)
        plate(145 + 120j, 25, 25, 233, movable=False)
    else:
        plate(114, 22, 19, 19, movable=False)
        for s in (-1, 1):
            plate(-111 + s * 63j, 6, 10, 31)
    return Cloud(*(np.concatenate(x) for x in zip(*parts)))


def cloud_probe(task, origin, delta):
    moves = []

    def motion(*args, **kw):
        if not np.isfinite(args).all():
            raise ValueError("nonfinite")
        moves.append(args[0])

    def other(*args, **kw):
        if not np.isfinite(args).all():
            raise ValueError("nonfinite")

    def scan(*args):
        return surfaces(task, origin + (delta if task != "push" or not args else 0))

    p = -np.pi / 2 if task in TASKS[:2] else np.pi / 2 if task == "cube" else 0
    cheng.play(scan, motion, other, other, other, 1 + (task == "cube"), p)
    return moves[int(task == "push")]


# Ray intersection at the planes assumed by the posted code. Feed RGB, joint
# angles and the task string. Read just the first queued approach via its FK.
X, Y = np.indices((320, 240))
U, V = X - 159.5, 119.5 - Y
GRID = {
    h: (U + 1j * V) * (780 - h) / (330 - 0.04 * V) - 0.04j * h
    for h in (12, 13, 15, 24, 26, 56, 57)
}


def rgb_probe(task, origin, delta):
    shift = origin + delta
    img = np.full((240, 320, 3), 170, np.uint8)

    def paint(c, w, d, h, rgb, move=True):
        p = GRID[h] - c - (shift if move else 0j)
        img[((abs(p.real) < w) & (abs(p.imag) < d)).T] = rgb

    blue, red, green = (45, 80, 240), (235, 48, 25), (28, 201, 78)
    if task in TASKS[:2]:
        if task == "push":
            shift = origin
        for i, color in enumerate((blue, green, red, (241, 195, 30))):
            c = -149 + 100 * i + 83j
            paint(c, 10, 31, 24, color)
            paint(c - 13 - 23j, 21, 8, 24, color)
        label = "jepa_perturb" if task == "push" else "jepa"
        arm, height = 0, 13
    elif task == "cube":
        paint(-31 + 4j, 28, 18, 57, blue)
        paint(-31 + 31j, 28, 9, 57, red)
        label, arm, height = "turn", 0, 29
    elif task == "marker":
        paint(-104 + 28j, 8, 46, 13, (21, 21, 21))
        paint(-104 - 49j, 7, 7, 13, (25, 25, 25))
        paint(115 + 95j, 24, 28, 56, green, False)
        label, arm, height = "marker", 0, 118
    else:
        paint(105 - 30j, 29, 17, 12, (120, 120, 150))
        paint(105 + 6j, 29, 10, 26, (55, 55, 55))
        paint(-106, 8, 18, 15, (246, 246, 246), False)
        label, arm, height = "airpods", 1, 148
    wrist = np.full_like(img, 170)
    wrist[96:146, 141:191] = blue
    mem = {}
    first = tang.act(
        label,
        dict(rgb_head=img, rgb_left=wrist, rgb_right=wrist, qpos=np.zeros(16)),
        mem,
    )
    if task == "push":
        # In both members of the pair, remove blue at the first wrist watch.
        # Wait for the cancellation and reset, then present the new head view.
        blank = np.full_like(img, 170)
        for _ in range(500):
            first = tang.act(
                label,
                dict(rgb_head=img, rgb_left=blank, rgb_right=wrist, qpos=first),
                mem,
            )
            if mem.get(5) == (0, -1) and not mem[0]:
                break
        else:
            raise ValueError("no reacquisition")
        shift = origin + delta
        img[:] = 170
        paint(-149 + 83j, 10, 31, 24, blue)
        paint(-162 + 60j, 21, 8, 24, blue)
        first = tang.act(
            label, dict(rgb_head=img, rgb_left=wrist, rgb_right=wrist, qpos=first), mem
        )
    queue = np.array([first] + mem[0])
    if not np.isfinite(queue).all():
        raise ValueError("nonfinite")
    for q in queue:
        xy, h = tang.fk(q[8 * arm :])
        if abs(h - height) < 1.0e-7:
            return (1 - 2 * arm) * xy
    raise ValueError("approach absent")


def check(spec):
    name, task, seed = spec
    test = {"cheng": cloud_probe, "evan": state_probe, "tang": rgb_probe}[name]
    rng = random.Random(seed)
    origin = complex(rng.uniform(-12, 12), rng.uniform(-12, 12))
    delta = RADIUS * np.exp(1j * rng.uniform(-np.pi, np.pi))

    def xy(z):
        return [float(z.real), float(z.imag)]

    row = dict(name=name, task=task, seed=seed, origin=xy(origin), shift=xy(delta))
    try:
        a, b = test(task, origin, 0j), test(task, origin, delta)
        error = abs(b - a - delta)
        if not math.isfinite(error):
            raise ValueError("nonfinite")
        return dict(
            **row,
            a=xy(a),
            b=xy(b),
            residual_mm=float(error),
            tracked=bool(error <= TOLERANCE),
        )
    except Exception as e:
        return dict(**row, tracked=False, error=repr(e))


def cases(n=100):
    rng = random.Random(MASTER)
    for t in TASKS:
        for i in range(n):
            seed = rng.getrandbits(63)
            for name in PATHS:
                yield name, t, seed


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    jobs = list(cases())
    meta = dict(
        seed=MASTER,
        sources=PATHS,
        python=platform.python_version(),
        platform=platform.system(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        radius=RADIUS,
        tolerance=TOLERANCE,
        script=sha256(Path(__file__).read_bytes()).hexdigest(),
        jobs=jobs,
    )
    (out / "plan.json").write_text(json.dumps(meta) + "\n")
    with (
        ProcessPoolExecutor(int(sys.argv[2])) as pool,
        (out / "rows.jsonl").open("w") as f,
    ):
        for r in pool.map(check, jobs, chunksize=3):
            f.write(json.dumps(r, allow_nan=False) + "\n")
