# Give the robot a goal photo

A robot that always spells JEPA can pass the original letter task. Can it arrange the same four blocks to match a new photo?

A **2,605-parameter joint-embedding predictive architecture (JEPA)** learned from 768 simulated placements. It matched all **192 of 192** target arrangements on 12 orders held out from training. A simple RGB template matcher tied it, down to the same sequence of placements. This setup tests whether a controller can follow a new order in a familiar scene. It offers little evidence about general robot planning.

[Watch the 29-second replay](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/goal-jepa/goal_jepa/goal-jepa.mp4) · [Model weights](weights.npz) · [Scores and controls](results/summary.json) · [Research notes](research.md) · [Reproduce](#reproduce)

[![Two simulated arms finish PEAJ after a hand moves P twice. The right panel shows the goal crop, observed row and model scores for the four destinations.](goal-jepa.jpg)](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/goal-jepa/goal_jepa/goal-jepa.mp4)

The video shows JPAE, then PEAJ. The hand moves P twice in the second trial. The final worst letter error is 1.92 mm. The viewer replays MuJoCo states at 2× speed. The right panel uses the actual goal crop and head camera, with the model’s squared distance to the goal for each possible placement. Both clips use the forward model with the full scan schedule.

## What the model controls

1. The [arm controller](../controller.py) picks which letter to handle next from RGB, in its usual J, E, A, P order. It calls the model with the last head image and the letter it selected. A second RGB image shows the requested result.
2. A [shared encoder](model.py) transforms four fixed 40 × 40 crops of the destination row into four numbers each. [Preprocessing](camera.py) divides by the median color and averages 8 × 8 patches. The encoder gets no word, seed, task ID, object pose or reward.
3. For each possible destination the predictor estimates the embedding of the next row. The action says which letter will be placed in that column. The three other columns receive a no-op. The controller chooses the prediction closest to the goal embedding, then moves the arms using the existing wrist-camera estimates, inverse kinematics and grasp routines.
4. A new head image after the move supplies the next observation. The optional [adaptive controller](adaptive.py) can stop when the observed row agrees with **both** the goal and the model’s forecast.

[Training](train.py) updates the same encoder on before and after RGB observations. Its loss combines mean squared next-embedding error, variance and covariance penalties, and 0.2 times the cross-entropy of a separate inverse head. That head sees the current embedding and the change to the next one. Its targets are the executed operations. No pixel reconstruction, object coordinates or success labels enter training. The [controls](controls/) include a run with zero weight on the inverse loss.

### What counts toward size

The standalone [v3.0.0 entry](../entry.py) stays **1,593 bytes** and uses no learned parameters. The experiment is a separate Python and NumPy controller. Its fixed-schedule inference files total **26,441 bytes** on disk, counting [the arm code](../controller.py), [package initializer](__init__.py), [camera code](camera.py), [model](model.py) and [weights](weights.npz). The weights alone occupy 13,490 bytes, including the archive headers. Adding [adaptive.py](adaptive.py) brings the inference total to **28,668 bytes**. Training needs PyTorch. The runtime, libraries, simulator, input images, training data and evaluation tools are outside those totals.

## Paired evaluation

The training split contains 16 layouts for each of 12 odd permutations of the four letters. The test split uses the other 12 permutations, with eight ordinary and eight disturbed scenes per order. Each letter occurs equally often in each column on both splits. All letter and column combinations are familiar. The complete goal orders are new. The goal is a separately rendered RGB image with its own camera seed and the blocks placed at the target coordinates. The test controller receives no text version of the requested order.

| Method | Ordinary | Moved twice | Total |
|---|---:|---:|---:|
| [Forward prediction](results/forward.jsonl) | 96/96 | 96/96 | **192/192** |
| [Mean RGB template per letter](results/template.jsonl) | 96/96 | 96/96 | **192/192** |
| [First direct rule](results/direct.jsonl) | 96/96 | 22/96 | 118/192 |
| [Fixed v3.0.0](results/fixed.jsonl) | 8/96 | 8/96 | 16/192 |

The fixed policy has no goal input and passes the 16 trials requesting JEPA. These are scores on a **new evaluation**. The original five-task benchmark remains separate. The [evaluator](sim.py) changes only the target column in the letter geometry, retaining the upstream thresholds, stability, lift, contact, time and two-displacement checks. On JEPA targets it checks that its verdict and position error agree with the upstream scorer. All methods restart the simulation for each [case](results/test.jsonl).

**Where the first direct rule failed.** The inverse head initially ranked the requested letter against doing nothing. That can favor a slot where a different letter is much more likely. In trial 0, while restoring A, slot 3 scored 9.74 against no-op and slot 4 scored 8.20. Normalizing across all five operations gives A a probability of 2.59% at slot 3 and 99.94% at slot 4. [The corrected rule](adaptive.py) picks slot 4. All 74 failures of the first rule occurred on the recovery move. Its raw logs are preserved.

### Fresh confirmation

After inspecting those results, we froze [96 new scenes](confirmation/test.jsonl), 48 per condition. The order split and weights stayed fixed. We tested the corrected inverse rule and a separate change to the forward policy. The latter stops after a placement if both mean squared distances from the observed embedding to the forecast and to the goal are below 0.01. Otherwise it keeps the original scan schedule. The threshold was selected during development.

| Method | Ordinary | Moved twice | Mean simulated time |
|---|---:|---:|---:|
| Forward, full schedule | 48/48 | 48/48 | 26.246 s |
| Forward, adaptive stop | 48/48 | 48/48 | **24.619 s** |
| Corrected direct rule, full schedule | 48/48 | 48/48 | 26.246 s |

The adaptive policy saved **1.6275 simulated seconds per episode** on average, about 6.2%. It finished 2.79 s sooner on 48 trials, 1.86 s sooner on 12 and at the same time on 36. The measurement counts simulation steps at 500 Hz. It excludes inference and rendering time. A simpler visual stop rule might also work. This comparison isolates the change to stopping behavior.

In the full-schedule runs, forecast error reached 0.01 at least once on 48/48 disturbed scenes and 0/48 ordinary scenes. This is an episode-level observation. The action model has no input describing a future human intervention. [Scores, placements and post-action errors](confirmation/) are stored for all three methods.

### Does the predictor learn anything?

On the 864 recorded placement decisions from the first evaluation, mean squared embedding error was lower with the executed action than with either a frozen state or the wrong destination.

| Prediction | Ordinary, 384 moves | Disturbed, 480 moves |
|---|---:|---:|
| Learned prediction | 0.00148 | 0.43064 |
| Copy current embedding | 1.39238 | 1.11447 |
| Rotate commanded column by one | 2.36414 | 2.27577 |
| Rotate current row by one column | 1.91926 | 2.57843 |

**The main limitation is visible in the controls.** Replacing the current row embedding with zeros still gave 864/864 correct destinations. Rotating the goal one column gave 0/864. The model uses the goal, but recognizing each goal letter already determines its slot. The low-level controller still uses head and wrist RGB for pickup and recovery. The experiment gives evidence for learned prediction and following a visual goal in a calibrated scene. It cannot establish superiority over templates, transfer to new objects, or performance on physical robots.

Two more training seeds and the run without the inverse loss each selected 864/864 destinations on these same recorded inputs. Random initialization selected 106/864. These are **offline decisions**, not extra simulator trials. [The summary](results/summary.json) also reports per-coordinate variation and effective rank (3.9764 out of 4).

## Reproduce

Run from the repository root. Start with [the regular setup](../docs/protocol.md). Linux simulation uses OSMesa. The released recordings used Python 3.12.3, NumPy 2.6.0 and MuJoCo 4.2.0 on four Linux x86-64 dev VMs. Training ran on an Apple M3 Pro CPU with Python 3.12.16 and PyTorch 2.9.1. NumPy inference was checked against PyTorch during export.

```sh
./setup.sh
.venv/bin/python -m unittest goal_jepa.test_goal
.venv/bin/python -m goal_jepa.report --check
.venv/bin/python verify.py
```

Use an existing goal photo or pass a new 240 × 320 RGB array. The returned generator uses the simulator’s camera request and actuator interface.

```python
import numpy as np
from goal_jepa.model import policy
from goal_jepa.adaptive import Monitor

goal = np.load("goal_jepa/evidence/goal-7.npy", allow_pickle=False)
forward = policy(goal)
adaptive = Monitor(goal).policy()
direct = Monitor(goal, method="softmax").policy()
```

To fit from the included [training transitions](training/transitions.npz), use an isolated training environment. Each sample contains pooled RGB crops before and after the action, the commanded letter and column, and a source episode index. Training kept all executed transitions. The three supervised operation labels for untouched columns are no-ops.

```sh
uv venv --python 3.12 runs/train-env
uv pip install --python runs/train-env/bin/python numpy==2.6.0 torch==2.9.1
runs/train-env/bin/python -m goal_jepa.train goal_jepa/training/transitions.npz runs/refit.npz --seed 17
```

Two local fits produced byte-identical files. Numerical differences across platforms are possible. Repeat with `--seed 23`, `--seed 41`, `--inverse-weight 0` or `--steps 0` for the controls, using a new output path each time.

The following commands regenerate the data and evaluate the packaged checkpoint without overwriting the archive. Use empty output directories. The manifests pin code and weights. A modified policy needs a new freeze. The confirmation command uses a separate fixed seed.

```sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m goal_jepa.collect runs/train --seed 2847094 --repeats 16 --jobs 8
.venv/bin/python -m goal_jepa.evaluate freeze runs/primary
for method in forward direct template fixed
do
  .venv/bin/python -m goal_jepa.evaluate "$method" runs/primary --jobs 8
done
.venv/bin/python -m goal_jepa.confirm freeze runs/check
.venv/bin/python -m goal_jepa.confirm run runs/check --jobs 8
```

[Movie trials 1 and 7](evidence/) are the first non-JEPA target of each condition in manifest order. An independent Linux replay reproduced all **25,818 joint command steps, 24 camera frames, 1,294 poses, two goal images and both scores**. [Replay counts](results/physics.json) accompany the recordings. These commands check the policy, rerun physics from saved commands and render a new silent movie. Exact comparisons require the recorded Linux environment.

```sh
.venv/bin/python -m goal_jepa.demo replay goal_jepa/evidence --exact
.venv/bin/python -m goal_jepa.physics goal_jepa/evidence
.venv/bin/python -m goal_jepa.demo record runs/recordings
.venv/bin/python -m goal_jepa.movie runs/recordings runs/goal-jepa.mp4
```
