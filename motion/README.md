# Predict the target from three RGB frames

[Download the phone video](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/motion-jepa/motion/phone.mp4) · [Widescreen replay](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/motion-jepa/motion/motion.mp4) · [Controller source](readable.py) · [Frozen cases](results/cases.jsonl) · [Scores](results/summary.json)

The robot sees three images of a sliding orange guide. It must predict where the guide will be **240 ms later**, then use two arms to arrange four letters around that position. The first two runs in the video have identical final two observations. Their targets end up **39.1 mm apart**. Only the first image distinguishes them.

[![Paired MuJoCo replays showing predicted and measured offsets and the final letter errors](motion.jpg)](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/motion-jepa/motion/phone.mp4)

The **1,951-byte** RGB-only policy passed **144 of 144** trials on four Linux dev VMs. The [previous goal-photo experiment](../goal_jepa/README.md) ended in a tie with a static RGB matcher. This time the matcher identified every letter order correctly and missed every target position. Giving it a fitted motion predictor raised its score to **86 of 144**.

## Results on fresh seeds

Each method ran both members of all 72 pairs in MuJoCo. Every column except the last two counts complete arm trials. A pair counts as solved when both placements pass. Forecast error is the mean absolute error in the predicted horizontal shift.

| Method | Velocity /48 | Preload /48 | Impact /48 | Total /144 | Pairs /72 | Error (mm) |
|---|---:|---:|---:|---:|---:|---:|
| **Tiny JEPA** | **48** | **48** | **48** | **144** | **72** | **0.346** |
| RGB + clipped linear fit | 1 | 48 | 37 | 86 | 37 | 2.921 |
| RGB + linear fit | 24 | 4 | 31 | 59 | 12 | 4.649 |
| RGB + last position | 0 | 0 | 18 | 18 | 0 | 15.131 |
| RGB + constant velocity | 0 | 0 | 4 | 4 | 0 | 15.863 |
| Static RGB matcher | 0 | 0 | 0 | 0 | 0 | 14.373 |

The worst JEPA forecast missed by 1.22 mm. Its largest final letter error was 3.74 mm. Counting each shared layout once, JEPA won 35 pairs, tied 37 and lost none against the clipped fit. The packed file also passed 48/48 goal-photo checks without a moving guide and 100/100 fresh trials on the original five tasks, 20 per task. That makes 1,012 simulated arm trials including the five controls.

The [test plan](results/plan.json) fingerprints the entry, weights, training data, simulator revision and evaluation code. The run drew a 128-bit seed after building the policy, checked it against prior scene splits and excluded training and development guide seeds. The [four log shards](results/) include trial outcomes, forecast values, guide trajectories, frame digests and environment versions. The [report](report.py) checks each case exactly once, re-creates the frozen split, verifies the paired input identities and counts each layout once for its sign tests.

## What the task measures

This is a **custom simulation extension** of [Brian Muen’s benchmark](https://github.com/brian-muen/2265/tree/3887a7df8eb57c78dc201614e3feb0b73075d23f). A separate [MuJoCo guide](rail.py) slides on a damped spring with end stops at ±20 mm. Two lights move independently. A fixed camera records RGB at −240, −120 and 0 ms. The controller gets copies of those three frames and a goal photo showing the unshifted letter order. The evaluator hides the fourth image and uses the guide’s true position at +240 ms to shift the scoring targets. Arm execution takes place after the prediction. There is no arm contact with the guide or real-time interception.

* **Velocity** pairs share a final position and spring equilibrium. They travel in opposite directions.
* **Preload** pairs have identical last two images and different spring rest positions.
* **Impact** pairs approach or leave an end stop. Across all three groups, 65 of 144 trajectories activate a limit during the hidden interval.

Each pair uses the same arm scene, goal image and last guide image. The smallest separation between the two targets was 16.88 mm. A deterministic policy observing just those shared inputs can solve at most one member, given the 5 mm tolerance. In preload pairs this holds even with the last two images. Earlier observations carry necessary information. A hand-derived physical model could also exploit it.

Each group covers all 12 held-out letter orders with and without a simulated hand moving a letter twice. Success requires every letter within 5 mm and 5°, plus the lift, clearance, stability, disturbance and contact checks in [the scorer](../goal_jepa/sim.py). All methods use the same handwritten arm controller. The guide physics, camera and color scheme stay fixed across training and testing. The findings concern new seeds in this setting. They do not establish transfer to different physics, hardware or general robot planning.

## What fits in 1,951 bytes

[entry.py](entry.py) includes 57 quantized coefficients, RGB preprocessing, both predictors, task recognition, wrist alignment, inverse kinematics, interpolation, recovery logic and the decoder. It emits 14 joint targets at 500 Hz. It imports only NumPy and the Python standard library. There are no separate model files or motion helpers at inference. The byte count covers the packed executable. The [unpacked source](readable.py) is 3,497 bytes. The simulator, interpreter, libraries, training code and evaluation harness are outside this count.

**Guide motion.** A fixed spatial moment of all 320 × 240 pixels gives three color features per image. A learned shared projection maps them to a scalar. An eight-unit predictor with mirrored tanh activations predicts the fourth embedding from the first three. [Training](train.py) updates both the predictor and the encoder on both sides of the loss. Normalizing the embeddings controls their scale. Two stationary reference images at ±15 mm calibrate the output after training. The 3,072 training clips supply RGB moments with no position or reward labels for moving states. Of these, 1,024 use the impact generator and 2,048 use varied histories. The model has seen the same kinds of dynamics during development.

**Letter placements.** A second shared encoder embeds each slot’s mean RGB in two dimensions. On 768 training placements it learns to predict the observed next embedding by adding a learned effect for the chosen letter and slot. A covariance penalty prevents collapse. At inference the policy picks the destination whose predicted embedding is closest to the goal for that slot. [Research notes](../goal_jepa/research.md) give the background. Arm motion remains programmed.

**Controls.** All five controls use the [template matcher](../goal_jepa/evaluate.py) for letter order. The static control always centers the row. The others receive the same learned guide projection as JEPA. They use the latest measurement, two-frame constant-velocity extrapolation or a linear fit on all three observations from the same training clips. The clipped fit refits 24 times on forecasts within the nominal limits. All four motion controls clamp predictions to ±20 mm. No byte budget applies to these controls. This comparison tests forecasting with these baselines. It cannot isolate the contribution of joint embedding training from the nonlinear predictor.

## Reproduce

From the repository root, use Python 3.12 and the [pinned environment](../pyproject.toml). On headless Linux install OSMesa and export both variables before running the simulator.

```sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
./setup.sh
.venv/bin/python -m motion.build
.venv/bin/python -m unittest motion.test_motion
.venv/bin/python -m motion.report --check
.venv/bin/python verify.py
```

For the published split use the seed below. Omit the seed argument for fresh cases. Choose a new output folder for every run. Four Linux x86-64 VMs ran intervals [0, 80), [80, 127), [127, 175) and [175, 220) with Python 3.12.3, MuJoCo 4.2.0 and NumPy 2.6.0.

```sh
.venv/bin/python -m motion.bench freeze runs/bench --seed 326141264016832878387543593562468500728
.venv/bin/python -m motion.bench run runs/bench --jobs 8
.venv/bin/python -m motion.report --folder runs/bench
```

Training uses the published [guide features](guide-train.npz) and [letter transitions](../goal_jepa/training/transitions.npz). The following commands regenerate the guide features separately and retrain from the published arrays. Two local CPU fits produced identical exported integers. Numerical details can vary across platforms.

```sh
mkdir -p runs
.venv/bin/python -m motion.collect runs/guide.npz
uv venv --python 3.12 runs/train-env
uv pip install --python runs/train-env/bin/python numpy==2.6.0 torch==2.9.1
runs/train-env/bin/python -m motion.train 8 > runs/train.log
tail -1 runs/train.log | cmp - motion/weights.json
```

The films use the first preload and first impact pairs in manifest order, cases 2 and 10. The fourth guide crop is revealed to viewers after prediction. Replay checked 52,560 joint commands, 30 camera responses and 2,634 recorded pose samples across the four runs. The phone edit stacks the runs, crops the table margins and adds a scorecard. Both films replay the same recorded MuJoCo states at 3× speed.

```sh
.venv/bin/python -m motion.demo check
# Run the full physics comparison on Linux with OSMesa.
.venv/bin/python -m motion.demo physics
mkdir -p runs
.venv/bin/python -m motion.demo record runs/demo
.venv/bin/python -m motion.movie --folder runs/demo --out runs/motion.mp4
.venv/bin/python -m motion.phone --source runs/motion.mp4 --out runs/phone.mp4
```
