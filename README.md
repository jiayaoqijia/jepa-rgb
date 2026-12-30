# JEPA RGB

**[Predict a moving target from three RGB frames](motion/README.md)** · [Phone video](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/motion-jepa/motion/phone.mp4) · [Widescreen video](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/motion-jepa/motion/motion.mp4) · [Raw results](motion/results/)

The complete **1,951-byte** policy includes two learned predictors, their weights, RGB processing and arm control. It passed **144/144** fresh trials on a new paired MuJoCo task. The static RGB matcher passed 0/144. Adding a fitted, clipped linear motion predictor raised it to 86/144. The learned model predicts a separate guide’s position 240 ms ahead and chooses letter slots. Handwritten code controls the simulated arms.

## Earlier goal photo experiment

**[Learned JEPA experiment](goal_jepa/README.md)** · [Watch the 29-second demo](https://raw.githubusercontent.com/jiayaoqijia/jepa-rgb/goal-jepa/goal_jepa/goal-jepa.mp4) · [Evidence and controls](goal_jepa/results/summary.json)

Given a goal photo, the robot arranged the four letters in 12 orders held out from training. A 2,605-parameter model and a simple RGB matcher both passed 192/192 simulated trials. On 96 additional starts, an early stopping rule preserved the full score and saved 1.63 simulated seconds per trial. The new model chooses destinations. The hand-written controller handles the arms. The learned version takes 26,441 bytes including weights, or 28,668 bytes with adaptive stopping.

## Original five-task release

**Five simulated robot tasks in 1,593 bytes.** The controller passed all 2,100 fresh starts on six Linux dev VMs. It uses only RGB observations and emits both arms’ joint commands. The same program takes 1,837 bytes in the upstream checker’s format.

[Release v3.0.0](https://github.com/jiayaoqijia/jepa-rgb/releases/tag/v3.0.0) · [Offline viewer](https://github.com/jiayaoqijia/jepa-rgb/releases/download/v3.0.0/jepa-rgb-review.html) · [Five tasks](https://github.com/jiayaoqijia/jepa-rgb/releases/download/v3.0.0/five-tasks.mp4) · [Recovery fixes](https://github.com/jiayaoqijia/jepa-rgb/releases/download/v3.0.0/recovery.mp4) · [Benchmark data](https://github.com/jiayaoqijia/jepa-rgb/releases/download/v3.0.0/jepa-rgb-benchmarks-v3.0.0.zip) · [MIT license](LICENSE)

[Readable controller](controller.py) · [Reproduce the results](docs/protocol.md)

[![MuJoCo simulation comparing a failed letter recovery with the corrected three-scan run](media/trial-75-end.png)](https://github.com/jiayaoqijia/jepa-rgb/releases/download/v3.0.0/recovery.mp4)

*Trial 75, same initial scene. The simulated hand moved E after its first successful placement. A third scan caught that move and reduced the worst letter error from 298.44 mm to 2.60 mm.*

## What the byte count includes

[Jiayi’s challenge](https://x.com/Trinkle23897/status/2137792253796175998) asks how far a small hand-coded controller can get. In v3.0.0, JEPA is the word on the table. The original controller uses no trained world model. The policy identifies the task from the scene, requests head or wrist images and yields 14 actuator targets at 500 Hz. Calibration and color thresholds are specific to the simulated setup.

| File | Bytes | Purpose |
|---|---:|---|
| [entry.py](entry.py) | **1,593** | Standalone Python file executed for every scored release trial. Latin-1 source. |
| [main.py](main.py) | 1,837 | Same program in the [upstream](https://github.com/brian-muen/2265/tree/3887a7df8eb57c78dc201614e3feb0b73075d23f) UTF-8 wrapper. Use this for the upstream tests. |
| [compact.py](compact.py) | 2,949 | Exact uncompressed source inside both files. |

Both files contain the decoder, image processing, geometry, inverse kinematics, movement logic and constants. They use the Python standard library and NumPy. No task labels, point clouds, joint readings or simulator helpers go into the policy. The simulator supplies the images, applies the targets and scores the outcome.

**Cheng’s 999-byte count is still smaller by 594 bytes.** [His posted program](https://x.com/cheng_zhenglin/status/2137841881212150237) uses a point-cloud interface and external motion callbacks. The [comparison notes](docs/comparison.md) cover all nine entries in Jiayi's [list](https://x.com/Trinkle23897/status/2138156935421755597) and [follow-up](https://x.com/Trinkle23897/status/2138187184964256041). They distinguish shared-simulator scores, checks in other environments and tracking-only probes.

## Fresh Linux results

Each policy ran once for every start in the [frozen manifest](results/match/plan.json). The balanced sample has 150 standard and 150 shifted starts per task. The full sample adds 300 shifted earbud starts and 300 shifted recovery starts.

| Task | Starts | Release · 1,593 B | [Previous · 1,996 B](previous/main.py) | [Brian · 2,265 B](https://x.com/brianmuen/status/2137909981793927238) |
|---|---:|---:|---:|---:|
| Arrange JEPA | 300 | 300 | 300 | 300 |
| Recover a letter moved twice | 600 | 600 | 600 | 600 |
| Turn a cube face | 300 | 300 | 300 | 300 |
| Insert both markers | 300 | 300 | 300 | 300 |
| Seat an earbud and close the lid | 600 | 600 | 600 | 596 |
| **Full sample** | **2,100** | **2,100** | **2,100** | **2,096** |

The balanced result was 1,500, 1,500 and 1,499 successes respectively. The release saved **403 bytes** against the previous version and tied its score. It took 19.27 simulated seconds per trial on average, up from 17.69. Against Brian, four wins and zero losses give an exact two-sided McNemar p-value of 0.125. This sample cannot establish a reliable success-rate advantage. A perfect observed score still allows failures on other layouts or platforms.

[Per-task metrics and paired tests](results/summary.json) · [All scored episodes](results/match/) · [Every disagreement or miss](results/misses.json)

## What changed during development

1. The [previous file](previous/main.py) failed historical trial 4552 on Linux. While picking P, the gripper clipped A and left it on edge. Picking J, E, A, P while retaining JEPA destinations reduced the worst position error from **360.26 mm to 1.47 mm**.
2. The smaller [two-scan build](studies/two_scans/) scored **6,998/7,000**, with misses on [trials 75 and 6365](studies/two_scans/results/misses.json). The 1,996-byte version passed all 7,000 and Brian passed 6,993. On trial 75, a missed grasp delayed the first placement until after the last scan.
3. The release adds a third letter scan. It passed **1,880/1,880** [retrospective recoveries](results/recovery/), with 2.60 mm and 1.58 mm worst errors on those two failures. It also passed all [30 prior regression cases](results/regression.json). These data are excluded from the fresh score.

## Inspect the evidence

All 12 upstream tests passed on [Linux](results/upstream-linux.txt) and [macOS](results/upstream-macos.txt), including the check that enabling the viewer leaves sensor data, commands and physical motion unchanged.

The films are **MuJoCo simulations**. Recorded Linux joint states drive the viewer. In the five-task film, the right panel shows the exact observations requested by the policy before video compression. Every clip has [recorded pixels and actions](evidence/). An isolated Linux playback reproduced all 93,892 action steps across eight recordings, including the failing 1,996-byte run. A separate [physics replay](physics.py) fed those commands directly to MuJoCo and matched all 49 camera images, 4,706 sampled poses and eight scores [exactly](results/physics.json). The benchmark scores come directly from the simulator.

With Python 3.12 and NumPy 2.6.0 already installed, `python -I playback.py` checks the recordings without loading MuJoCo. For the full project, start with Git and uv. On headless Linux, install OSMesa and set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` before simulator tests.

```sh
./setup.sh
.venv/bin/python verify.py
.venv/bin/python check.py tests
.venv/bin/python check.py one --index 4
```

Open `report.html` locally to jump between chapters. Run `./reproduce.sh 8` to re-score all 6,300 confirmation episodes with eight workers. The [protocol](docs/protocol.md) covers new seeds, the earlier experiment, software versions, byte-level rebuilds, score checks and film generation.

## License and credits

The original code in this repository is available under the [MIT license](LICENSE). Third-party simulators, models and policies fetched separately retain their own terms.

The task ideas come from Jiayi’s public discussion. The simulator, models, cameras, studio renderer and reference policy are from [Brian’s 2265 repository](https://github.com/brian-muen/2265/tree/3887a7df8eb57c78dc201614e3feb0b73075d23f). Setup fetches that exact revision separately. Links and source pins for the other implementations are in [comparison notes](docs/comparison.md) and [peers/fetch.py](peers/fetch.py).
