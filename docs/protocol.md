# Reproduction and measurement

## Running the controller

The benchmark calls `policy()` without arguments. The generator yields 0 for a head view, 1 for a left wrist view or 2 for a right wrist view. The only observations are 240 × 320 × 3 uint8 RGB arrays in response to these requests. Other yields contain 14 joint actuator targets. Each target advances the physics by 2 ms. The controller remembers its own commands. It has no measured joint feedback.

The controller uses the simulator's fixed camera geometry, known arm dimensions, task colors and goal geometry. Head-view masks identify the task. Wrist masks refine the grasp, projected onto fixed planes. Second moments estimate orientation and a fourth moment estimates the cube angle. The two arms share a cubic interpolation routine and an analytic inverse kinematics routine. The earbud handoff uses a preset pose. These assumptions limit transfer to unfamiliar cameras or hardware. No data was used to train a neural network.

## Byte accounting

The source template is [policy_src.py](../policy_src.py). The commented [controller.py](../controller.py) expresses the same algorithm with readable names. [build.py](../build.py) assigns a fixed alphabet, changes indentation to tabs and compresses the 2,949-byte result with Zopfli. Both executable files expand to exactly [compact.py](../compact.py). The simulator, Python runtime and NumPy are installed separately. Every policy-specific constant, helper and import is in the file, including the entire decoder.

* [entry.py](../entry.py) uses an ISO-8859-1 Python source literal containing a 1,521-byte raw DEFLATE stream. The complete file is **1,593 bytes**. Read it as bytes. Text editors that change the encoding or line endings can corrupt it.
* [main.py](../main.py) packs the same stream in the UTF-8 representation required by the [upstream unpacker](https://github.com/brian-muen/2265/blob/3887a7df8eb57c78dc201614e3feb0b73075d23f/benchmark/unpack.py). This file is **1,837 bytes**. Use it for the upstream source checker.
* [previous/main.py](../previous/main.py) is the prior 1,996-byte entry. The other comparator is the pinned 2,265-byte upstream policy. A separate [two-scan experiment](../studies/two_scans/) includes its own 1,596-byte file and 1,836-byte upstream wrapper.

The computer that performs the runs reads the packed file directly. It never imports the annotated implementation into a scored episode. Rebuilding compares exact bytes. To inspect the policy without executing either packed source, read [compact.py](../compact.py) or run the following after setup.

```sh
.venv/bin/python build.py
.venv/bin/python build.py --two-scans
.venv/bin/python -c "from duel import *; print(unpack_entry(FILES['entry'].read_bytes()).decode())"
wc -c entry.py main.py compact.py
```

## Experiments

Both matched experiments used six Linux x86-64 development VMs with Python 3.12.3, NumPy 2.6.0, MuJoCo 4.2.0 and OSMesa. Trials were distributed to workers at low priority. Each policy ran in a freshly initialized scene for the same row. The simulator sends images only to the generator. It evaluates the resulting motion. Timeouts, exceptions and misses remain in the denominator.

| Draw | Standard per task | Shifted per task | Extra shifted earbuds | Extra shifted recoveries | Total |
|---|---:|---:|---:|---:|---:|
| [Two scans](../studies/two_scans/results/match/plan.json) | 540 | 540 | 800 | 800 | 7,000 |
| [Release](../results/match/plan.json) | 150 | 150 | 300 | 300 | 2,100 |

Each plan freezes a random 128-bit root, hashes of the policy files, runner and exclusion list, and a hash of the generated cases. Each worker checks these before scoring. Independent seeds generate each condition. The shifted conditions add either +0.22 or −0.22 independently to every initial normalized offset coordinate. In this rig those changes per axis are 5.28 mm for letters, 16.5 mm for the cube, 9.9 mm for the marker, 5.5 mm for its holder and 11 mm for the earbud and case. The displacement script, arm model, camera model and scoring tolerances stay unchanged. These tests address starting position variation. They do not establish robustness to different cameras, lighting distributions or physics.

The [exclusion file](../prior.json) stores earlier seeds and hashes of canonical layouts. The runner checks against upstream train, test and confirmation sets as well. Numbers can exceed the safe integer range in JavaScript. Read JSON results in Python to preserve seeds exactly.

The second draw excludes all 7,000 earlier cases. Trial 75 in the first draw motivated the third scan. The controller and the second manifest were frozen before trial 6365 returned. The additional [recovery replay](../results/recovery/) uses all 1,880 recovery cases from that earlier draw, so it is a retrospective diagnostic. The 30 [prior cases](../regressions.json) also remain separate. No diagnostic counts toward the 2,100 fresh starts.

Scores are descriptive. The balanced sample weights the five tasks equally. The full sample gives added weight to earbuds and letter recovery. [stats.py](../stats.py) checks every shard, verifies score diagnostics, and reports paired wins, losses and exact two-sided McNemar tests. Timings and image counts compare jointly successful runs. Timings are simulated execution times. The one-sided 95% Clopper–Pearson limits apply separately to individual task and condition cells. There is no adjustment for multiple comparisons.

## Replay the data

From the repository root, install Git and uv, then run `./setup.sh`. The script checks out one Git revision and uses the lockfile. It can bootstrap uv when Python with venv and pip is available. The Linux display backend requires the OSMesa system library, commonly supplied by `libosmesa6` on Ubuntu.

```sh
./setup.sh
source .venv/bin/activate
# For Linux machines without a display
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify.py
python check.py tests
python check.py one --index 4
python early.py one --index 75
```

On macOS, leave the two graphics environment variables unset. The original 1,996-byte letter failure reproduced on Linux and passed on macOS. Small floating point differences can change a contact sequence. The archived results always use Linux. The upstream tests run in an isolated copy with the 1,837-byte wrapper and include source inspection, blackout, stale views, sensor-only playback and a check that rendering does not change the simulation.

For a complete repeat, use `./reproduce.sh 8`. It reuses only the stored seed and protocol, confirms that the regenerated manifest matches, and writes the 6,300 new episodes to `runs/confirmation`. It resumes an interrupted run. Use `python early.py rerun --jobs 8` for the earlier draw. To generate a wholly new one, run the following with an unused path.

```sh
python duel.py freeze runs/new -n 150 --focus 300
python duel.py run runs/new --jobs 8
python stats.py --folder runs/new
python recheck.py run --jobs 8
python recheck.py check
python regress.py >runs/regression.json
```

A new experiment should have its own frozen policy and holdout before any tuning. The supplied plans are now public.

## How the videos were made

The five-task video takes the first shifted start of each task in the final shuffled manifest. Selection uses the manifest alone. The comparison film shows the old failures on trial 4552 and trial 75. Each clip comes from an instrumented Linux rerun checked against its separately scored result. The clips were rendered on macOS. They are simulator replays and provide no physical robot evidence. The same starting layout can yield different hand trajectories because the arms trigger the simulated interventions.

Each [NPZ recording](../evidence/) contains all RGB observations, camera IDs and request steps, all 14 commands at 500 Hz and a sample of joint and motion-capture poses every 20 ticks plus the final pose. A separate display model uses only those recorded poses to make the main view. The right panel shows the latest original sensor frame for each camera, held between requests. Its timestamp is when the policy acquired that image. Encoding the video is lossy. Use the arrays for pixel-level checks.

```sh
python -I playback.py
python -I playback.py --exact      # same Linux numerical environment
python physics.py                  # same Linux x86-64 environment and OSMesa
python capture.py check
python capture.py record --out runs/recording
python capture.py check --out runs/recording
python render.py --out runs/films
python report.py --portable runs/review.html
```

The isolated playback script imports NumPy and the Python standard library. It passes only the requested pixels into each generator and checks every command and termination step. The final build and the annotated equivalent produced identical action bytes on each tested platform. Against Linux recordings, the default tolerance is 1e−11. The exact option requires zero numerical difference.


[physics.py](../physics.py) runs the inverse check. It drives a new scene from each recording's commands and camera request times, without loading the policy. The recorded poses and images are only used for comparisons after the simulator has produced them. All eight [release recordings](../results/physics.json) and all eight [earlier recordings](../studies/two_scans/results/physics.json) matched exactly on Linux. This checks the command-to-motion path independently of the sensor-to-command test.
