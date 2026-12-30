# What could be compared

[Jiayi's main thread](https://x.com/Trinkle23897/status/2138156935421755597) listed six entries. [The follow-up](https://x.com/Trinkle23897/status/2138187184964256041) added three and described recreating their environments from code and videos. This release separates task completion on a common rig, runs in other authors' environments, and a narrower movement check. Scores across these groups cannot establish a single ranking.

## Shared simulator

[Brian's published entry](https://x.com/brianmuen/status/2137909981793927238) and the two RGB versions in [the release test](../results/match/) use the same [simulator revision](https://github.com/brian-muen/2265/tree/3887a7df8eb57c78dc201614e3feb0b73075d23f), input contract and scorer. Only here can we compare matched task completions directly. See the [measurement protocol](protocol.md).

## Other simulators

We generated fresh runs on the Linux VMs with 40 starts per task per condition. These smaller checks use each project’s sensors, dynamics, scorer and dependencies. Every score includes all starts. The [source pins](../peers/fetch.py), [native runner](../peers/run.py), [shift adapters](../peers/shifts.py) and [raw results](../results/native/) capture the differences.

| Implementation | Bytes under that project's convention | Standard | Shifted | Measurement |
|---|---:|---:|---:|---|
| [Zhao](https://x.com/zhao_vector/status/2137904726234841173) · [myjepa](https://github.com/HaochenZhao/myjepa) | 4,335 | 200/200 | 200/200 | Task ID and RGB. Move tray objects together by 5 mm. The cube goal moves with its start. |
| [lonietzzz](https://x.com/lonietzzz/status/2137836419649585368) · [5kb-robot](https://github.com/ziangit/5kb-robot) | 4,948 | 240/240 | 240/240 | Moving RGB and six conditions including a late push. Translate loose objects together by 5 mm. |
| [Jiufeng](https://x.com/jiufeng0924/status/2137950356445556751) · [code-to-jepa-without-nn](https://github.com/CoreSheep/code-to-jepa-without-nn) | 6,287 | 200/200 | 200/200 | Native RGB holdout with a wider square up to ±20 mm. The seat uses short-range magnetic assistance. |
| [Gao](https://x.com/GaoYipeng/status/2137851074891616600) · [v1.2](https://gaoypeng.github.io/code-solve-jepa/) | 4,918 | 200/200 | 200/200 | Task ID and overhead RGB. Use the project’s 1.5× stress range and match the standard conditions by seed. |
| [Jiaren](https://x.com/JiarenCai/status/2137975218140479567) · [original](https://github.com/copula-lab/intact-zero-hl/tree/6163712ea9c57bcf71b48c3b0063f58a51e15a58) | 5,099 | 200/200 | 166/200 | State and goals. Native shifts of 5 mm. |
| [Jiaren’s update](https://x.com/JiarenCai/status/2138189863606428038) · [revised](https://github.com/copula-lab/intact-zero-hl/tree/6d3aab1c63415b4f43f90dcffc9310c2437832cb) | 5,081 | 200/200 | 200/200 | Same starts and scorer as the original. |

Sizes count Zhao's vision, calibration and policy, lonietzzz’s brain and eye, Gao’s policy and calibration, and Jiaren's policy. Jiufeng's figure adds 4,430 bytes of base policy to 1,857 bytes of tracking code before `evaluate_reactive`. See also the [base robot project](https://github.com/ZhiyaoWen999/intact-zero-5kb) discussed [on X](https://x.com/WWWWzy3/status/2138188138774458509).

## Cheng and the other two additions

The recovered [Cheng program](https://x.com/cheng_zhenglin/status/2137841881212150237) is 999 bytes with SHA-256 `f34274748530ef92f6d8e7abdb5f6574bacd31a051ed377b9242795296385972`. It accepts point-cloud and motion callbacks plus mode parameters. Its source uses scikit-learn clustering. Those external interfaces do part of the work that this release puts in its RGB file. The 1,593-byte file is 594 bytes larger. The original full evaluator was unavailable, so this comparison cannot confirm a head-to-head task success rate against Cheng.

Each of 100 fresh starts per task has a translated copy. A hit means the observed approach moved with a 10 mm translation to within 2.5 mm. All programs used the same translation vectors. The targets, sensor modalities and observed points differ. A controller can track a shift and still drop an object. A controller can also approach a different valid grasp and miss this metric.

| Program | Within tolerance | What was measured |
|---|---:|---|
| Cheng · 999 B | 500/500 | First target or rescan after a push, with synthetic point clouds and reconstructed geometric callbacks |
| [Evan](https://x.com/Evan_THU/status/2137812814526099468) · [3,517 B](https://github.com/LinghaoChan/code2jepa) | 500/500 | State tuples, first descent or midpoint between cube grippers |
| [Tang](https://x.com/ZenghaoTang/status/2137949095679443322) · 4,868 B decoded | 460/500 | Synthetic masks, joints and task, then forward kinematics of the queued approach |
| Release · 1,593 B | 470/500 | First gripper closing below 50 mm on the RGB rig |
| Two scans · 1,596 B | 470/500 | Same RGB rig and measurement |
| Previous · 1,996 B | 469/500 | Same RGB rig and measurement |
| Brian · 2,265 B | 444/500 | Same RGB rig and measurement |

[Source probes](../results/probes/) · [Two-scan and baseline probes](../results/rig_probes/) · [Release probes](../results/release_probes/)

## Repeat the optional external checks

Use a separate extraction so that the archived logs remain intact. These scripts install and execute third-party code. They require Git, uv, a C++ toolchain, OSMesa and the individual projects’ assets. The basic local replay and the main benchmark do not require these additional projects.

```sh
./setup.sh
.venv/bin/python peers/fetch.py
bash peers/prepare-li.sh
mv results archived
mkdir results
for name in zhao gao lon li cai-old cai
do
    bash peers/runs.sh "$name" 8
done
for name in zhao gao lon
do
    bash peers/shifts.sh "$name" 8
done
uv venv --python 3.12 .probe-env
uv pip install --python .probe-env/bin/python numpy==2.6.0 scikit-learn==1.10.0
.probe-env/bin/python peers/probes.py results/probes 4
.venv/bin/python peers/release_probes.py 8
```

For the older rig probes, use the two-scan policy files and its prior list in a separate extraction before running `peers/rig_probes.py`. The Li runs archived here were split into two 200-row chunks, with independently prepared copies of the same project. Their plans were checked for equality. The per-project `runtime.txt` files give the measured dependency versions. When a post mirror is unavailable, the fetcher accepts local Cheng text or HTML and Tang's original JPEG via `--cheng` and `--tang`. It checks the recovered source hashes before saving. External sources remain the responsibility of their authors.
