# Agent 4 — Synthetic training data from the Gazebo simulator

**Read [README.md](README.md) first**, plus `handoff/01-cleanup-RESULT.md` for where
things live and `handoff/03-training-RESULT.md` for how training is run.

**Start here: there is no simulated dataset yet.** This brief records what was
measured and built on 13 September 2026, and what still has to be written before a
training run is possible. Two of the four pieces exist; two do not. Read §1 before
planning anything — the obvious framing of this task is wrong.

---

## 1. The premise, corrected

The reason to do this is **not** "the model needs more data." Measured from the
caches and label files:

| | |
|---|---|
| Training samples in `full-sweep` | 94,519 (410,954 in `full-sweep-dense`) |
| **Distinct labelled rocks, all 11 recordings** | **69** |
| Their bounding radius | 0.11–0.34 m, median 0.23 |
| Venues | one |

Samples are plentiful. **Rocks are not.** 69 placements of what is almost certainly
the same handful of physical rocks, on one floor, is the bottleneck. A model with
that much exposure has had few chances to separate "what makes something a rock"
from "what makes *that* rock on *that* floor."

So the thing simulation is being bought for is **rock and terrain variety**, and any
plan that buys sample count instead has missed the point.

### The phantom-point idea is already implemented — do not rebuild it

Both of these exist in `rocklabel/train/engine.py` and are exposed as CLI flags:

- **`--aug-stray-frac`** (`_stray`) pushes real returns outward along their own line
  of sight and labels them clear. This is the `cls-stray` model that
  `CLAUDE.md` names as the benchmark.
- **`--aug-phantom-frac`** / `--aug-phantom-mode matched` (`_phantom_clumps`)
  replaces samples with a loose 3-D scatter with no flat base, labelled clear.

`_phantom_clumps` was measured on 4 September
(`training/reports/lance-review-2026-09-04/final-results.md`): false footprint area
**−5.6%**, mean 3-D attributed coverage **65.9% → 71.4%**, but several rocks reached
their coverage milestones later and rock 10 lost coverage. A modest, mixed result —
not a solved problem and not a nothing.

**What simulation would add is *where* in the pipeline phantoms appear.** Both
augmentations act on samples that have already been cut out, so they cannot teach
the candidate generator — by the time they run, a phantom clump has already become a
candidate. Injected into the raw sweep, the whole chain sees them in context.

**What it would not add is physics.** Gazebo's `gpu_lidar` is a ray caster whose only
noise model is gaussian on range (checked in
`/opt/ros/jazzy/opt/sdformat_vendor/share/sdformat14/1.9/lidar.sdf` — `noise.sdf`
offers nothing else). Grazing-incidence phantoms will still be injected by hand-written
code shaped by the 4 September measurements. Be honest about that in any write-up.

---

## 2. What was verified on this machine

All of this was run on 13 September 2026, headless, no display and no game controller.

- **The toolchain is already installed and correct.** Ubuntu 24.04, ROS 2 Jazzy,
  Gazebo Harmonic (`gz sim` 8.15.0) — the pairing `csm-sim`'s readme asks for. The
  package is already built at `~/lance-ws/install/csm_sim`.
- **The arena worlds load and step headless.**
  `gz sim -s -r -v 2 --iterations 200 ucf_arena.world` → exit 0.
- **The simulated LiDAR publishes headless.** 14 rings × 360 azimuth steps = 5,040
  points per rotation at 20 Hz, `frame_id` `lidar_link`.
- **Beam geometry already matches the real sensor.** Simulated elevations span
  −22.4°…+41.9° over 14 rings; the real multiScan spans −22.5°…+42° over 14. With the
  real `lance2` mount **80% of beams reach the ground** — consistent with the 35–37%
  measured on the rig once the mount is right (a naively levelled probe gives 36%).
- **rocklabel's ingest contract is already met.** `csm-sim`'s `lfd_scan_sim` node
  publishes on `/multiscan/lidar_scan`, which is rocklabel's built-in default
  `pointcloud_topic`. `ros2 bag record -s mcap` is available in Jazzy and writes the
  format `rocklabel label` reads.
- **Heightmap terrain works with the LiDAR.** A generated greyscale image produced
  real varying returns (2.26–4.65 m from a 2 m-high probe).
- **Generated rock meshes work.** Built, spawned, and hit by the robot's LiDAR.

### The range envelope — the number nobody had

A median rock (0.23 m) at increasing distance, one full rotation, real `lance2` mount:

| distance | returns in the 0.5 m candidate ball | returns on the rock itself |
|---|---:|---:|
| 1.0 m | 717 | 225 |
| 1.5 m | 216 | 71 |
| 2.0 m | 79 | 25 |
| 2.5 m | 30 | 20 |
| 3.0 m | 21 | 9 |
| 3.5 m | 12 | 2 |
| 4.0 m | 2 | 2 |
| 5.0 m + | 7 → 0 | 0 |

Real training data carries a **median of 55 returns** per rock candidate (18% carry
fewer than 30; the generator's floor is 20, below which no candidate exists at all).
That median sits at about **2.2 m**.

**Consequences you must design around:**

1. **The useful envelope is roughly 3 m.** Past 4 m a rock cannot become a candidate.
2. **A parked robot sees almost nothing.** From the centre of a 14 m arena with 40
   rocks, one sweep produced ≥20 returns on **3 of 40**. Driving is not optional —
   it is how the data gets made.
3. **Detail in rock meshes is wasted.** At 55 returns the model sees an outline and
   how the shape breaks the ground. This is why the generator writes plain STL and
   why downloading photogrammetry scans is the worse option. (48 public-domain rock
   models exist on Poly Haven if scanned geometry is ever wanted; they are coastal
   boulders, not competition cobbles, and would need heavy decimation.)

---

## 3. What is built

Both in `training/sim/`. Neither is wired to the CLI or the dashboard — that is
deliberate, see §6.

### `make_rocks.py` — procedural rock meshes ✅ verified

Builds a lumpy convex solid from random directions, squashes and spins it, sizes it
from the measured histogram using rocklabel's own bounding-radius definition, and
writes binary STL. Three form families keep shapes genuinely different:

| family | character | faces |
|---|---|---|
| `cobble` | rounded, near-equant | 136–274 |
| `angular` | sharp faceted shard | 16–38 |
| `slab` | flattened | 44–114 |

Checked over 600 rocks: radius 0.10–0.35 m, median **0.230** against the real
0.11–0.34, median **0.23**. `scatter()` places them with a minimum gap so two rocks
never merge into one candidate ball.

### `build_world.py` — a whole arena ✅ verified

```bash
python3 training/sim/build_world.py --out /tmp/arena --seed 7 --rocks 40 --with-robot
gz sim -s -r -v 1 /tmp/arena/arena.world
```

Writes terrain (a generated greyscale height image: berms, one or two craters,
regolith roughness), the rocks, the world, and **`rocks.json`** — per-rock id, mesh,
form, position, yaw, bounding radius, extent and z-range. That file is the ground
truth the label exporter in §4 consumes. Reseeded per run, so no two arenas share a
floor or a rock.

Verified: loads headless with the robot included, no errors, 80% of beams reach
ground, rocks appear in the returns at the ranges §2 predicts.

---

## 4. What you have to build

### 4a. An auto-driver

`/cmd_vel` is a plain ROS topic (see `assets/gz/ros_gz_bridge_config.yaml`), so no
controller is needed. Write a node that wanders the arena. **Make it pass within 3 m
of rocks** — a lawnmower pattern sized to the envelope beats a random walk. Robot
spawn pose is already randomised per launch in `sim_launch_utils.py`.

### 4b. Recording

```bash
ros2 bag record -s mcap -o <run> /multiscan/lidar_scan /tf /tf_static /clock
```

Then point rocklabel at the `.mcap`. Set `odom_frame` in a config file — the sim's
world frame is `gz_map`, with a static transform to `map` carrying the arena offset.
Run `rocklabel inspect <run>.mcap` first and use what it reports.

**Known wart:** `lfd_scan_sim` writes a field called `reflective`, which is not in
rocklabel's `_INTENSITY_NAMES` (`intensity`, `reflectivity`, `i`) — so intensity will
read as unavailable. Harmless: two sweeps already found the brightness channel earns
nothing. Do not "fix" it by renaming without checking that first.

### 4c. A label exporter

Convert `rocks.json` → rocklabel's schema v5 JSON (see `rocklabel/labels.py`, which is
short and readable). Per rock write a `box` (centre + full extents) or a `polygon`
(xy hull + `z_range`); `polygon` is closer to what a human labeller produces. Also
write the `arena` xy polygon and the `z_band` height slab — without them the negative
class is contaminated, which is the whole reason those fields exist.

**Verify by eye before generating anything:** open the recording in `rocklabel label`
and confirm the boxes sit on the points. Everything downstream depends on it.

### 4d. Phantom injection (optional, do it last)

A node between the simulator and the recorder that adds false returns on the shallow,
up-pointing rings. Shape it from the 4 September measurements: rings L0/L1/L2 at
29%/24%/12%, 96% on up-pointing beams, 85% reporting a range *shorter* than the two
neighbours in the same ring, all `echo == 0`, intensity indistinguishable from ground.
See `lance-arena-noise` notes and `rocklabel/live/filters.py`.

**Check it before trusting it:** a phantom-heavy simulated recording should trip the
existing `floating_keep_mask` at a rate close to the real arena's 86.5%. If it does
not, the model of them is wrong and it will teach the wrong lesson.

---

## 5. The training run, and when to stop

Generate with the **same profile as the real data** so the comparison is honest:

```bash
rocklabel generate <run>.mcap --profile full-sweep --out datasets/sim
```

Train three arms on identical settings and seeds:

1. real only (the control)
2. simulated only
3. simulated first, then fine-tuned on real

**Score on rocks actually found on the lance recording, not PR-AUC.** `CLAUDE.md` is
explicit about why: PR-AUC is rank-based and cannot see a confidence collapse, and
two reports on disk were misled by exactly that. The number to beat is
`training/experiments/deploy/cls-stray/trainall/best.pt`.

**Kill criterion.** If arm 3 does not beat that checkpoint on rocks found, simulation
is a test set and an ablation tool — not a training source. Write that down and stop;
do not go looking for a metric that makes it look better.

---

## 6. Gotchas

- **Three rocks are baked into the KSC arena mesh.** `rock-divider.dae` contains three
  separate rock nodes (`rock_round`, `rock_rough`, `rock5`, union extent 2.23 × 2.05 ×
  1.34 m) and is a *sub-link of the static arena model*, not separate models. If you
  use `artemis_arena.world` and label only the `<model name='rockN'>` entries, those
  three train as clear ground — precisely the contamination the `arena` polygon exists
  to prevent. The generated worlds in §3 avoid this entirely.
- **The shipped rock meshes are not competition-sized.** `rock-7`/`rock-8` are ~0.3 m
  (bounding radius 0.223 and 0.242 — dead on your median, and nowhere else);
  `rock-1`…`rock-6` are 0.78–2.23 m boulders. `ucf_arena.world` uses only the two small
  ones; `artemis_arena.world` uses only big ones.
- **One training job at a time on this GPU**, and Gazebo rendering competes with it.
  Schedule collection around training, not alongside.
- **`--pos-weight-cap 10` for the grid model** (`bev_cnn`), and *not* for the
  whole-frame segmenter — see `CLAUDE.md`.
- **Tests:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/ -q`. ROS's
  `launch_testing` plugin breaks collection otherwise.
- **Dashboard.** Nothing here is reachable from `rocklabel dash` yet, which by the
  project's own rule means it does not exist for Brandon. If any of this becomes a
  command, `rocklabel/dashboard/spec.py` and `inventory.py` must be updated in the
  same change, then `pytest tests/test_dashboard.py`.

---

## 7. Reproducing the measurements in this brief

```bash
# rock count and size distribution
python3 - <<'EOF'
import json, glob, numpy as np
rs = [r['radius'] for p in sorted(glob.glob('labels/volleyball/*.reslam.labels.json'))
      for r in json.load(open(p)).get('rocks', [])]
print(len(rs), np.min(rs), np.median(rs), np.max(rs))
EOF

# returns per rock candidate
python3 - <<'EOF'
import numpy as np, glob
c = np.concatenate([np.load(d + '/counts.npy') for d in glob.glob('training/caches/full-sweep/VolleyBall*')])
l = np.concatenate([np.load(d + '/labels.npy') for d in glob.glob('training/caches/full-sweep/VolleyBall*')])
print('rock median', np.median(c[l == 1]), '| <30:', f'{100 * np.mean(c[l == 1] < 30):.1f}%')
EOF
```

The range table in §2 comes from spawning `lance2` over a ground plane with one
median rock per distance band and counting returns inside a 0.5 m ball around each —
`build_world.py` plus a fixed rock list reproduces it.
