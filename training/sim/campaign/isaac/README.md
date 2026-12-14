# training/sim/campaign/isaac: Isaac Sim replays and real-ground copies

December 2026 follow-up to the November Gazebo campaign
([../README.md](../README.md), [../NEXT-APPROACHES.md](../NEXT-APPROACHES.md)).
The question was whether a more realistic simulator would give a better rock
detector, and later a camera to go with the lidar.

Read the November notes first. Everything here uses the same map network, the
same training recipe and the same grading as that campaign.

## Short version

1. **Isaac Sim 6.2 (NVIDIA's simulator) runs on an 8 GB graphics card.** It
   gives the SICK multiScan136 lidar with its real beam pattern, and a camera
   with colour, distance, surface direction and a label for every pixel.
2. **A better lidar model alone changed nothing.** Replaying Gazebo runs
   through Isaac's lidar and training on that tied with Gazebo's own lidar.
3. **Real ground helped a little.** Rebuilding a real competition run in Isaac
   (its real ground and real robot path) and adding made-up rocks to it gave
   0.67 on the blind real test, against 0.64 for the best Gazebo-only networks.
   It needs no real labels. It is still short of training on the real run
   itself (0.72).

All scores below are "coverage at 200": the average share of each real rock's
visible surface that the network marks, at the cut-off that lets it wrongly
mark 200 of the map's 10 cm squares. The other columns allow 1000, 500 or 100.
The test is competition run 1 (20 May, called LANCE in the code), which no
network in these tables was trained on.

## What was built

Scripts were run from `~/Documents/lanceDataSim/simdata/isaac/` and hard-code
that machine's paths, like the rest of the campaign folder.

| File | What it does |
|---|---|
| `trial.py` | Stand-alone test scene (bumpy arena, pit, trench, five rocks, lidar and camera). Used to check Isaac Sim starts and fits in 8 GB. |
| `replay.py` | Rebuilds a saved Gazebo run, or a real-ground copy, in Isaac Sim and records the lidar (and optionally cameras) along the saved robot path. Writes `RUN/isaac/raw.npz` in the same layout as Gazebo's `raw.npz`, so `fuse.py` and training read it unchanged. |
| `detail.py` | Fine ground detail Gazebo lacks: track marks, boot prints, cracked crust, clods. Used by `replay.py` unless `--plain`. |
| `gallery.py` | Builds a viewer page of a replay: robot camera, corner camera and lidar side by side with a time slider. |
| `batch.sh` | Replays the first N runs of a Gazebo set, lidar only, and makes a twin set `SET-isaac` that `mapnet_sim.py` trains from. |
| `twin_prep.py` | Turns a real recording (a stacked cloud in `data-real/`) into a run folder: the real ground as a 2.5 cm height map and the real robot path with heading. |
| `twin_dress.py` | Adds made-up flat-faced rocks, rimless pits and trenches to that ground, only where the robot does not drive during the replayed stretch and the real lidar was looking. Writes labels and a mask of ground that is a guess. |
| `twin_cloud.py` | Stacks a replay into a cloud. One form writes `data-real/NAME.npz` for `real_eval.py`; `--train` writes a training map that `SIM:<set>:<n>@v2` picks up. |
| `twin_batch.sh` | Does dress, replay and stack for copies FIRST..LAST, two at a time. |
| `twin_arms.sh` | Trains each line of an arms file, then grades it on run 1's finished map. |

Changed outside this folder: `../mapnet_sim.py` now reads the `ignore.npz`
written next to a copy's training map and gives those squares no loss (function
`_twin_ignore`). With `TWIN_REAL=ignore` the real rocks of the copied run are
left unknown too, so only made-up rocks teach "rock".

Arms files: `../arms-i1-gazebo.txt`, `../arms-i1-isaac.txt` (lidar comparison),
`../arms-t1.txt` (real-ground copies).

### Running Isaac Sim

Isaac Sim 6.2 is in a Python 3.12 environment at `~/isaacsim-trial/env` (about
25 GB). Start anything with the Isaac Python, from that folder:

    cd ~/isaacsim-trial
    OMNI_KIT_ACCEPT_EULA=YES ./env/bin/python ~/Documents/lanceDataSim/simdata/isaac/replay.py RUN_DIR [options]

- Setting `OMNI_KIT_ACCEPT_EULA=YES` accepts NVIDIA's Omniverse licence. The
  machine's owner approved that for this work; ask before doing it elsewhere.
- NVIDIA's own compatibility check says FAILED (it wants 10 GB of graphics
  memory and does not list Ubuntu 26.04). It runs anyway: lidar-only replay
  uses about 1.6 GB of graphics memory, with cameras about 3.4 GB.
- Each Isaac process needs about 10 to 12 GB of normal memory. Two at once fit
  in 30 GB only if nothing else big is running.
- The lidar returns nothing unless "motion BVH" is on in the app settings, and
  the built-in SICK multiScan136 returns nothing until its `minReflectance`
  setting is 0. Both are already handled in `replay.py`.
- Lidar data has to be read through a Replicator "Writer", not polled.
- An "IOMMU Enabled" popup can appear with `--gui`; it is harmless.
- Not tested: the RTX 3060 Ti desktop, robot physics inside Isaac.

Speed on the laptop (RTX 2000 Ada, 8 GB): lidar-only replay of a Gazebo run
with fine ground is about 1.8 times slower than real time; a real-ground copy
(`--plain --bare --up 1`) is about real time; with two cameras a 4-minute run
takes about 32 minutes.

## Experiment 1: Isaac's lidar against Gazebo's, same scenes

The same 12 Gazebo mining runs (`mine-rough`), the same recipe (v2 clouds, 12
epochs, three seeds), only the lidar source changed. Scores are on run 1, from
the grading done during training.

| Lidar | @1000 | @500 | @200 | @100 |
|---|---|---|---|---|
| Gazebo (even grid) | 0.68 | 0.60 | 0.53 | 0.44 |
| Isaac (real beam pattern, fine ground) | 0.66 | 0.60 | 0.52 | 0.46 |

A tie: single trainings of this small recipe differ by about 0.05.

Why, as far as the checks went: the network never sees single scans. It reads
a stacked height map in 2.5 cm squares, so the beam pattern is invisible to it.
Throwing away 29 of every 30 points of the real test map changed no score. The
rock and crater shapes were still Gazebo's.

Checks made on the real test map with no training (the one-off scripts were
not kept; the numbers are):

- About two thirds of a sim-trained network's wrong squares sit on real walls
  and on real soil lumps taller than 8 cm.
- The two rocks it misses are the low hump (rock 4, 62 cm wide, 13 cm tall)
  and the support column (rock 13).
- Real rocks are about twice as wide as the sim's (median 48 cm against 25 cm)
  and cover 8.4% of the arena against 0.6%. Shrinking the real rocks to the
  sim's size gained at most 0.05, so size is not the main gap.

## Experiment 2: real-ground copies

The idea: stop inventing the ground. Take a real competition run, rebuild its
ground and robot path in Isaac, and add made-up rocks to it. Run 2 (21 May,
`KSC2`) was copied; run 1 stays the blind test.

**Does the copy look real to a network?** Yes where the ground was measured.
On ground the real lidar hit at least 100 times per square, three Gazebo-trained
networks score the same on the real map and on the copy (0.75 against 0.75 at
200, and 18 against 19 wrong squares at the default cut-off). Where the robot
sat parked or never looked, the copied ground is a guess and networks see false
rocks there (about 100 wrong squares over the whole arena against 25). Those
squares are masked out of training.

![Real map, copy, and dressed copy](real-vs-copy.png)

**The training set.** 40 copies, each a 150 to 300 second stretch of run 2
with 5 to 10 made-up rocks (284 in total, 13 pits). It took 2.2 hours to make,
two replays at a time, and 10 GB of disk.

**Results on run 1's finished map** (`real_eval.py LANCE`, three seeds each,
24 epochs; per-seed files in `results/run1-finished-map/`):

| Trained on | @1000 | @500 | @200 | @100 | Wrong squares at default cut-off |
|---|---|---|---|---|---|
| 85 Gazebo runs (`final-sim85`, November's best sim-only) | 0.74 | 0.71 | 0.64 | 0.58 | 34 |
| 40 copies alone (`t1-twin40`) | 0.76 | 0.74 | 0.67 | 0.61 | 65 |
| 85 Gazebo runs + 40 copies (`t1-sim85+twin40`) | 0.77 | 0.74 | 0.67 | 0.62 | 27 |
| Same, real rocks of run 2 left unknown (`...-madeup`) | 0.77 | 0.72 | 0.67 | 0.62 | 10 |
| 85 Gazebo runs + real run 2 itself (`x3-r2`, November) | 0.79 | 0.77 | 0.72 | 0.70 | 26 |

Seeds of one recipe differ by about 0.01 at 200, so the gain of 0.03 is real
but small. It closes under half the gap to training on the real run.

What this says:

- The gain does not need real labels. With run 2's real rocks hidden, the
  made-up rocks on real ground do as well, with the fewest wrong squares.
- 40 short copies of one arena beat 85 Gazebo runs, and adding the Gazebo runs
  on top adds nothing at 200.
- The low hump (rock 4) is missed by every network here, about 0.2, including
  the one trained on real run 2.
- With copies alone and only made-up rocks teaching (`t1-twin40-madeup`, one
  seed) the score falls to 0.57, so on their own the made-up rocks are not
  enough: either the Gazebo runs or the real rocks have to be there too.

What fell short of the plan:

- No trenches were placed and only 13 pits. In any 5-minute stretch the robot
  drives over half the arena, and the rocks took the room that was left.
- All 40 copies share one arena and the same 11 real rocks in the same places.
- Trainings with all 125 maps need a 21 GB memory cap (`MEM_MAX=21G`); the
  default 14 GB cap stops them while loading.

### Real lidar errors, measured against the real ground

The copy gives a clean ground to compare real scans with. On run 2:

- Scan tilt errors: median 0.26 degrees, 4% over 1 degree. They come in wobbles
  about a second long (0.55 correlated after 1 s, gone after 10 s).
- Height scatter of single returns, after removing each scan's tilt: about
  0.45 cm within 2.5 m and 1.1 to 1.2 cm beyond.
- 0.64% of returns sit more than 8 cm above the ground, at a median of 12 cm.
- The real sensor returns about half the points the ideal model does.

The `v2` error model used for training has scatter that does not grow with
range, tilt errors that are mostly independent from scan to scan, and strays
at a median of 20 cm. It was not changed in this work.

## To reproduce

    PY=~/Documents/Rocklabel/rocklabel/.venv/bin/python
    cd ~/Documents/lanceDataSim/simdata
    $PY isaac/twin_prep.py KSC2 runs/twin-KSC2          # real ground + real path, once
    ./isaac/twin_batch.sh 0 39 2                        # 40 copies -> data/twin-ksc2/
    MEM_MAX=21G ./isaac/twin_arms.sh arms-t1.txt        # train and grade on run 1

Not in git: `data/twin-ksc2/` (training maps, 2.2 GB), `data/twin-ksc2-src/`
(dressed grounds and Isaac lidar, 7.7 GB), `runs/twin-KSC2/`, `data-real/`,
and the weights in `experiments/mapnet/t1-*` and `i1-*`.

## Where to go next (for whoever picks this up, human or agent)

Ordered by how much the evidence above points at them. None has been tried.

1. **Put made-up rocks into the real recording itself, not into a copy.**
   November's top idea (C1 in the notes) and now cheap: the copy already has
   the real path and ground. For each real return, test its ray against the
   made-up rock meshes; move the returns that hit, drop the ones the rock
   hides. Real lidar errors then come for free. The 0.05 gap between copies
   and the real run is most likely those errors plus the real rocks.
2. **Fit the error model to the measurements above** (tilt wobbles a second
   long, scatter that grows past 2.5 m, lower strays, half the returns). This
   needs no new replays: only restack the 40 saved replays with a new error
   model in `fuse.py` and retrain. About 15 minutes per training.
3. **Check the other direction.** Copy run 1, train on its copies, test on
   run 2. One arena and one direction is thin evidence. The November bar for
   that direction is 0.80 at 200 for Gazebo-only on run 2.
4. **Do copies help on top of real data?** The network on the robot is trained
   on real and simulated data together (it scores 0.80 on run 1, which it has
   seen, so that is not a blind score). The useful test is
   Gazebo + real run 2 + copies of run 2, against `x3-r2` (0.72), blind on
   run 1. If that does not move, copies are only a stand-in for real labels.
5. **Go after the low hump.** Every network misses it. Add low, wide, rounded
   rocks and half-buried slabs to `twin_dress.py`. November found low wide
   rocks in Gazebo did not help; it has not been tried on real ground.
6. **Free up room and stop the layout repeating.** Cut the real rocks out of
   the ground (fill from neighbours), then move them or leave them out, so
   each copy has a different layout. That also makes room for trenches and
   pits, which need shorter stretches or a rule that lets them sit on ground
   the robot crosses outside the replayed stretch.
7. **More real grounds.** The volleyball-court recordings have labelled rocks
   and can be copied with the same three scripts. Any new arena recording adds
   a ground even with no labels, since the `madeup` arm needs none.
8. **Craters and trenches.** Networks trained in Gazebo score zero on the real
   crater. Real ground has real craters in it, and `objects.json` in each copy
   records every made-up pit outline, so the copies can carry crater labels.
   This needs the crater output on the network and the real crater labels in
   `~/Downloads/terrain-kinds-run`.
9. **Camera.** `replay.py` can record colour, distance, surface direction and
   per-pixel labels along a real robot path on real ground. Blockers: no
   camera chosen, no real pictures to check the look against, and the copy's
   ground has no real texture. The surface-direction pictures are the training
   target for a "predict surface direction from the camera, feed it to the
   rock network" design.
10. **Fill guessed ground better** than a smooth patch, so it need not be
    masked: for example borrow texture from measured ground nearby.

Already ruled out, do not repeat without a new reason:

- Isaac's lidar or finer ground detail on Gazebo scenes (experiment 1).
- More or fewer points per square (no effect from 1x to 30x thinning).
- Making sim rocks bigger to match real sizes (at most +0.05); making them
  taller (hurts).
- The list at the end of the November notes: more runs of one arena style,
  brightness, tall mounds, network designs.

Traps:

- `rocklabel.train.mapnet.evaluate` does not apply a checkpoint's dropped
  channels; `real_eval.py` and the grading inside training do. Use those.
- The rock test tops out near 0.80 on run 1 (networks trained on run 1 itself
  score 0.81), so do not expect large rock gains from any simulator change.
- Grading copies of run 2 on run 2 is not a blind test.
