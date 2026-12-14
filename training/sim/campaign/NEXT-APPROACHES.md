# Rock / crater / trench detection: what to try next

**Update, 13 December 2026:** two of the ideas below were tried (a more
realistic lidar in Isaac Sim, and rebuilding a real arena run in the simulator
with made-up rocks added). Results and the next steps that follow from them are
in [isaac/README.md](isaac/README.md).

Written 16 November 2026 as research only; later the same day about thirty
models were trained and graded. The results are in "Status at the end of 16
November" below, which overrides the older text where they disagree. Sources
for the research part: the previous agent's full session, the September
map-model reports, the model and simulator code, and one measurement on the
competition recording.

"Arena score" below is rock coverage on the real 20 May competition map at
1000 / 500 / 200 / 100 wrongly-claimed cells, the same score the earlier
tables use.

## The short version

1. **Rocks are close to the limit of what our one real test can measure.**
   The best blind models score 0.77 / 0.74 / 0.68 / 0.64. A model that was
   shown the arena's own labels only reaches 0.81 / 0.80 / 0.80 / 0.79, and
   two seeds of one recipe differ by about 0.05. So a better network can show
   at most 0.03 to 0.15 on this test, and most of that is two objects: the low
   hump (rock 4, 0.25 covered) and the support column (rock 13, 0.40).
2. **Nobody has measured what the robot would actually get.** The models
   learned from every raw return stacked up. The replay through Lance feeds
   them the robot's own map, which keeps one point per 2 cm box and only adds
   points within 2.5 m. That has never been graded.
3. **Craters and trenches do not transfer, and the cause is visible in the
   training log.** Coverage of the one real crater peaked at 0.42 after two
   rounds of training and fell to zero by round seven, while the score on
   held-back simulated craters kept rising (0.59 to 0.87). The network is
   learning what a *simulated* crater looks like.
4. **The simulator's big gains came from matching how the map looks, not from
   terrain or data volume.** Capping returns per cell and adding stray returns
   and badly placed scans took the pilot set from 0.35 to 0.61. Twelve runs
   scored the same as thirty-two. Those noise settings were hand-picked
   ranges and were never fitted to real data.

My reading: the network is not the main limit for rocks. The limits are the
test, the mismatch with the robot's map, and how real the *ground* looks.
New architectures are still worth trying, but after the first two tracks,
otherwise we cannot tell whether they helped.

## Measured on 16 November (after the research above)

KSC run 2 (21 May) is now labelled (10 rocks plus the column) and stacked. No
model has seen it or been tuned on it.

- **Finished map: solved for rocks.** The three-seed sim-only model scores
  0.83 / 0.83 / 0.80 / 0.79 and marks 11 of 11 objects with 21 false cells.
  Every recent model lands within 0.02 of that, so the finished map cannot
  tell models apart any more.
- **Live (map as it grows) is where they are weak.** `live_eval.py` replays a
  run and records, per rock, when it first holds 30 returns ("seen") and when
  a fifth of its cells are first marked ("found").
  - Rocks first seen while driving are found in 1 to 5 seconds, up to 5.4 m
    away.
  - Rocks in view while the robot sat parked at the start of run 2 took 100 to
    145 seconds, until the robot began to move.
  - Cause: training maps always started at the beginning of a run and covered
    at least 21 seconds, and the simulated robot drives off within 1 to 20
    seconds. The model had never seen a map made from one spot, where a rock
    is one or two ring arcs.
- **Lance's 2.5 m limit costs range, thinning costs little.** With only
  returns within 2.5 m, far rocks are found at about 2.3 m and not at about
  5 m. Keeping one return per 2 cm box on top of that changed almost nothing.
  So the model can read a thinned map; what it needs is returns from further
  out, which is the case for the robot keeping a second grid.

Tools added in `~/Documents/lanceDataSim/simdata/`: `real_cloud.py` (stack and
level a real run, move labels into it), `real_eval.py` (finished-map score),
`live_eval.py` (live score), `firstsight.py` (training crops from short time
windows, `WINDOW_P=0.5`), `archs.py` (extra network designs), `xarms.sh`
(train then grade live, one job at a time). Round X1 (`arms-x1.txt`) trains
first-sight crops and four network designs.

### Status at the end of 16 November (read this first)

Everything below was measured on the two real competition runs. "Live" means
the map is scored as it grows, every 5 seconds; "finished" means the whole
run's map. `python3 live_summary.py` in `~/Documents/lanceDataSim/simdata`
prints the table these numbers come from.

**1. The network design is not the limit.** Five designs were trained on the
same data: half-width, standard, one level deeper, and two with newer block
types. The three that trained all land inside the spread between seeds of the
standard one (run 2 finished map 0.82 to 0.84 at 500 false cells; 11 of 11
rocks found live). Two did not train: the wide one and the newer-block one
ran out of graphics memory (another program held 0.7 GB of the card), and the
attention one blew up to not-a-number partway. None of this is worth
repeating.

**2. Changing which moments of a run the training crops come from did not
help either.** Short time windows, standing-still stretches, and three
settings of each: rocks in view while the robot sits parked at the start are
still marked only once it moves (about 100 s on run 2). The one seed that
looked better was luck: a plain seed with no change did the same. My view is
that this case does not matter in practice. A parked lidar draws one thin
line across a rock 2 to 4 m away, and once the robot moves every rock is
marked within 1 to 10 seconds, most at 2 to 5 m.

**3. Real arena data in training is the one thing that clearly helps.** Round
X3 trains on simulation plus one real run (30% of crops) and tests on the
other run, which the model never saw.

First seeds (finished map, rock coverage at 1000 / 500 / 200 / 100 false
cells; "plain" is the same recipe on simulation only, three seeds):

| Test run (never seen by the model) | Plain, three seeds | Simulation + the other real run |
|---|---|---|
| Run 1 | 0.72-0.75 / 0.69-0.72 / 0.63-0.65 / 0.56-0.59 | 0.78 / 0.76 / 0.72 / 0.69 |
| Run 2 | 0.83 / 0.82-0.83 / 0.80 / 0.76-0.78 | 0.84 / 0.84 / 0.82 / 0.81 |

- Run 1 gains 0.04 to 0.10 over the best plain seed, more than the 0.03
  spread between seeds, and passes the best blind result before today
  (0.77 / 0.74 / 0.68 / 0.64). The model shown run 1's own labels scores
  0.81 / 0.80 / 0.80 / 0.79, so most of the gap is closed.
- Run 2 was already near its ceiling; the gain is 0.01 to 0.03, and 0.08 at
  the tightest setting (50 false cells: 0.79 against 0.71).
- **Look at the pictures, not only the false-cell count.** At the usual 0.5
  threshold on run 2's finished map, the plain model does not mark the two
  low rocks at all (rocks 4 and 5, 12 cm and 6.5 cm tall) and marks half the
  column. The model trained with run 1 marks all eleven objects in full
  (coverage 0.79 against 0.62). It also scores 73 false cells against 25,
  but nearly all of those are a one-cell ring around real rocks: run 1's
  outlines were drawn wider than its rocks, so the model learned wider
  footprints than run 2's tighter outlines allow. Away from rocks it marks
  two small spots, fewer than the plain model. Compare
  `experiments/real/KSC2/x3-r1-s42.png` with `final-sim85-s42.png`. Live it
  holds about 70 "false" cells all run for the same reason, and raising the
  threshold to 0.7 barely changes that (62), so the ring is marked with
  confidence. At 0.93 it comes down to the plain model's level
  (44 on average against 38) while still covering more of each rock through
  the run (0.67 against 0.56) with a lower worst moment (68 against 104). If
  the wider footprint is unwanted, the clean fix is to tighten run 1's
  outlines and retrain.
- Where run 1's gain comes from (coverage per rock at 200 false cells): the
  support column 0.36-0.40 to 0.69, rock 11 from about 0.5 to 0.76, rock 8
  from about 0.6 to 0.80. The low hump (rock 4) stays at 0.27; no model
  marks it.
- The second seed of the run-1-trained model agrees on run 2 (0.85 / 0.85 /
  0.84 / 0.80, all eleven objects in full, same ring). The other seeds run
  tonight. Live rock timing is
  unchanged (11 of 11 and 11 of 12 found, same rocks late).


**4. What the false marks are, live.** On both runs the wrongly marked cells
jump to 70 to 115 in the first minutes after the robot starts driving, then
settle to about 25. Nine in ten are gone later: the cell held a few dozen
returns 5 to 30 cm above where the ground turned out to be, in a strip the
lidar had not properly seen yet. `experiments/live/look-KSC2-sim85.png` shows
where they are; `experiments/live/zoom-KSC2-215.png` shows the clearest case,
a line of too-high returns running beside the robot's path about half a metre
to one side.

No single cause explains them. Each of these was tested on run 2 by removing
it and replaying (average false marks over the run, 40 with nothing removed):

| What was removed or required | False marks, average | Worst moment | Rocks found | Cost |
|---|---|---|---|---|
| nothing | 40 | 107 | 11 of 11 | |
| returns within 0.8 m of the robot (its own body) | 37 | 95 | 11 of 11 | none |
| returns that later beams passed under | 40 | 97 | 11 of 11 | none |
| scans tilted over 1 degree against the finished map (cannot be known live) | 34 | 99 | 11 of 11 | none |
| scans tilted over 1 degree against the map so far (can run on the robot) | 33 | 95 | 11 of 11 | 15% of scans skipped, rocks 10 to 15 s later |
| a cell needs hits on 3 different seconds | 33 | 84 | 11 of 11 | small |
| a cell needs hits on 8 different seconds | 25 | 47 | 11 of 11 | rocks 10 to 20 s later |
| a cell needs 100 returns | 24 | 41 | 11 of 11 | rocks 30 to 40 s later |
| 8 seconds + scan check + 0.8 m body filter together | 25 | 39 | 11 of 11 | rocks 10 to 20 s later |

So the 8-second rule is the best single lever, with no training, and adding
the other two rules to it gains almost nothing. These runs scored every 15
seconds on one model (`final-sim85-s42`). On run 1 the 8-second rule
helps less (average 36 to 31, worst moment 117 to 70): there the false marks
build up over the first two minutes while the robot is still parked, which a
few seconds of waiting cannot remove. The picture
`experiments/live/look-LANCE-sim85.png` shows them: wall returns just inside
the arena outline, and clusters 0.6 to 2.8 m beside the parked robot that
appear between 40 and 100 s and are gone from the finished map. Something was
standing or moving there for a while, most likely people stepping away after
placing the robot. Those are not model mistakes; they are stale returns that
a raw stacked map never forgets. Lance's own map removes points it later sees
through, which is one more reason to grade its real output (step 3 below).

Two things measured on the way that matter for the simulator:

- The map does not bob up and down with the pose estimate: a scan's height
  sits within 0.4 cm of the finished map (worst 2.6 cm). No need to simulate
  that.
- Scans do tilt: 4% of real scans are tilted more than 1 degree against the
  finished map (worst 4.3 degrees), and nearly half of those come in
  stretches of 0.5 to 1.5 s, mostly as the robot starts to move. The
  simulator's noise had tilted scans only one at a time. Cloud variant `v5`
  (`fuse.random_noise5`) adds the stretches; three models on it train
  tonight (`x5-burst`). Since removing tilted scans only cut the false marks
  by a sixth, expect a small gain at best.

Tools: `live_look.py`, `zwobble.py`, and the `LIVE_...` switches listed at
the top of `live_eval.py`'s changes (`LIVE_PERSIST_S`, `LIVE_SCAN_CHECK`,
`LIVE_MIN_M`, `LIVE_MIN_RETURNS`, `LIVE_CARVE_CM`, `LIVE_DROP_TILT`).

**5. Craters and trenches by geometry, no training** (`dig.py`). The learned
three-kind model scored zero on the real crater. A plain rule finds it on
both runs: a cell is dug if it sits 5 cm below the middle height of the
ground within 3 m, and its patch would hold at least 3 cm of water if the
arena were flooded (so a slope running down to a wall does not count, a pit
with a rim does). Blank cells ringed by dug cells count as dug, because a pit
hides its own bottom from a low lidar.

- Run 1 (labelled): crater 91% covered and called a crater; the big trench
  64%, the thin trench 65%. Two extra patches, both in arena corners
  (1.2 m2 together), which may be real low ground.
- Run 2 (no dug labels): exactly one patch, the crater in the far corner you
  described, 9 cm deep with its bottom hidden. Live it is called at 360 s
  with the robot 1.6 m away; the robot later passes within 0.9 m.
- Live on run 1 the crater is called at 540 s with the robot 1.4 m away, and
  the two trenches with the robot 0.3 m and 0.2 m away, which fits the robot
  having dug them itself. Dug area called outside the labels stays under
  0.2 m2 for the first 14 minutes.
- Both craters were called at about 1.5 m. That is near the physical limit:
  a lidar 0.47 m off the ground cannot see the bottom of a 10 cm pit from
  more than about 2.3 m. An earlier warning would have to come from the
  blank strip a pit leaves behind its near rim, not from its depth.
- Telling a crater from a trench by shape is weak (a dug patch is a blob
  either way). The robot knows where it dug; that should decide "trench".
- Found on the way: the map model only keeps returns from 10 cm below the
  floor upward. Anything deeper is blank to it, which is part of why learned
  craters fail. Pictures: `experiments/dig/LANCE.png`, `KSC2.png`.

**6. Still running tonight, unattended** (services `xarms-x3` then
`xarms-x4`, log `queue-x3.log`, one job at a time, 17 GB cap; stop with
`systemctl --user stop xarms-x6 xarms-x4 xarms-x3`). In order:

- `x3-r1`, `x3-r2` seeds 42 to 44: sim + one real run, blind on the other;
- `x3-both`, `x3-all` seeds 42 to 44: sim + both runs, and with volleyball
  added (the candidates for the robot);
- `x3-long-s42`: the plain recipe trained four times longer;
- `x5-burst` seeds 42 to 44: the plain recipe on simulated clouds rebuilt
  with tilt bursts (point 4), and `x5-burst-all-s42` with all real data;
- round X6 (`arms-x6.txt`, service `xarms-x6`): sim + run 2 with 15% and
  50% real crops in place of 30%, with first-sight crops, on tilt-burst
  clouds, and the plain model fine-tuned on run 2 alone; all blind on run 1;
- `x4-beam`: two beam-channel models (`beam.py` is unverified since its last
  change, so a FAILED there means fix that file);
- last, three-seed ensembles of each recipe are graded (`...x3` rows).

### What to do next (for whoever picks this up)

1. **Pick the robot model.** Run `python3 live_summary.py x3`; the last two
   column groups are the finished-map scores (`experiments/real/<run>/<model>.json`
   has every budget). If the three `x3-r1` seeds (blind on run 2) and three
   `x3-r2` seeds (blind on run 1) both beat `final-sim85` at equal false-cell
   budgets by more than their own spread, as the first seeds do, put the
   `x3-allx3` ensemble on the robot: it is trained on everything, so it has
   no blind arena test left, and the two blind recipes are its evidence. Expect
   it to draw rocks one cell wider than the plain models do (see point 3);
   judge it in the replay by eye before trusting any false-cell count.
2. **Add the 8-second rule to the replay's marking step** and look at the
   live map. It is a few lines: a per-cell count of different seconds hit.
3. **Grade what the Lance replay really draws.** `live_eval.py`'s "thin" mode
   is a stand-in. Have `rocklabel lance-replay` write its marked cells per
   time step to a file and score that file with the same per-rock "seen /
   found" logic. Until that exists, every live number here is one step away
   from what you look at.
4. **Craters and trenches: build on `dig.py`, not on the three-kind model.**
   Make it run on the growing map (it recomputes from scratch now), label
   the run-2 crater and the court recordings with the newer labeller, and
   grade it live. Use the robot's own digging position for "trench". Only
   then compare against a learned model, and give that model a deeper height
   band first.
5. **Early false marks.** Read the three `x5-burst` seeds against
   `final-sim85-s42/43/44` in `live_summary.py` ("false mean", both runs).
   If they drop, rebuild every recipe on `@v5` clouds. Then find what the
   line of too-high returns beside the robot's path is: put those returns in
   the robot's own frame using the recording's transforms (the stacked cloud
   keeps positions only, no heading), and check whether Lance's own map,
   which removes points, shows them at all.
6. **Do not spend more on:** network designs, crop timing, parked-start
   detection, beam channels (unless `x4-beam` shows a clear gain).

## Track A: a better test (do first)

- **A1. Label a second real arena run.** KSC run 2 (21 May) is the other full
  competition run and is unlabelled; it becomes the test that never steers a
  decision. The 12 May and 14 May recordings are from the UCF arena, a
  different site, already stacked (38 million and 9.5 million returns); they
  are a useful third check once labelled.
- **A2. Score objects, not cells.** Found or missed per object, false objects
  per arena, split by size and height. Tighten outlines automatically to what
  stands above the ground (real outlines are drawn about 1.3 times too wide,
  which is why even a model that saw the labels stops at 0.80).
- **A3. Score first sight.** Replay each recording as the map grows and record
  how far away each rock was, and after how many seconds in view, when it was
  first found. This is the driving question, and it is what "I can see it in
  the scan" means.
- **A4. A fixed simulated test set with exact truth**, and a check of whether
  it ranks models the way the real sites do. The roughly 100 existing models
  already have real scores, so this needs no training. If the rankings agree,
  architecture searches can run on simulation; if not, every choice must be
  made on real data.
- **A5. Real trench truth from the robot's own record.** The competition
  recording holds the trencher, hopper and track signals. Where the trencher
  was down along the robot's path is a trench, at the right time. That fixes
  the labelling problem you described.

## Track B: train on what the robot will see

- **B1. Grade the replay-through-Lance output** against the arena labels.
- **B2. Pick the robot's input.** Either the robot keeps the model's own
  height grid from every return using Lance's position estimate (0.2 ms per
  scan, my recommendation), or the models are retrained on thinned maps like
  Lance's.
- **B3. Run Lance's real localiser inside the simulator while collecting.**
  The simulated robot has a motion sensor and the team's sim preset already
  starts perception. Position error, tilt and scan correction then come from
  the real code and not from a hand-made drift model.

## Track C: real ground with synthetic objects (my top pick for transfer)

- **C1. Cast synthetic rocks into real recordings.** Every stored real return
  knows which scan it came from and where the sensor was. Place a rock mesh on
  real ground; any real beam that would hit the rock first is moved onto the
  rock, and every other beam keeps its real return. Labels are exact, shadows
  and point density are physically right, and the ground, the noise and the
  position errors are all real. Craters follow by lowering the fitted ground
  and re-casting nearby beams.
  - A cruder version failed in September: real rocks' points pasted onto other
    floors, without beam logic, from 81 rocks. This differs in using correct
    occlusion and unlimited shapes.
  - Check for the builder: remove a rock from a simulated run, cast it back
    in, and compare with the true scan.
- **C2. Free real "not a rock" examples.** Any ground the robot's tracks
  rolled over in a real recording is clear. That gives thousands of real hard
  examples on dug-over ground from unlabelled runs with no human work.
- **C3. Self-training on the unlabelled arenas.** The model's confident calls
  become labels for a second model. Standard, but it can lock in its own
  mistakes, so it comes after C1 and C2.
- **C4. Pre-train on unlabelled real maps** (hide patches, predict them), then
  train on simulation. Cheap; modest expectation.

## Track D: give the network what a person uses

The input today is only a per-cell height histogram of everything ever seen.
It has no sense of time, of where the sensor was, or of shadows.

- **D1. Time and robot-knowledge channels.** Height when first seen against
  height now; where the trencher ran, where the hopper dumped, where the
  tracks went. A hole that was there before the robot arrived is a crater; a
  hole where the trencher ran is a trench. Today the model decides by shape
  and calls the real crater a trench.
  - Measured today on real clear ground (5 cm cells): the surface height moves
    by a median 2.8 cm between five-minute windows, and by more than 3 cm in
    46% of cells. Most of the blur is short-term (3.0 cm spread inside one
    window against 3.6 cm over the whole run), so this helps craters and
    trenches more than it cleans up rocks.
- **D2. Beam channels.** Per cell: how many beams passed over it against how
  many ended there, from how many directions it was seen, the closest range,
  and whether it sat in something's shadow. These are the shadow and
  "solid from every side" cues. Both real and simulated data already store
  the sensor position for every scan.
- **D3. Extra answers the simulator can grade for free.** Alongside the
  rock / crater / trench mask, make the network also output the bare ground
  height under everything and each object's height above it. That forces
  "sits on the ground" against "is the ground".
- **D4. Ground measured over several widths** (0.5, 1.5 and 3 m). The low hump
  is 13 cm high and 52 cm wide, which a single 1.5 m window cannot separate
  from a mound.

## Track E: different networks

Each one against today's network (a U-shaped convolutional network, 7.8
million weights, 2.5 cm cells, about 2 m of view), three seeds, on the Track A
test.

| | What | My expectation |
|---|---|---|
| E1 | Object head: predicts centres, size and height instead of only a per-cell mask | Good. Trains on finding each object and outputs what the planner needs |
| E2 | Pre-trained image network reading a shaded-relief picture of the map | Good for transfer. Pre-trained features overfit simulation less |
| E3 | Learned map-building: encode each scan with its beam geometry, write into a top-down memory with a learned update, decode | Highest effort and risk; best chance of earlier first sight |
| E4 | 3D sparse convolution over the stacked points | Modest. The ground is nearly a height field; installing the library on this machine may be a problem |
| E5 | Single-scan network on the 14-ring range image, several scans stacked | Low alone (one or two rings land on a rock at 2 m). Useful only as an early-warning partner |
| E6 | Wider-view or transformer network on the same input | Low for rocks (53 of 54 simulated rocks already found); may help walls and the column |

Not worth repeating: more runs of one arena style, brightness (measured, no
effect, and the simulator has none), averaging rotated views, tall mounds,
wide low rocks.

## Track F: measure the simulator instead of guessing

- **F1. A "which one is fake" network.** Train a small network to tell
  simulated map crops from real ones and look at what it relies on. That
  lists what is unrealistic, and its accuracy is a realism score to drive
  toward 50%. About an hour per round.
- **F2. Fit the noise to real data.** The flat volleyball floor and driven-over
  arena ground give the real height error by range and beam angle, the
  per-scan tilt error and the stray-return rate.
- **F3. Rebuild the 20 May arena in the simulator** and drive the recorded
  path, then compare the two maps cell by cell. Planned earlier, never done.
- **F4. Use real ground as simulator ground.** Height maps from the three
  arena days with rocks removed, flipped and warped. Roughness then comes
  from real tracks and trenching.
- **F5. Crater and trench shapes from the real ones** (six court craters,
  three court trenches, one arena crater: lopsided pits without rims), with
  much wider shape variety and early stopping judged on real data.

## Suggested order

Brandon judges the models by the live map in the Lance replay (answered 16
November), so Track B comes first: that view is the one input the models were
never trained on or graded on.

1. B1 and B2, then Track A (one to two days, little graphics-card time).
2. C1, C2, D1 and E1 together, compared with three seeds each.
3. E2, D2 or E3 depending on what the first-sight scores show; F1 and F2
   alongside.

Opus can build A2 to A5, B1, C2, D1, D4, E1, F1 and F2 from a written spec.
C1, D2 and E3 need the spec and the review done carefully; I would write
those specs today.

## Questions for you

1. Which view are you judging by (single scans, the live map in the Lance
   replay, or the final stacked map), and which mistake bothers you most?
2. On the robot, can the model keep its own grid from every return, or must
   it read the cardinal-perception map?
3. Should a steep, compacted mound count as an obstacle, or must it be told
   apart from a rock?
4. Can you spare about an hour to confirm proposed labels on the 12 May and
   14 May recordings?
5. Are the raw court recordings (the four scans with craters and trenches)
   available to copy here? Only their finished maps are on this machine.
