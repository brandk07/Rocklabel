# PointNet neighborhoods, scan history, and geometry features

Prepared 2026-09-21. Implementation and execution handoff; no training was
launched while writing this document.

## Objective and scope

Train using **Volleyball recordings only**, and evaluate transfer on the
**Lance competition recording**. Test smaller/adaptive neighborhoods, temporally
separated observations, and extra geometry features. Start with a controlled
24-configuration screen, then direct further training toward promising ideas.

The executing agent should implement the shared preprocessing, verify it,
generate datasets, launch the campaign, and report results. Keep deployment
checkpoints unchanged. Do not train on Lance points, labels, pseudo-labels, or
mined target negatives. Use Volleyball validation for checkpoint selection and
stored probability thresholds. If Lance results guide later configurations,
describe it as a repeatedly consulted development benchmark, not an untouched
final test set.

Read [AGENTS.md](../AGENTS.md). Its deployment-audit requirements take precedence
over historical claims in handoff/README.md and 03-training.md. This campaign
does not establish classifier/segmenter parity.

## 1. Verified repository state and data

| Area | Files |
|---|---|
| Config and profiles | rocklabel/config.py, rocklabel/profiles.py |
| Decode, poses, sweep assembly | rocklabel/recording/pipeline.py |
| Generation and neighborhoods | rocklabel/dataset/generate.py, rocklabel/dataset/neighborhoods.py |
| Cache, splits, engine, defaults | rocklabel/train/data.py, rocklabel/train/engine.py, rocklabel/train/__init__.py |
| Models and CLI | rocklabel/train/models.py, rocklabel/train/models_meta.py, rocklabel/train/cli.py |
| Live input history/scoring | rocklabel/live/pipeline.py, rocklabel/live/scoring.py |
| Evaluation | rocklabel/train/visual_audit.py, rocklabel/train/map_eval.py |
| Prior runner pattern | rocklabel/train/lance_campaign.py |

The existing full-sweep classifier dataset already assembles **0.05-second
windows**, keeping every fourth window. A raw input message is not necessarily
a full rotation. Select historical **assembled full sweeps**, not raw bursts.
Keep sweep assembly separate from historical selection: frame_window_s=30 would
merge everything in 30 seconds, which is not the proposed experiment.

Current defaults: radius 0.50 m, 256 input rows, minimum 20 real neighbors,
candidate voxel size 0.05 m, training clear-candidate keep probability 0.05.
dx/dy are candidate-relative; dz is relative to the **entire ball's minimum z
before sampling**. Intensity is stored but excluded from geometry-only models.
Newer samples store query height at channel 4. PointNetQZ already consumes it;
this is different from a fitted-ground-plane feature. Plain PointNet uses
counts for padding masks, not as an explicit learned scalar.

Use the eleven recordings **VolleyBallTest2.reslam through
VolleyBallTest12.reslam**, matching the historical classifier dataset. Keep
VB13 out of the initial screen; adding it later is a separate data ablation.

Verified current paths:

~~~text
recordings/volleyball/reslam/VolleyBallTest<N>.reslam.mcap
labels/volleyball/VolleyBallTest<N>.reslam.labels.json
datasets/full-sweep/volleyball/manifest.json
training/caches/full-sweep/meta.json

recordings/archive/misc/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.mcap
labels/archive/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.labels.json
datasets/lance_arena_eval/manifest.json
training/experiments/deploy/cls-stray/trainall/best.pt
~~~

All eleven Volleyball recording/label pairs, the Lance pair, and reference
checkpoint existed when checked. The Volleyball manifest contains **stale
recording/label paths**, and its cache contains historical dataset paths.
Resolve to current locations above and save hashes in the campaign manifest.

Inspect pinned label leveling and coordinate frames. Never independently
re-level clouds into a frame different from their labels. Old sampled
neighborhoods cannot reconstruct new radii/history: regenerate from recordings.
A reusable decoded sweep cache must retain timestamps, IDs, poses, and sufficient
geometry, rather than only the old 256-point samples.

## 2. Initial matrix: 24 configurations

Use vanilla PointNet, geometry-only inputs, and 256 rows throughout stage 1.
Cross six neighborhood policies with four histories:

| Neighborhood ID | Selection |
|---|---|
| fixed-r020 | Fixed 0.20 m radius |
| fixed-r030 | Fixed 0.30 m radius |
| fixed-r050 | Fixed 0.50 m radius; reference geometry |
| fixed-r075 | Fixed 0.75 m radius |
| adaptive-r020-r050-k256 | Radius 0.20–0.50 m, target 256 real points |
| adaptive-r020-r075-k256 | Radius 0.20–0.75 m, target 256 real points |

| History ID | Desired sweep ages, seconds |
|---|---|
| h1 | 0 |
| h3-4s | 0, 2, 4 |
| h5-8s | 0, 2, 4, 6, 8 |
| h5-30s | 0, 7.5, 15, 22.5, 30 |

Always include the current completed sweep. Select unique older sweeps at or
before each target timestamp, never future data. Record actual ages. Reject
substitutions beyond a documented tolerance (start at 0.10 s for uninterrupted
20 Hz input). Missing startup/gap slots remain missing; do not duplicate a sweep.

Use this deterministic temporal selection for the first matrix and measure
actual pose diversity and neighborhood support. Time separation does not
guarantee a new viewpoint when stationary. Pose-diverse selection is a follow-up:
prefer overlapping scans from different positions/view directions within age and
spacing limits. Predeclare its thresholds before comparison.

The fresh fixed-r050/h1 fit is the primary campaign baseline. Also evaluate the
historical deployed reference, clearly marking its different training provenance.

## 3. Required preprocessing implementation

### Adaptive radius

For each candidate, find distance dK to its Kth nearest usable point, then use
r = clip(dK, r_min, r_max). If fewer than K points exist inside r_max, use r_max.
Query the whole ball, including boundary ties with consistent numeric tolerance.

- Above 256 neighbors, sample uniformly without replacement from the whole ball.
  Taking just the nearest 256 would defeat minimum-radius context.
- With 20–255 neighbors, retain all and append repeat padding; preserve true
  count/mask. Below 20, mark unscorable as today.
- A bounded radius cannot guarantee 256 real points. Report shortfalls.
- Keep coordinates in meters; do not normalize balls to unit radius.
- Compute z minimum from the complete selected ball before sampling.
- Store selected radius and pre-sampling count as diagnostics. Supplying radius
  to the model head is a later ablation, keeping stage 1 geometry-only.

The minimum radius preserves edges/ground around a dense rock patch; the maximum
prevents collecting arbitrarily distant floor merely to fill the tensor.

### Candidates and support

Separate candidate creation from neighborhood support. In the initial matrix,
derive candidates from the **current sweep** with common anchor times, voxel
grid, labels, and deterministic negative selection across arms. History supplies
additional neighborhood points. This isolates input quality from adding
prediction locations and neural-network calls.

Report arm-specific rejected candidates. Include both common-candidate
diagnostics and coverage over the common opportunity set: unscorable candidates
must not disappear from the coverage denominator.

Later, test candidate centers from the accumulated cloud as a separate mode.
That can recover no-longer-visible surfaces but changes coverage and compute.
Track historical center age and label its own spatial position.

Start with concatenation and uniform sampling across selected sweeps. Log
duplicate spatial support. Fine voxel deduplication (e.g. 1–2 cm) and
scan-balanced sampling are follow-ups, not silent differences between arms.
Distinguish measured-point counts from occupied-voxel counts.

### Shared data contract

Use one causal history/sampling implementation for generation, offline
evaluation, and live scoring. Preserve acquisition time and source sweep ID;
retain poses/origins where needed. Transform each sweep with its own pose.
Reset history on recording/pose reset and replay seek; never mix frames.

Use a consistent current-pose operational crop with adequate boundary context.
Keep center restrictions separate from context clipping. Audit stored label
z-bands, some of which are narrow; record their training effect and do not use
them to narrow primary Lance evaluation.

The live full-resolution history currently retains at most 5 seconds / 512
batches. Implement a bounded full-sweep/keyframe buffer for spaced 30-second
history, rather than saving every raw batch. Input history is separate from
persistent **prediction** accumulation.

Add validated config fields for radius policy/bounds/K, historical selection,
age tolerance, and feature schema. The config loader rejects unknown fields;
YAML alone cannot enable new behavior. Include all fields plus preprocessing
version in dataset hashes, caches, checkpoints, resume checks, and loading.
Keep explicit legacy defaults for old models.

Do not alter historical named-profile overrides or silently rename old
feature-based runs. FEATURES, query-height position, export signatures, and
augmentation assume layouts: version/extend deliberately. Preserve diagnostics
and source provenance through cache construction.

## 4. Validation and training controls

Volleyball is the source training/validation domain; Lance is external
evaluation. “Test” in a Volleyball filename is simply part of its name.

Freeze a recording-level split for the screen:

- Validation: VolleyBallTest4.reslam and VolleyBallTest6.reslam.
- Training: the other nine recordings in VB2–VB12.

Save IDs and reuse the split across all arms/seeds. This is a proposed campaign
split, not an existing CLI flag. The current engine uses temporal validation
within recordings: implement explicit validation-run support in the
split/engine/runner. Do not accidentally train on validation recordings because
they share a cache. Select epochs and stored thresholds only on Volleyball.

Whole-recording validation avoids shared historical scans across split edges.
If instead using temporal splits, assert disjoint source sweep IDs across
train/validation. The default 2-second gap is insufficient for 30-second history.
A common gap of at least 32 seconds across all arms is a conservative alternative,
but can empty short recordings: inspect retained counts, never silently relax
it. No future points may enter new ground/normal estimates. Document inherited
offline SLAM/leveling dependence on future observations; recorded-pose replay
does not establish fully causal SLAM performance.

Freeze these starting settings, based on prior classifier campaigns:

~~~text
model=pointnet; features=dx,dy,dz; T-Nets off
epochs=60; patience=15; batch=256
lr=0.001; weight_decay=0.0001
augmentation enabled; aug_thin_min=0.5
aug_stray_frac=0.05; aug_stray_reach=1.0; aug_phantom_frac=0
screen seed=42; confirmation seeds=43,44
~~~

Save every resolved default, including dropout, loss weighting, and scheduler.
Inspect stray augmentation with small radii: synthetic points may leave the
selected ball. Keep current behavior fixed during stage 1 and record it;
radius-aware augmentation changes require a paired control.

Use identical anchors: every fourth completed 0.05-second sweep. Retain
intervening sweeps for history. Longer history must not reduce anchor count.
Use separate deterministic RNGs for candidate selection and point sampling so
changing ball size does not perturb later negatives.

Preserve natural incomplete startup history. If using extra history dropout,
predeclare its rate, apply it consistently to history arms, and save the policy.
Do not add it halfway through the campaign.

Stage 1 means **24 configurations / 24 seed-42 fits**, not 24 full LORO suites.
Repeat baseline and a diverse shortlist with seeds 43/44 before claiming robust
gains; repeat all arms if affordable. Later all-Volleyball finalist fits need a
documented Volleyball-only epoch/threshold protocol, never Lance selection.

## 5. Feature follow-ups

On two complementary promising configurations, compare each addition against
its own geometry-only control, then combine successful features.

| Arm | Requirements |
|---|---|
| Query height | Existing pointnet_qz; candidate z minus ball minimum; verify channel 4. |
| Ground heights | Point and candidate signed height above a robust ground plane, plus confidence/validity. Initially keep original xyz to isolate the addition. |
| Normals | Estimate once per support cloud/region, orient consistently, attach confidence/validity, reuse across neighborhoods. |
| Age | Nonnegative elapsed seconds per point, divided by a fixed 30 seconds across runs; preserve through sampling/padding. Useful on history arms. |
| Radius metadata | Add effective radius to the head on adaptive configurations. |
| Combination | Combine helpful geometry features and age, retaining individual controls. |

Fit ground over a wider floor-containing region, not just the rock patch.
Avoid walls/ceilings; specify fit/support thresholds and finite invalid fallbacks.
Estimate normals at a documented physical scale independent of classifier radius.
Sparse/edge neighborhoods must not produce confidently invalid normals.

Rotate normals with xyz augmentation. Transform/recompute plane features under
tilt/noise. Invalidate or recompute features on synthetic stray points. Keep age
attached to the sampled point. Test feature/geometry consistency before training.

Later options: adaptive K=128, small-plus-large context, pose-selected history,
scan-balanced sampling, fine deduplication, and accumulated-cloud candidates.
They are not prerequisites to completing the first matrix.

## 6. Environment, preparation, and launch

Work from repository root. A .venv exists. Inspect before reinstalling anything:

~~~bash
.venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA")'
nvidia-smi
.venv/bin/python -m rocklabel.cli generate --help
.venv/bin/python -m rocklabel.train.cli train --help
.venv/bin/python -m rocklabel.train.cli visual-audit --help
~~~

If dependencies are missing, install extras with the existing environment:

~~~bash
.venv/bin/python -m pip install -e '.[train,dev]'
~~~

Preserve a working GPU PyTorch build. Check active jobs/free disk and do not
interrupt other work. Begin with one trainer per GPU. Measure generation time,
cache size, peak RAM/VRAM, and fit duration during pilots.

Use isolated outputs:

~~~text
training/reports/neighborhood-history-v1/
datasets/neighborhood-history-v1/<arm>/
training/caches/neighborhood-history-v1/<arm>/
training/experiments/neighborhood-history-v1/<arm>/seed-<seed>/
~~~

Implement a resumable runner, e.g. rocklabel/train/neighborhood_campaign.py.
This is a **proposed interface to implement**, not currently available commands:

~~~bash
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase preflight
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase prepare
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase smoke
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase train --seed 42
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase evaluate --seed 42
.venv/bin/python -m rocklabel.train.neighborhood_campaign --phase summarize
~~~

Print an exact dry-run plan. Save resolved configs, source revision plus dirty
patch/source hashes, input hashes, split IDs, preprocessing versions, per-job
logs, and atomic status. Resume compatible jobs; reject incompatible caches.
Prioritize baseline and informative pairs. Do not reuse old runner paths, arm
lists, or expired deadlines.

After implementing new config fields and creating an arm YAML, the existing
generator/cache CLI can be reused. Example for **one** recording/arm:

~~~bash
.venv/bin/python -m rocklabel.cli generate \
  recordings/volleyball/reslam/VolleyBallTest4.reslam.mcap \
  --labels labels/volleyball/VolleyBallTest4.reslam.labels.json \
  --profile full-sweep \
  --config training/reports/neighborhood-history-v1/configs/fixed-r050__h1.yaml \
  --out datasets/neighborhood-history-v1/fixed-r050__h1

.venv/bin/python -m rocklabel.train.cli cache \
  --datasets datasets/neighborhood-history-v1/fixed-r050__h1 \
  --cache-dir training/caches/neighborhood-history-v1/fixed-r050__h1
~~~

The YAML must exist first. The runner must generate **all eleven recordings**
into that arm's dataset before the full cache/training step, and repeat for
every arm. A one-recording cache is only a generation smoke check.

Profile overrides apply after YAML for fields owned by the profile. Verify
resolved manifests: 0.05-second sweeps, stride 4, intended new policy. Give
different arms distinct hashes. Never pool all configurations as one homogeneous
cache. Generate only classifier artifacts where practical.

An existing CLI smoke-training command, before new validation-run support:

~~~bash
.venv/bin/python -m rocklabel.train.cli train \
  --model pointnet --features dx dy dz --test-run all \
  --cache-dir training/caches/neighborhood-history-v1/fixed-r050__h1 \
  --runs-root training/experiments/neighborhood-history-v1/smoke/seed-42 \
  --epochs 2 --patience 2 --batch 256 --seed 42 --device cuda \
  --aug-stray-frac 0.05 --aug-thin-min 0.5 --aug-phantom-frac 0
~~~

This uses existing temporal validation and is only a no-history plumbing check.
It is not the main campaign split. --test-run all includes every cache recording
in the engine's training/validation pool; it does **not** test on Lance.
The main runner must implement explicit validation recordings and evaluate Lance
separately. Keep smoke output separate from full fits.

Before bulk generation, test one recording through all neighborhood/history
policies, then tiny baseline and longest-history adaptive fits. Verify
offline/live inputs and evaluation dispatch before spending the full GPU budget.

## 7. Lance evaluation must understand the new inputs

Do not score new models against the old single-sweep fixed-radius Lance cache.
Replay with each checkpoint's own history/radius/feature contract. Adapt the
audit path: it currently assembles shared scan windows, and its prediction-map
accumulation duration is **not** model input-history duration.

Decode once where practical, but feed each model its own support cloud with a
common current-sweep anchor/candidate timeline. Ingest history even if scoring
stride >1. Selected audit intervals need up to 30 seconds of preceding causal
warm-up; warm-up predictions are not scored in the interval. Also test true
recording startup with empty history. Do not reset history at each five-second
prediction-map bucket.

After adapting the audit, use this existing CLI template, substituting real
values for NEW_CHECKPOINT and AUDIT_ARM_SEED:

~~~bash
.venv/bin/python -m rocklabel.train.cli visual-audit \
  recordings/archive/misc/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.mcap \
  --labels labels/archive/lance_raw_data_2026_05_20-12_50_53_0.lidar.noselfhits.labels.json \
  --model-a training/experiments/deploy/cls-stray/trainall/best.pt \
  --model-b NEW_CHECKPOINT \
  --out training/reports/neighborhood-history-v1/AUDIT_ARM_SEED \
  --floor-band -0.10 0.60 --max-range 8 \
  --stride 10 --accum-seconds 5 --candidates-per-rock 3 \
  --cell 0.10 --device cuda --batch 256
~~~

Use the full operational floor band for primary results; narrow crops are
diagnostic only. Read summary.md, per-rock.csv, and **every selected image in
cases/** before interpreting results. Pair arms with the fresh campaign baseline
as well as the historical reference. Use common intervals and visibility
denominators independent of model success. Add whole-recording evaluation for
finalists, beyond selected visual cases.

Report:

- Per-physical-rock coverage, completeness, persistent misses, fragmentation,
  and false detections; equal rock weight, not repeated-sighting weight.
- Shared 0.10 m ground-cell reduction, with exact probability aggregation and
  prediction-map retention/update rules recorded and consistent.
- Stored-threshold behavior separately from equal-false-positive sweeps.
  Lance-tuned sweep thresholds are diagnostic/oracle values, not deployable
  thresholds. PR-AUC alone is insufficient.
- Startup 0–4 s, partial history 4–30 s, mature history >30 s; also stratify by
  actual local scan support, density, range, and pose diversity.
- Unscorable candidates, counts, radii, fraction at bounds, shortfalls below K,
  spatial duplication, and actual scan ages.
- Alignment diagnostics: local surface thickness and double surfaces around
  floor/rocks. Prior clean SLAM motivates the test but does not replace it.
- End-to-end p50/p95 latency, throughput, CPU/RAM/VRAM, preprocessing versus
  network time, candidate counts, and dropped/late work.

The live scorer caps the support cloud at 60,000 points before neighborhood
construction, and candidates at 5,000. Instrument these: adding history then
globally discarding most points may erase the benefit. Keep candidate budgets
fixed for controlled comparisons, avoid unnecessary global subsampling, and
record any bounded spatial sampling policy. Fixed 256-row inputs preserve
roughly per-candidate network cost, not necessarily total pipeline cost.

## 8. Verification and completion criteria

Add meaningful tests for:

1. Adaptive bounds, shortfalls, ties, physical scale, masks, deterministic sampling.
2. Causal unique history selection, startup/gaps/resets, source-sweep split separation.
3. Fixed-0.50 m/no-history preprocessing parity and old checkpoint loading.
4. Generation versus replay/live equivalence at identical anchors/seeds,
   including query height and the full-ball z reference.
5. Feature/cache/checkpoint round trips, augmentation alignment, finite fit
   failures, and incompatible-cache rejection.
6. Audit warm-up, per-checkpoint policy dispatch, stable denominators when an
   arm cannot score a candidate.

Run relevant existing tests, including tests/test_train.py,
tests/test_live_accum.py, and neighborhood/audit tests found with rg --files tests.

Before full training, confirm:

- Input paths/frames checked; provenance saved.
- Shared implementation complete; focused tests passing.
- Split frozen; no source-sweep leakage.
- Config/cache hashes verified; support/counts/history occupancy inspected.
- Baseline and adaptive-history smoke fits plus Lance replay completed.
- Audit demonstrably applies checkpoint input contracts.
- Dry-run plan enumerates all 24 fits and exact configs/commands/output paths.
- Pilot runtime/disk/memory are acceptable; empty or degenerate arms fail visibly.

Produce reproducible manifests, machine-readable comparison tables, complete
logs/checkpoints, and training/reports/neighborhood-history-v1/summary.md.
Record exact commands, failed/missing runs, visual inspection, and which changes
helped which rocks at what false-detection/latency cost.

Recommend follow-ups using repeated evidence. Do not promote a lucky seed or an
apparent improvement explained by a changed evaluation population. If nothing
improves, say so and retain the baseline. Write a short handoff result linking
artifacts so future resource allocation follows the evidence.

