# training/sim/campaign: Gazebo data collection and map-model training

The November 2026 campaign: random arenas in the team's Gazebo sim (csm-sim),
recorded, fused into map-model clouds, trained and graded against the real
KSC runs and the volleyball recordings. Findings and what to try next are in
[NEXT-APPROACHES.md](NEXT-APPROACHES.md).

December 2026 follow-up (Isaac Sim replays, real-ground copies, results and
what to try next): [isaac/README.md](isaac/README.md).

These scripts were run from `~/Documents/lanceDataSim/simdata/` and several
still hard-code that machine's paths (`~/Documents/Rocklabel/rocklabel`,
`~/Documents/lanceDataSim`, `~/Downloads/terrain-kinds-run`). Grep for
`expanduser` and `~/` and point them at your checkout before running.

Not in git: `data/` (sim runs, ~86 GB), `data-real/`, `experiments/` (weights)
and `runs/`. Ask for the checkpoints you need.

Main entry points:

- `sim_run.py`: random arena + scripted robot + recorder (system Python with rclpy;
  source the ROS workspace first). `--crowd N` picks the arena style.
- `collect.sh SET FIRST COUNT [workers]`: parallel collection into `data/<set>/`.
- `fuse.py`, `mapnet_sim.py`: recording to map-model input (rocklabel venv).
- `arms.sh` / `xarms.sh ARMS.txt`: one memory-capped training per line; the
  `arms-*.txt` files are the arms that were run.
- `real_eval.py`, `live_eval.py`, `vb_eval.py`, `summary.py`, `live_summary.py`: grading.
- `fixedobs.py`: labels for the arena's fixed column and rock divider.
- `dig.py`: craters and trenches by geometry, no training.

Needs the Pillow 12 fix in csm-sim's `csm_sim/terrain/preview.py` on Ubuntu 26.04.
