# training/sim — synthetic arenas for Gazebo

Tooling, not a shipped command: nothing here is wired to the CLI or the dashboard.

- `make_rocks.py` — procedural rock meshes, sized from the 69 rocks labelled across
  the volleyball recordings. Three form families (cobble, angular, slab), binary STL.
- `build_world.py` — a whole arena: generated heightmap terrain, scattered rocks, a
  `.world`, and `rocks.json` holding the ground truth for label export.

```bash
python3 training/sim/build_world.py --out /tmp/arena --seed 7 --rocks 40 --with-robot
gz sim -s -r -v 1 /tmp/arena/arena.world
```

Why it exists, what was measured, and what still has to be built before a training
run is possible: [`handoff/04-simulation.md`](../../handoff/04-simulation.md).
