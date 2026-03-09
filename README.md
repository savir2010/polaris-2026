# Polaris

Robot mapping and pathfinding from sensor data. Builds a 2D occupancy grid from a log (`data.csv`), then plans paths with A* or a reinforcement-learning pathfinder that keeps routes farther from obstacles (blind-safe).

## Contents

| File | Description |
|------|-------------|
| `map.py` | Loads `data.csv`, reconstructs robot path and obstacle grid, visualizes the map (e.g. `robot_map.png`). |
| `pathfinder.py` | A* pathfinder on the grid. Shortest path to any coordinate with 4-connected, 90° moves only. |
| `pathfinder_rl.py` | RL pathfinder that minimizes obstacle proximity (Q-learning + proximity penalty). Optional “safe” mode uses proximity-weighted A* with no training. |
| `data.csv` | Robot sensor log: `timestamp`, `front_dist`, `side_dist`, `angle`, `state` (FORWARD / PIVOT_LEFT / PIVOT_RIGHT). |

## Requirements

- Python 3
- `pandas`, `numpy`, `matplotlib`

```bash
pip install pandas numpy matplotlib
```

## Quick start

**1. Generate the map from sensor data**

```bash
python map.py
```

Produces `robot_map.png` (path + obstacles). Uses `data.csv` in the current directory.

**2. Shortest path to a goal (A*)**

```bash
python pathfinder.py <goal_x> <goal_y>
```

Example (coordinates in cm):

```bash
python pathfinder.py 150 300
```

Optional: `--start-x`, `--start-y`, `--data`, `--obstacle-threshold`, `--no-plot`, `--output`.

**3. Blind-safe path (fewer obstacles near the path)**

**Option A – No training (any start/goal):**

```bash
python pathfinder_rl.py safe --goal-x 150 --goal-y 300
```

Uses proximity-weighted A* so the path stays farther from obstacles.

**Option B – Train a policy for one goal, then run:**

```bash
python pathfinder_rl.py train --goal-x 150 --goal-y 300 --episodes 5000
python pathfinder_rl.py run
```

`run` uses the saved policy; if it fails, it falls back to proximity-weighted A*.

## Data format

`data.csv` should have:

- `timestamp` – ms
- `front_dist`, `side_dist` – cm (use `999` for invalid)
- `angle` – degrees (0 = North)
- `state` – `FORWARD`, `PIVOT_LEFT`, or `PIVOT_RIGHT`

The map is built from this log; the pathfinder uses the same grid and coordinates (cm).

## Notes

- **Grid**: 10 cm per cell (`GRID_RESOLUTION` in `map.py`). Moves are 4-connected (no diagonals).
- **Blind-safe**: `pathfinder_rl` penalizes being close to obstacles so paths favor clearer corridors.
- **Policy file**: Training writes `pathfinder_policy.pkl`; `run` reads it and uses the same goal it was trained for.
