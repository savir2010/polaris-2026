#!/usr/bin/env python3

import math
import heapq
import argparse

from map import (
    load_data,
    calculate_speed,
    reconstruct_path,
    map_obstacles,
    GRID_RESOLUTION,
)


def build_occupancy_grid(obstacle_grid, threshold=0.3):
    return (obstacle_grid > threshold).astype(int)


def world_to_grid(wx, wy, min_x, min_y):
    gx = int(round((wx - min_x) / GRID_RESOLUTION))
    gy = int(round((wy - min_y) / GRID_RESOLUTION))
    return gx, gy


def grid_to_world(gx, gy, min_x, min_y):
    wx = min_x + (gx + 0.5) * GRID_RESOLUTION
    wy = min_y + (gy + 0.5) * GRID_RESOLUTION
    return wx, wy


NEIGHBORS_4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def heuristic(gx1, gy1, gx2, gy2):
    return abs(gx1 - gx2) + abs(gy1 - gy2)


def astar(start_xy, goal_xy, occupancy, min_x, min_y):
    rows, cols = occupancy.shape
    start_g = world_to_grid(start_xy[0], start_xy[1], min_x, min_y)
    goal_g = world_to_grid(goal_xy[0], goal_xy[1], min_x, min_y)

    sx, sy = start_g
    gx, gy = goal_g

    sx = max(0, min(cols - 1, sx))
    sy = max(0, min(rows - 1, sy))
    gx = max(0, min(cols - 1, gx))
    gy = max(0, min(rows - 1, gy))

    if not (0 <= sx < cols and 0 <= sy < rows):
        raise ValueError(f"Start {start_xy} -> grid ({sx},{sy}) is out of bounds (grid size {cols}x{rows})")
    if not (0 <= gx < cols and 0 <= gy < rows):
        raise ValueError(f"Goal {goal_xy} -> grid ({gx},{gy}) is out of bounds (grid size {cols}x{rows})")
    if occupancy[sy, sx]:
        raise ValueError(f"Start cell is blocked (obstacle)")
    if occupancy[gy, gx]:
        raise ValueError(f"Goal cell is blocked (obstacle)")

    open_set = [(heuristic(sx, sy, gx, gy), 0, (sx, sy), [(sx, sy)])]
    closed = set()

    while open_set:
        f, g, (cx, cy), path = heapq.heappop(open_set)

        if (cx, cy) == (gx, gy):
            return [grid_to_world(px, py, min_x, min_y) for px, py in path]

        if (cx, cy) in closed:
            continue
        closed.add((cx, cy))

        for dx, dy in NEIGHBORS_4:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < cols and 0 <= ny < rows):
                continue
            if occupancy[ny, nx]:
                continue
            if (nx, ny) in closed:
                continue

            new_g = g + 1
            new_path = path + [(nx, ny)]
            new_f = new_g + heuristic(nx, ny, gx, gy)
            heapq.heappush(open_set, (new_f, new_g, (nx, ny), new_path))

    return None


def path_length_world(path):
    if len(path) < 2:
        return 0.0
    return (len(path) - 1) * GRID_RESOLUTION


def visualize_path(path, obstacle_grid, bounds, start_xy, goal_xy, output_file='robot_map_path.png'):
    import os
    os.environ['MPLBACKEND'] = 'Agg'
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    min_x, min_y, max_x, max_y = bounds
    grid_width = obstacle_grid.shape[1]
    grid_height = obstacle_grid.shape[0]

    fig, ax = plt.subplots(figsize=(12, 10))

    if np.any(obstacle_grid > 0):
        ax.imshow(
            obstacle_grid,
            extent=[min_x, min_x + grid_width * GRID_RESOLUTION,
                    min_y, min_y + grid_height * GRID_RESOLUTION],
            origin='lower', cmap='Reds', alpha=0.6, interpolation='nearest',
        )

    if path and len(path) >= 2:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, 'b-', linewidth=2.5, label='A* path', zorder=3)
        ax.plot(px, py, 'b.', markersize=4, zorder=3)

    ax.plot(start_xy[0], start_xy[1], 'go', markersize=14, label='Start', zorder=5, markeredgecolor='black', markeredgewidth=2)
    ax.plot(goal_xy[0], goal_xy[1], 'rs', markersize=14, label='Goal', zorder=5, markeredgecolor='black', markeredgewidth=2)

    ax.set_xlabel('X (cm)', fontsize=12)
    ax.set_ylabel('Y (cm)', fontsize=12)
    ax.set_title('A* Path on Robot Map (grid turns only)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Path visualization saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='A* pathfinder on robot map (grid turns only)')
    parser.add_argument('goal_x', type=float, help='Goal X coordinate (cm)')
    parser.add_argument('goal_y', type=float, help='Goal Y coordinate (cm)')
    parser.add_argument('--start-x', type=float, default=None, help='Start X (cm); default: robot start')
    parser.add_argument('--start-y', type=float, default=None, help='Start Y (cm); default: robot start')
    parser.add_argument('--data', type=str, default='data.csv', help='Path to data.csv')
    parser.add_argument('--obstacle-threshold', type=float, default=0.3,
                        help='Obstacle grid threshold (0-1); default 0.3')
    parser.add_argument('--no-plot', action='store_true', help='Do not save path visualization')
    parser.add_argument('--output', type=str, default='robot_map_path.png', help='Output image file')
    args = parser.parse_args()

    goal_xy = (args.goal_x, args.goal_y)

    print("Loading data and building map...")
    df = load_data(args.data)
    avg_speed = calculate_speed(df)
    positions = reconstruct_path(df, avg_speed)
    obstacle_grid, min_x, min_y, max_x, max_y = map_obstacles(df, positions)
    bounds = (min_x, min_y, max_x, max_y)

    occupancy = build_occupancy_grid(obstacle_grid, threshold=args.obstacle_threshold)

    if args.start_x is not None and args.start_y is not None:
        start_xy = (args.start_x, args.start_y)
    else:
        start_xy = (positions[0][0], positions[0][1])
        print(f"Using robot start position: ({start_xy[0]:.1f}, {start_xy[1]:.1f})")

    print(f"Start: ({start_xy[0]:.1f}, {start_xy[1]:.1f})  Goal: ({goal_xy[0]:.1f}, {goal_xy[1]:.1f})")
    print("Running A* (grid turns only)...")

    try:
        path = astar(start_xy, goal_xy, occupancy, min_x, min_y)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    if path is None:
        print("No path found.")
        return 1

    steps = len(path) - 1
    length = path_length_world(path)
    print(f"Path found: {len(path)} waypoints, {steps} steps, {length:.1f} cm total")
    print("Waypoints (world coords):")
    for i, (x, y) in enumerate(path):
        print(f"  {i}: ({x:.1f}, {y:.1f})")

    if not args.no_plot:
        visualize_path(path, obstacle_grid, bounds, start_xy, goal_xy, args.output)

    return 0


if __name__ == '__main__':
    exit(main())
