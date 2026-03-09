#!/usr/bin/env python3

import utils.session
import os
os.environ['MPLBACKEND'] = 'Agg'

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import math

INVALID_VALUE = 999.0
GRID_RESOLUTION = 10


def load_data(filename='data.csv'):
    df = pd.read_csv(filename)
    df['front_dist_valid'] = df['front_dist'] != INVALID_VALUE
    df['side_dist_valid'] = df['side_dist'] != INVALID_VALUE
    return df


def calculate_speed(df):
    time_deltas = []
    for i in range(1, len(df)):
        if df.iloc[i]['state'] == 'FORWARD' and df.iloc[i-1]['state'] == 'FORWARD':
            time_delta = (df.iloc[i]['timestamp'] - df.iloc[i-1]['timestamp']) / 1000.0
            if time_delta > 0:
                time_deltas.append(time_delta)

    if not time_deltas:
        print("Warning: Could not estimate speed from data, using default 10 cm/s")
        return 10.0

    avg_time_delta = np.mean(time_deltas)
    dist_changes = []
    for i in range(1, len(df)):
        if df.iloc[i]['state'] == 'FORWARD' and df.iloc[i-1]['state'] == 'FORWARD':
            if df.iloc[i]['front_dist_valid'] and df.iloc[i-1]['front_dist_valid']:
                dist_change = df.iloc[i-1]['front_dist'] - df.iloc[i]['front_dist']
                if dist_change > 0:
                    dist_changes.append(dist_change)

    if dist_changes:
        avg_dist_change = np.mean(dist_changes)
        estimated_speed = avg_dist_change / avg_time_delta if avg_time_delta > 0 else 10.0
        estimated_speed = max(5.0, min(50.0, estimated_speed))
        print(f"Estimated average speed: {estimated_speed:.2f} cm/s")
        return estimated_speed
    else:
        print("Warning: Could not estimate speed from data, using default 10 cm/s")
        return 10.0


def reconstruct_path(df, avg_speed):
    positions = []
    x, y = 0.0, 0.0
    current_angle = 0

    positions.append((x, y, current_angle, df.iloc[0]['timestamp']))

    for i in range(1, len(df)):
        prev_row = df.iloc[i-1]
        curr_row = df.iloc[i]

        if 'PIVOT' in curr_row['state']:
            if curr_row['state'] == 'PIVOT_LEFT':
                current_angle = (current_angle - 90) % 360
            elif curr_row['state'] == 'PIVOT_RIGHT':
                current_angle = (current_angle + 90) % 360
            positions.append((x, y, current_angle, curr_row['timestamp']))
            continue

        if curr_row['state'] == 'FORWARD':
            time_delta = (curr_row['timestamp'] - prev_row['timestamp']) / 1000.0

            if curr_row['front_dist_valid'] and prev_row['front_dist_valid']:
                dist_change = prev_row['front_dist'] - curr_row['front_dist']
                if dist_change > 0:
                    distance = max(dist_change, avg_speed * time_delta * 0.5)
                else:
                    distance = avg_speed * time_delta
            else:
                distance = avg_speed * time_delta

            angle_rad = math.radians(current_angle)
            dx = distance * math.sin(angle_rad)
            dy = distance * math.cos(angle_rad)
            x += dx
            y += dy
            positions.append((x, y, current_angle, curr_row['timestamp']))

    return positions


def map_obstacles(df, positions):
    all_x = [p[0] for p in positions]
    all_y = [p[1] for p in positions]
    path_min_x, path_max_x = min(all_x), max(all_x)
    path_min_y, path_max_y = min(all_y), max(all_y)
    obstacle_positions = []

    for idx, row in df.iterrows():
        if idx >= len(positions):
            continue
        x, y, angle, _ = positions[idx]
        angle_rad = math.radians(angle)
        if row['front_dist_valid'] and row['front_dist'] < INVALID_VALUE:
            front_dist = row['front_dist']
            obs_x = x + front_dist * math.sin(angle_rad)
            obs_y = y + front_dist * math.cos(angle_rad)
            obstacle_positions.append((obs_x, obs_y))
        if row['side_dist_valid'] and row['side_dist'] < INVALID_VALUE:
            side_dist = row['side_dist']
            side_angle = angle_rad + math.pi / 2
            obs_x = x + side_dist * math.sin(side_angle)
            obs_y = y + side_dist * math.cos(side_angle)
            obstacle_positions.append((obs_x, obs_y))

    if obstacle_positions:
        obs_x_coords = [p[0] for p in obstacle_positions]
        obs_y_coords = [p[1] for p in obstacle_positions]
        all_x_coords = all_x + obs_x_coords
        all_y_coords = all_y + obs_y_coords
        min_x, max_x = min(all_x_coords), max(all_x_coords)
        min_y, max_y = min(all_y_coords), max(all_y_coords)
    else:
        min_x, max_x = path_min_x, path_max_x
        min_y, max_y = path_min_y, path_max_y

    x_range = max_x - min_x
    y_range = max_y - min_y
    max_range = max(x_range, y_range)
    padding = max(50, min(200, max_range * 0.1))
    min_x -= padding
    max_x += padding
    min_y -= padding
    max_y += padding

    grid_width = int((max_x - min_x) / GRID_RESOLUTION) + 1
    grid_height = int((max_y - min_y) / GRID_RESOLUTION) + 1
    obstacle_grid = np.zeros((grid_height, grid_width), dtype=float)

    def world_to_grid(wx, wy):
        gx = int((wx - min_x) / GRID_RESOLUTION)
        gy = int((wy - min_y) / GRID_RESOLUTION)
        return gx, gy

    for idx, row in df.iterrows():
        if idx >= len(positions):
            continue
        x, y, angle, _ = positions[idx]
        angle_rad = math.radians(angle)
        if row['front_dist_valid'] and row['front_dist'] < INVALID_VALUE:
            front_dist = row['front_dist']
            obs_x = x + front_dist * math.sin(angle_rad)
            obs_y = y + front_dist * math.cos(angle_rad)
            gx, gy = world_to_grid(obs_x, obs_y)
            if 0 <= gx < grid_width and 0 <= gy < grid_height:
                obstacle_grid[gy, gx] = max(obstacle_grid[gy, gx], 1.0)
        if row['side_dist_valid'] and row['side_dist'] < INVALID_VALUE:
            side_dist = row['side_dist']
            side_angle = angle_rad + math.pi / 2
            obs_x = x + side_dist * math.sin(side_angle)
            obs_y = y + side_dist * math.cos(side_angle)
            gx, gy = world_to_grid(obs_x, obs_y)
            if 0 <= gx < grid_width and 0 <= gy < grid_height:
                obstacle_grid[gy, gx] = max(obstacle_grid[gy, gx], 0.5)

    return obstacle_grid, min_x, min_y, max_x, max_y


def visualize_map(df, positions, obstacle_grid, bounds):
    min_x, min_y, max_x, max_y = bounds
    x_range = max_x - min_x
    y_range = max_y - min_y
    aspect_ratio = y_range / x_range if x_range > 0 else 1.0
    base_width = 14
    base_height = 10
    if aspect_ratio > 1.2:
        fig_width = base_width
        fig_height = base_width * aspect_ratio
    elif aspect_ratio < 0.8:
        fig_width = base_height / aspect_ratio
        fig_height = base_height
    else:
        fig_width = base_width
        fig_height = base_height

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    grid_width = obstacle_grid.shape[1]
    grid_height = obstacle_grid.shape[0]
    x_coords = np.linspace(min_x, min_x + grid_width * GRID_RESOLUTION, grid_width)
    y_coords = np.linspace(min_y, min_y + grid_height * GRID_RESOLUTION, grid_height)
    X, Y = np.meshgrid(x_coords, y_coords)

    if np.any(obstacle_grid > 0):
        im = ax.imshow(obstacle_grid, extent=[min_x, min_x + grid_width * GRID_RESOLUTION,
                                              min_y, min_y + grid_height * GRID_RESOLUTION],
                       origin='lower', cmap='Reds', alpha=0.6, interpolation='nearest')
        plt.colorbar(im, ax=ax, label='Obstacle Confidence')

    path_x = [p[0] for p in positions]
    path_y = [p[1] for p in positions]
    ax.plot(path_x, path_y, 'b-', linewidth=2, label='Robot Path', zorder=3)
    ax.plot(path_x, path_y, 'b.', markersize=3, alpha=0.5, zorder=3)

    if positions:
        ax.plot(path_x[0], path_y[0], 'go', markersize=12, label='Start', zorder=5, markeredgecolor='black', markeredgewidth=2)
        ax.plot(path_x[-1], path_y[-1], 'ro', markersize=12, label='End', zorder=5, markeredgecolor='black', markeredgewidth=2)

    arrow_interval = max(1, len(positions) // 20)
    for i in range(0, len(positions), arrow_interval):
        x, y, angle, _ = positions[i]
        angle_rad = math.radians(angle)
        arrow_length = 30
        dx = arrow_length * math.sin(angle_rad)
        dy = arrow_length * math.cos(angle_rad)
        ax.arrow(x, y, dx, dy, head_width=15, head_length=10,
                fc='blue', ec='blue', alpha=0.6, zorder=4)

    ax.set_xlabel('X Position (cm)', fontsize=12)
    ax.set_ylabel('Y Position (cm)', fontsize=12)
    ax.set_title('2D Grid Map - Robot Path and Obstacles', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig('robot_map.png', dpi=150, bbox_inches='tight')
    print("Map saved to robot_map.png")


def main():
    try:
        print("Loading data...")
        df = load_data('data.csv')
        print(f"Loaded {len(df)} data points")
        print("\nCalculating speed...")
        avg_speed = calculate_speed(df)
        print("\nReconstructing path...")
        positions = reconstruct_path(df, avg_speed)
        print(f"Reconstructed {len(positions)} path points")
        print("\nMapping obstacles...")
        obstacle_grid, min_x, min_y, max_x, max_y = map_obstacles(df, positions)
        print(f"Grid size: {obstacle_grid.shape[1]} x {obstacle_grid.shape[0]}")
        print(f"Obstacles detected: {np.sum(obstacle_grid > 0)} cells")
        print("\nGenerating visualization...")
        visualize_map(df, positions, obstacle_grid, (min_x, min_y, max_x, max_y))
        print("\nDone!")
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
