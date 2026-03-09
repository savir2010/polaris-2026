#!/usr/bin/env python3

import heapq
import math
import argparse
import pickle
from collections import deque

import numpy as np

from map import (
    load_data,
    calculate_speed,
    reconstruct_path,
    map_obstacles,
    GRID_RESOLUTION,
)
from pathfinder import (
    build_occupancy_grid,
    world_to_grid,
    grid_to_world,
    NEIGHBORS_4,
    visualize_path,
)


def compute_proximity_grid(occupancy, max_dist=20):
    rows, cols = occupancy.shape
    proximity = np.full((rows, cols), max_dist + 1, dtype=np.float32)
    q = deque()
    for r in range(rows):
        for c in range(cols):
            if occupancy[r, c]:
                proximity[r, c] = 0
                q.append((r, c))
    while q:
        r, c = q.popleft()
        d = proximity[r, c]
        for dc, dr in NEIGHBORS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and proximity[nr, nc] > d + 1:
                proximity[nr, nc] = d + 1
                q.append((nr, nc))
    proximity = np.minimum(proximity, max_dist)
    return proximity


def proximity_penalty(proximity_grid, gy, gx, scale=2.0, clip_cells=2):
    d = float(proximity_grid[gy, gx])
    if d <= clip_cells:
        return scale * 2.0
    return scale / (1.0 + d)


class PathEnv:
    def __init__(self, occupancy, proximity_grid, goal_gx, goal_gy, step_cost=1.0, proximity_scale=2.0,
                 goal_reward=100.0, obstacle_penalty=-100.0, max_steps=500):
        self.occupancy = occupancy
        self.proximity = proximity_grid
        self.goal_gx, self.goal_gy = goal_gx, goal_gy
        self.step_cost = step_cost
        self.proximity_scale = proximity_scale
        self.goal_reward = goal_reward
        self.obstacle_penalty = obstacle_penalty
        self.max_steps = max_steps
        self.rows, self.cols = occupancy.shape
        self._cur = None
        self._steps = None

    def reset(self, start_gx, start_gy):
        self._cur = (start_gx, start_gy)
        self._steps = 0
        return self._cur

    def step(self, action):
        dx, dy = NEIGHBORS_4[action]
        gx, gy = self._cur
        nx, ny = gx + dx, gy + dy
        self._steps += 1

        if not (0 <= nx < self.cols and 0 <= ny < self.rows):
            return self._cur, -self.step_cost - 2.0, False, {"hit_bounds": True}
        if self.occupancy[ny, nx]:
            return self._cur, self.obstacle_penalty, True, {"hit_obstacle": True}

        self._cur = (nx, ny)
        if (nx, ny) == (self.goal_gx, self.goal_gy):
            return self._cur, self.goal_reward, True, {"reached_goal": True}

        pen = proximity_penalty(self.proximity, ny, nx, scale=self.proximity_scale)
        r = -self.step_cost - pen
        done = self._steps >= self.max_steps
        return self._cur, r, done, {}

    def get_free_cells(self):
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.occupancy[r, c]:
                    out.append((c, r))
        return out


def train(env, num_episodes=5000, alpha=0.1, gamma=0.99, epsilon_start=0.5, epsilon_end=0.05,
          epsilon_decay=0.9995, seed=42, preferred_start=None):
    np.random.seed(seed)
    rows, cols = env.occupancy.shape
    n_actions = 4
    Q = np.zeros((rows * cols, n_actions), dtype=np.float64)
    free_cells = env.get_free_cells()
    goal = (env.goal_gx, env.goal_gy)
    if goal in free_cells:
        free_cells = [c for c in free_cells if c != goal]
    if not free_cells:
        raise ValueError("No free cells to use as start (goal might be the only free cell)")
    use_preferred = preferred_start is not None and preferred_start in free_cells

    def state_idx(gx, gy):
        return gy * cols + gx

    epsilon = epsilon_start
    rewards_per_episode = []
    for ep in range(num_episodes):
        if use_preferred and np.random.random() < 0.2:
            start = preferred_start
        else:
            start = free_cells[np.random.randint(len(free_cells))]
        s = env.reset(start[0], start[1])
        sid = state_idx(s[0], s[1])
        total_r = 0.0
        while True:
            if np.random.random() < epsilon:
                a = np.random.randint(n_actions)
            else:
                a = int(np.argmax(Q[sid, :]))
            next_s, r, done, _ = env.step(a)
            total_r += r
            nid = state_idx(next_s[0], next_s[1])
            best_next = np.max(Q[nid, :]) if not done else 0.0
            Q[sid, a] += alpha * (r + gamma * best_next - Q[sid, a])
            if done:
                break
            s, sid = next_s, nid
        rewards_per_episode.append(total_r)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        if (ep + 1) % 500 == 0:
            print(f"  Episode {ep + 1}/{num_episodes}  avg reward (last 100): {np.mean(rewards_per_episode[-100:]):.1f}  epsilon: {epsilon:.3f}")

    policy = np.argmax(Q, axis=1)
    return Q, policy, rewards_per_episode


def path_from_policy(policy, occupancy, start_gx, start_gy, goal_gx, goal_gy, max_steps=1000):
    rows, cols = occupancy.shape
    path = [(start_gx, start_gy)]
    visited = {(start_gx, start_gy)}
    for _ in range(max_steps):
        gx, gy = path[-1]
        if (gx, gy) == (goal_gx, goal_gy):
            return path
        sid = gy * cols + gx
        a = policy[sid]
        dx, dy = NEIGHBORS_4[a]
        nx, ny = gx + dx, gy + dy
        if not (0 <= nx < cols and 0 <= ny < rows) or occupancy[ny, nx]:
            return None
        if (nx, ny) in visited:
            return None
        visited.add((nx, ny))
        path.append((nx, ny))
    return None


def astar_proximity_aware(occupancy, proximity_grid, start_gx, start_gy, goal_gx, goal_gy, proximity_scale=1.0):
    rows, cols = occupancy.shape

    def h(cx, cy):
        return abs(cx - goal_gx) + abs(cy - goal_gy)
    open_set = [(h(start_gx, start_gy), 0.0, (start_gx, start_gy), [(start_gx, start_gy)])]
    closed = set()
    while open_set:
        f, g, (cx, cy), path = heapq.heappop(open_set)
        if (cx, cy) == (goal_gx, goal_gy):
            return path
        if (cx, cy) in closed:
            continue
        closed.add((cx, cy))
        for dx, dy in NEIGHBORS_4:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < cols and 0 <= ny < rows) or occupancy[ny, nx]:
                continue
            if (nx, ny) in closed:
                continue
            step_cost = 1.0 + proximity_penalty(proximity_grid, ny, nx, scale=proximity_scale)
            new_g = g + step_cost
            new_path = path + [(nx, ny)]
            new_f = new_g + h(nx, ny)
            heapq.heappush(open_set, (new_f, new_g, (nx, ny), new_path))
    return None


def main():
    parser = argparse.ArgumentParser(description="RL pathfinder: learn to minimize obstacle proximity (blind-safe)")
    parser.add_argument("mode", choices=["train", "run", "safe"], help="train or run or safe")
    parser.add_argument("--data", type=str, default="data.csv", help="Path to data.csv")
    parser.add_argument("--obstacle-threshold", type=float, default=0.3, help="Occupancy threshold")
    parser.add_argument("--goal-x", type=float, default=None, help="Goal X (cm)")
    parser.add_argument("--goal-y", type=float, default=None, help="Goal Y (cm)")
    parser.add_argument("--start-x", type=float, default=None, help="Start X (cm)")
    parser.add_argument("--start-y", type=float, default=None, help="Start Y (cm)")
    parser.add_argument("--episodes", type=int, default=5000, help="Training episodes")
    parser.add_argument("--proximity-scale", type=float, default=2.0, help="Reward penalty scale for proximity")
    parser.add_argument("--policy-file", type=str, default="pathfinder_policy.pkl", help="Save/load policy and meta")
    parser.add_argument("--output", type=str, default="robot_map_rl_path.png", help="Output image for run")
    parser.add_argument("--no-plot", action="store_true", help="Do not save visualization")
    args = parser.parse_args()

    print("Loading data and building map...")
    df = load_data(args.data)
    avg_speed = calculate_speed(df)
    positions = reconstruct_path(df, avg_speed)
    obstacle_grid, min_x, min_y, max_x, max_y = map_obstacles(df, positions)
    bounds = (min_x, min_y, max_x, max_y)
    occupancy = build_occupancy_grid(obstacle_grid, threshold=args.obstacle_threshold)
    proximity = compute_proximity_grid(occupancy)

    rows, cols = occupancy.shape

    if args.mode == "safe":
        if args.goal_x is None or args.goal_y is None:
            parser.error("safe mode requires --goal-x and --goal-y")
        goal_xy = (args.goal_x, args.goal_y)
        if args.start_x is not None and args.start_y is not None:
            start_xy = (args.start_x, args.start_y)
        else:
            start_xy = (positions[0][0], positions[0][1])
        start_g = world_to_grid(start_xy[0], start_xy[1], min_x, min_y)
        start_gx = max(0, min(cols - 1, start_g[0]))
        start_gy = max(0, min(rows - 1, start_g[1]))
        goal_g = world_to_grid(goal_xy[0], goal_xy[1], min_x, min_y)
        goal_gx = max(0, min(cols - 1, goal_g[0]))
        goal_gy = max(0, min(rows - 1, goal_g[1]))
        if occupancy[start_gy, start_gx]:
            print("Error: start cell is inside an obstacle.")
            return 1
        if occupancy[goal_gy, goal_gx]:
            print("Error: goal cell is inside an obstacle.")
            return 1
        path_grid = astar_proximity_aware(occupancy, proximity, start_gx, start_gy, goal_gx, goal_gy,
                                          proximity_scale=args.proximity_scale)
        if path_grid is None:
            print("No path found.")
            return 1
        path = [grid_to_world(px, py, min_x, min_y) for px, py in path_grid]
        steps = len(path) - 1
        length_cm = steps * GRID_RESOLUTION
        print(f"Safe path: {len(path)} waypoints, {steps} steps, {length_cm:.1f} cm")
        if not args.no_plot:
            visualize_path(path, obstacle_grid, bounds, start_xy, goal_xy, args.output)
        return 0

    if args.mode == "train":
        if args.goal_x is None or args.goal_y is None:
            parser.error("train requires --goal-x and --goal-y")
        goal_xy = (args.goal_x, args.goal_y)
        goal_g = world_to_grid(goal_xy[0], goal_xy[1], min_x, min_y)
        goal_gx = max(0, min(cols - 1, goal_g[0]))
        goal_gy = max(0, min(rows - 1, goal_g[1]))
        if occupancy[goal_gy, goal_gx]:
            print("Error: goal cell is inside an obstacle.")
            return 1
        robot_start_g = world_to_grid(positions[0][0], positions[0][1], min_x, min_y)
        robot_start_gx = max(0, min(cols - 1, robot_start_g[0]))
        robot_start_gy = max(0, min(rows - 1, robot_start_g[1]))
        preferred_start = (robot_start_gx, robot_start_gy) if not occupancy[robot_start_gy, robot_start_gx] else None
        env = PathEnv(occupancy, proximity, goal_gx, goal_gy, proximity_scale=args.proximity_scale)
        print(f"Training for goal grid ({goal_gx}, {goal_gy}) = world ({args.goal_x}, {args.goal_y})")
        Q, policy, rewards = train(env, num_episodes=args.episodes, preferred_start=preferred_start)
        meta = {
            "goal_gx": goal_gx, "goal_gy": goal_gy,
            "goal_x_cm": args.goal_x, "goal_y_cm": args.goal_y,
            "min_x": min_x, "min_y": min_y, "cols": cols, "rows": rows,
            "obstacle_threshold": args.obstacle_threshold,
        }
        with open(args.policy_file, "wb") as f:
            pickle.dump({"policy": policy, "Q": Q, "meta": meta}, f)
        print(f"Policy saved to {args.policy_file}")
        return 0

    with open(args.policy_file, "rb") as f:
        data = pickle.load(f)
    policy = data["policy"]
    meta = data["meta"]
    if meta["cols"] != cols or meta["rows"] != rows:
        print("Warning: saved policy grid size differs from current map; path may be invalid.")
    goal_gx = meta["goal_gx"]
    goal_gy = meta["goal_gy"]
    goal_xy = (meta["goal_x_cm"], meta["goal_y_cm"])

    if args.start_x is not None and args.start_y is not None:
        start_xy = (args.start_x, args.start_y)
    else:
        start_xy = (positions[0][0], positions[0][1])
        print(f"Using robot start: ({start_xy[0]:.1f}, {start_xy[1]:.1f})")

    start_g = world_to_grid(start_xy[0], start_xy[1], min_x, min_y)
    start_gx = max(0, min(cols - 1, start_g[0]))
    start_gy = max(0, min(rows - 1, start_g[1]))
    if occupancy[start_gy, start_gx]:
        print("Error: start cell is inside an obstacle.")
        return 1

    print(f"Start: ({start_xy[0]:.1f}, {start_xy[1]:.1f})  Goal (trained): ({goal_xy[0]:.1f}, {goal_xy[1]:.1f})")
    path_grid = path_from_policy(policy, occupancy, start_gx, start_gy, goal_gx, goal_gy)
    if path_grid is None:
        print("Learned policy did not find a path; using proximity-weighted A* fallback.")
        path_grid = astar_proximity_aware(occupancy, proximity, start_gx, start_gy, goal_gx, goal_gy,
                                         proximity_scale=args.proximity_scale)
    if path_grid is None:
        print("No path found (goal may be unreachable).")
        return 1
    path = [grid_to_world(px, py, min_x, min_y) for px, py in path_grid]
    steps = len(path) - 1
    length_cm = steps * GRID_RESOLUTION
    print(f"Path: {len(path)} waypoints, {steps} steps, {length_cm:.1f} cm (blind-safe)")
    if not args.no_plot:
        visualize_path(path, obstacle_grid, bounds, start_xy, goal_xy, args.output)
    return 0


if __name__ == "__main__":
    exit(main())
