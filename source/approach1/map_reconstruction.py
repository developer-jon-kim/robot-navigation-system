"""
Grid-constrained maze reconstruction from exploration data.

This version avoids force-directed layouts and instead reconstructs an
orthogonal map whose main purpose is to preserve corridor structure and turn
order as closely as possible from the exploration log.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from solution import (
    CACHE_DIR,
    AssistedTopologicalNavigator,
    IDLE_ACTION,
)


HEADING_TO_DELTA = {
    0: np.array([1.0, 0.0], dtype=np.float32),   # east
    1: np.array([0.0, 1.0], dtype=np.float32),   # north
    2: np.array([-1.0, 0.0], dtype=np.float32),  # west
    3: np.array([0.0, -1.0], dtype=np.float32),  # south
}


def build_player(args) -> AssistedTopologicalNavigator:
    player = AssistedTopologicalNavigator(
        motion_stride=args.motion_stride,
        idle_stride=args.idle_stride,
        max_gap=args.max_gap,
        top_k_shortcuts=args.top_k_shortcuts,
        min_shortcut_gap=args.min_shortcut_gap,
    )
    player._load_or_build_navigation_assets()
    return player


def step_units(gap: int, action: str, max_gap: int) -> float:
    if action == IDLE_ACTION:
        return max(0.0, gap / float(max_gap * 3))
    if action == "BACKWARD":
        return max(1.0, gap / float(max_gap))
    return max(1.0, gap / float(max_gap))


def desired_delta(heading: int, action: str, gap: int, max_gap: int) -> np.ndarray:
    if action == "LEFT":
        heading = (heading + 1) % 4
    elif action == "RIGHT":
        heading = (heading - 1) % 4
    elif action == "BACKWARD":
        heading = (heading + 2) % 4
    units = step_units(gap, action, max_gap)
    return HEADING_TO_DELTA[heading] * units, heading


def integrate_grid_walk(player: AssistedTopologicalNavigator) -> tuple[np.ndarray, list[int]]:
    coords = [np.array([0.0, 0.0], dtype=np.float32)]
    heading = 1
    headings = [heading]

    for left, right in zip(player.keyframes[:-1], player.keyframes[1:]):
        edge = player.G[left.node_id][right.node_id]
        delta, heading = desired_delta(
            heading,
            edge.get("action", IDLE_ACTION),
            edge.get("gap", right.raw_index - left.raw_index),
            player.max_gap,
        )
        coords.append(coords[-1] + delta)
        headings.append(heading)

    return np.vstack(coords), headings


def temporal_constraints(player: AssistedTopologicalNavigator, headings: list[int]):
    constraints = []
    for left, right, heading in zip(player.keyframes[:-1], player.keyframes[1:], headings[:-1]):
        edge = player.G[left.node_id][right.node_id]
        delta, next_heading = desired_delta(
            heading,
            edge.get("action", IDLE_ACTION),
            edge.get("gap", right.raw_index - left.raw_index),
            player.max_gap,
        )
        constraints.append((left.node_id, right.node_id, delta))
    return constraints


def optimize_layout(
    player: AssistedTopologicalNavigator,
    base_coords: np.ndarray,
    headings: list[int],
    iterations: int,
    loop_gain: float,
    smooth_gain: float,
) -> np.ndarray:
    coords = base_coords.astype(np.float32).copy()
    temporal = temporal_constraints(player, headings)
    visual_edges = [
        (a, b, float(edge.get("score", 0.0)))
        for a, b, edge in player.G.edges(data=True)
        if edge.get("edge_type") == "visual"
    ]
    visual_edges.sort(key=lambda item: item[2], reverse=True)

    for _ in range(iterations):
        updated = coords.copy()

        for a, b, delta in temporal:
            midpoint = 0.5 * (coords[a] + coords[b])
            updated[a] += 0.18 * ((midpoint - delta / 2.0) - coords[a])
            updated[b] += 0.18 * ((midpoint + delta / 2.0) - coords[b])

        for a, b, score in visual_edges:
            diff = coords[b] - coords[a]
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            target = min(1.5, max(0.6, 2.2 - 1.4 * score))
            adjust = 0.08 * loop_gain * (dist - target) * (diff / dist)
            updated[a] += adjust
            updated[b] -= adjust

        for idx in range(1, len(coords) - 1):
            nbr_mean = 0.5 * (coords[idx - 1] + coords[idx + 1])
            updated[idx] += smooth_gain * (nbr_mean - coords[idx])

        updated[0] = coords[0]
        coords = updated

    return coords


def snap_to_grid(coords: np.ndarray) -> np.ndarray:
    snapped = coords.copy()
    snapped[:, 0] = np.round(snapped[:, 0])
    snapped[:, 1] = np.round(snapped[:, 1])
    return snapped


def untangle_duplicates(coords: np.ndarray) -> np.ndarray:
    adjusted = coords.copy()
    seen: dict[tuple[int, int], int] = {}
    for idx, pt in enumerate(adjusted):
        key = (int(pt[0]), int(pt[1]))
        if key not in seen:
            seen[key] = 1
            continue
        offset = seen[key]
        seen[key] += 1
        if offset % 2:
            adjusted[idx, 0] += offset
        else:
            adjusted[idx, 1] += offset
    return adjusted


def normalize_points(points: np.ndarray, canvas: int, margin: int) -> np.ndarray:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins, 1.0)
    scale = min((canvas - 2 * margin) / span[0], (canvas - 2 * margin) / span[1])
    normed = (points - mins) * scale + margin
    normed[:, 1] = canvas - normed[:, 1]
    return normed


def render_map(
    player: AssistedTopologicalNavigator,
    coords: np.ndarray,
    output_path: Path,
    canvas: int,
    margin: int,
    path_nodes: list[int] | None = None,
) -> np.ndarray:
    points = normalize_points(coords.astype(np.float32), canvas=canvas, margin=margin)
    img = np.full((canvas, canvas, 3), 250, dtype=np.uint8)

    for a, b, edge in player.G.edges(data=True):
        pa = tuple(np.round(points[a]).astype(int))
        pb = tuple(np.round(points[b]).astype(int))
        if edge.get("edge_type") == "visual":
            cv2.line(img, pa, pb, (210, 175, 220), 1, cv2.LINE_AA)

    for idx in range(len(points) - 1):
        pa = tuple(np.round(points[idx]).astype(int))
        pb = tuple(np.round(points[idx + 1]).astype(int))
        cv2.line(img, pa, pb, (65, 65, 65), 3, cv2.LINE_AA)

    if path_nodes and len(path_nodes) > 1:
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            pa = tuple(np.round(points[a]).astype(int))
            pb = tuple(np.round(points[b]).astype(int))
            cv2.line(img, pa, pb, (30, 95, 235), 4, cv2.LINE_AA)

    step = max(1, len(points) // 120)
    for idx in range(0, len(points), step):
        pt = tuple(np.round(points[idx]).astype(int))
        cv2.circle(img, pt, 2, (0, 155, 255), -1, cv2.LINE_AA)

    start = tuple(np.round(points[0]).astype(int))
    end = tuple(np.round(points[-1]).astype(int))
    cv2.circle(img, start, 7, (30, 30, 220), -1, cv2.LINE_AA)
    cv2.circle(img, end, 7, (50, 200, 50), -1, cv2.LINE_AA)
    cv2.putText(img, "Start", (start[0] + 8, start[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 190), 1, cv2.LINE_AA)
    cv2.putText(img, "End", (end[0] + 8, end[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 140, 40), 1, cv2.LINE_AA)

    cv2.putText(img, "Grid-Constrained Maze Reconstruction", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(img, "Dark=temporal path  Purple=visual closures  Blue=shortest route", (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), img)
    return img


def choose_path(player: AssistedTopologicalNavigator, start_node: int, goal_node: int) -> list[int]:
    start = max(0, min(start_node, len(player.keyframes) - 1))
    goal = len(player.keyframes) - 1 if goal_node < 0 else max(0, min(goal_node, len(player.keyframes) - 1))
    try:
        return player._get_path(start) if goal == player.goal_node else player._get_path_between(start, goal)
    except AttributeError:
        import networkx as nx
        try:
            return nx.shortest_path(player.G, start, goal, weight="weight")
        except nx.NetworkXNoPath:
            return [start]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-stride", type=int, default=4)
    parser.add_argument("--idle-stride", type=int, default=20)
    parser.add_argument("--max-gap", type=int, default=12)
    parser.add_argument("--top-k-shortcuts", type=int, default=18)
    parser.add_argument("--min-shortcut-gap", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=160)
    parser.add_argument("--loop-gain", type=float, default=1.0)
    parser.add_argument("--smooth-gain", type=float, default=0.10)
    parser.add_argument("--canvas", type=int, default=1800)
    parser.add_argument("--margin", type=int, default=90)
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "reconstructed_maze.png")
    parser.add_argument("--path-output", type=Path, default=CACHE_DIR / "shortest_path_map.png")
    parser.add_argument("--start-node", type=int, default=0)
    parser.add_argument("--goal-node", type=int, default=-1)
    args = parser.parse_args()

    player = build_player(args)
    base_coords, headings = integrate_grid_walk(player)
    optimized = optimize_layout(
        player,
        base_coords,
        headings,
        iterations=args.iterations,
        loop_gain=args.loop_gain,
        smooth_gain=args.smooth_gain,
    )
    snapped = untangle_duplicates(snap_to_grid(optimized))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    render_map(player, snapped, args.output, canvas=args.canvas, margin=args.margin)

    path_nodes = choose_path(player, args.start_node, args.goal_node)
    render_map(
        player,
        snapped,
        args.path_output,
        canvas=args.canvas,
        margin=args.margin,
        path_nodes=path_nodes,
    )

    summary = {
        "raw_frames": len(player.raw_data or []),
        "keyframes": len(player.keyframes),
        "graph_nodes": player.G.number_of_nodes(),
        "graph_edges": player.G.number_of_edges(),
        "visual_edges": sum(1 for _, _, e in player.G.edges(data=True) if e.get("edge_type") == "visual"),
        "map_image": str(args.output),
        "path_image": str(args.path_output),
        "path_hops": max(0, len(path_nodes) - 1),
    }
    summary_path = args.output.with_suffix(".json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
