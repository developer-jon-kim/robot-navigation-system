"""
Approximate bird's-eye reconstruction for the exploration trajectory.

This script builds a turn-faithful topological sketch from the exploration
dataset. It is intentionally approximate: the goal is to preserve the order of
corridors, turns, and reconnecting places rather than exact metric geometry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import networkx as nx
import numpy as np

from solution import (
    CACHE_DIR,
    CompactVisualExtractor,
    DATA_INFO,
    IMAGE_DIR,
    Keyframe,
    build_keyframe_indices,
    first_navigation_action,
    select_shortcut_pairs,
    summarize_actions,
)


TURN_LEFT = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)
TURN_RIGHT = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
COLOR_BG = (248, 246, 240)
COLOR_PATH = (55, 55, 55)
COLOR_START = (30, 170, 30)
COLOR_GOAL = (30, 30, 220)
COLOR_LOOP = (200, 110, 200)
COLOR_NODE = (0, 140, 255)


def rotate_left(vec: np.ndarray) -> np.ndarray:
    return TURN_LEFT @ vec


def rotate_right(vec: np.ndarray) -> np.ndarray:
    return TURN_RIGHT @ vec


def normalize_points(points: np.ndarray, canvas: int, margin: int) -> np.ndarray:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins, 1.0)
    scale = min((canvas - 2 * margin) / span[0], (canvas - 2 * margin) / span[1])
    centered = (points - mins) * scale + margin
    return centered


def build_keyframes(
    data: list[dict],
    motion_stride: int,
    idle_stride: int,
    max_gap: int,
) -> tuple[list[Keyframe], list[Path]]:
    indices = build_keyframe_indices(
        data,
        motion_stride=motion_stride,
        idle_stride=idle_stride,
        max_gap=max_gap,
    )
    keyframes = []
    image_paths = []
    for node_id, raw_index in enumerate(indices):
        entry = data[raw_index]
        keyframes.append(
            Keyframe(
                node_id=node_id,
                raw_index=raw_index,
                image_name=entry["image"],
                action=first_navigation_action(entry["action"]),
            )
        )
        image_paths.append(IMAGE_DIR / entry["image"])
    return keyframes, image_paths


def build_graph(
    keyframes: list[Keyframe],
    raw_data: list[dict],
    features: np.ndarray,
    top_k_shortcuts: int,
    min_shortcut_gap: int,
    max_gap: int,
) -> nx.Graph:
    graph = nx.Graph()
    for frame in keyframes:
        graph.add_node(frame.node_id, raw_index=frame.raw_index, action=frame.action)

    for left, right in zip(keyframes[:-1], keyframes[1:]):
        raw_span = raw_data[left.raw_index : right.raw_index + 1]
        graph.add_edge(
            left.node_id,
            right.node_id,
            edge_type="temporal",
            action=summarize_actions(raw_span),
            gap=right.raw_index - left.raw_index,
            weight=max(1.0, (right.raw_index - left.raw_index) / float(max_gap)),
        )

    for score, i, j in select_shortcut_pairs(
        features,
        top_k=top_k_shortcuts,
        min_gap=min_shortcut_gap,
    ):
        graph.add_edge(
            i,
            j,
            edge_type="visual",
            score=score,
            action="LOOP",
            weight=max(1.2, 3.0 - 2.0 * score),
        )
    return graph


def integrate_path(
    graph: nx.Graph,
    keyframes: list[Keyframe],
    step_scale: float,
    idle_gain: float,
) -> np.ndarray:
    positions = [np.array([0.0, 0.0], dtype=np.float32)]
    heading = np.array([1.0, 0.0], dtype=np.float32)

    for left, right in zip(keyframes[:-1], keyframes[1:]):
        edge = graph[left.node_id][right.node_id]
        action = edge.get("action", "IDLE")
        gap = max(1, right.raw_index - left.raw_index)

        if action == "LEFT":
            heading = rotate_left(heading)
        elif action == "RIGHT":
            heading = rotate_right(heading)
        elif action == "BACKWARD":
            heading = -heading

        if action == "IDLE":
            step = heading * (idle_gain * max(1.0, gap / 12.0))
        else:
            step = heading * (step_scale * max(1.0, gap / 8.0))
        positions.append(positions[-1] + step)

    return np.vstack(positions)


def draw_map(
    points: np.ndarray,
    graph: nx.Graph,
    keyframes: list[Keyframe],
    output_path: Path,
    canvas: int,
    margin: int,
):
    normalized = normalize_points(points, canvas=canvas, margin=margin)
    normalized[:, 1] = canvas - normalized[:, 1]

    img = np.full((canvas, canvas, 3), COLOR_BG, dtype=np.uint8)

    for a, b, edge in graph.edges(data=True):
        pa = tuple(np.round(normalized[a]).astype(int))
        pb = tuple(np.round(normalized[b]).astype(int))
        if edge.get("edge_type") == "visual":
            cv2.line(img, pa, pb, COLOR_LOOP, 1, cv2.LINE_AA)

    for idx in range(len(normalized) - 1):
        pa = tuple(np.round(normalized[idx]).astype(int))
        pb = tuple(np.round(normalized[idx + 1]).astype(int))
        cv2.line(img, pa, pb, COLOR_PATH, 2, cv2.LINE_AA)

    step = max(1, len(keyframes) // 80)
    for idx in range(0, len(keyframes), step):
        px = tuple(np.round(normalized[idx]).astype(int))
        cv2.circle(img, px, 3, COLOR_NODE, -1, cv2.LINE_AA)
        if idx > 0:
            cv2.putText(
                img,
                str(keyframes[idx].raw_index),
                (px[0] + 4, px[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (80, 80, 80),
                1,
                cv2.LINE_AA,
            )

    start = tuple(np.round(normalized[0]).astype(int))
    end = tuple(np.round(normalized[-1]).astype(int))
    cv2.circle(img, start, 7, COLOR_START, -1, cv2.LINE_AA)
    cv2.circle(img, end, 7, COLOR_GOAL, -1, cv2.LINE_AA)
    cv2.putText(img, "START", (start[0] + 8, start[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_START, 1, cv2.LINE_AA)
    cv2.putText(img, "END", (end[0] + 8, end[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GOAL, 1, cv2.LINE_AA)

    cv2.putText(
        img,
        "Approach1 bird's-eye reconstruction",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Gray: temporal path  |  Magenta: visual loop closures",
        (18, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-stride", type=int, default=4)
    parser.add_argument("--idle-stride", type=int, default=20)
    parser.add_argument("--max-gap", type=int, default=12)
    parser.add_argument("--top-k-shortcuts", type=int, default=18)
    parser.add_argument("--min-shortcut-gap", type=int, default=20)
    parser.add_argument("--canvas", type=int, default=1600)
    parser.add_argument("--margin", type=int, default=80)
    parser.add_argument("--step-scale", type=float, default=18.0)
    parser.add_argument("--idle-gain", type=float, default=4.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=CACHE_DIR / "birdseye_map.png",
    )
    args = parser.parse_args()

    with open(DATA_INFO, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    keyframes, image_paths = build_keyframes(
        raw_data,
        motion_stride=args.motion_stride,
        idle_stride=args.idle_stride,
        max_gap=args.max_gap,
    )

    extractor = CompactVisualExtractor()
    features = extractor.extract_batch(image_paths)
    graph = build_graph(
        keyframes,
        raw_data,
        features,
        top_k_shortcuts=args.top_k_shortcuts,
        min_shortcut_gap=args.min_shortcut_gap,
        max_gap=args.max_gap,
    )
    points = integrate_path(
        graph,
        keyframes,
        step_scale=args.step_scale,
        idle_gain=args.idle_gain,
    )
    draw_map(
        points,
        graph,
        keyframes,
        output_path=args.output,
        canvas=args.canvas,
        margin=args.margin,
    )

    meta_path = args.output.with_suffix(".json")
    summary = {
        "raw_frames": len(raw_data),
        "keyframes": len(keyframes),
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "visual_edges": sum(1 for _, _, data in graph.edges(data=True) if data.get("edge_type") == "visual"),
        "output_image": str(args.output),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
