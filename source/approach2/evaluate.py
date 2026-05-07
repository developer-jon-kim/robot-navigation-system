from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

try:
    from .localization import HybridLocalizer
    from .mapping import MapBuilder
    from .planner import GraphPlanner
except ImportError:
    from localization import HybridLocalizer
    from mapping import MapBuilder
    from planner import GraphPlanner


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent
DATA_INFO = PROJECT_DIR / "data" / "exploration_data" / "data_info.json"
IMAGE_DIR = PROJECT_DIR / "data" / "exploration_data" / "images"
CACHE_DIR = SOURCE_DIR / "cache"


def localization_topk(features: np.ndarray, query_indices: list[int], k: int = 3) -> tuple[float, float]:
    top1_hits = 0
    topk_hits = 0
    for idx in query_indices:
        q = features[idx]
        scores = features @ q
        kk = min(k, len(scores))
        top_idx = np.argpartition(scores, -kk)[-kk:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        if int(top_idx[0]) == idx:
            top1_hits += 1
        if idx in set(int(i) for i in top_idx):
            topk_hits += 1
    total = max(1, len(query_indices))
    return top1_hits / total, topk_hits / total


def temporal_jitter(
    localizer: HybridLocalizer,
    keyframes: list,
    image_dir: Path,
    sample_count: int = 240,
) -> float:
    if not keyframes:
        return 0.0
    stride = max(1, len(keyframes) // sample_count)
    nodes = []
    for i in range(0, len(keyframes), stride):
        img = cv2.imread(str(image_dir / keyframes[i].image_name))
        if img is None:
            continue
        loc = localizer.localize(img)
        nodes.append(loc.node_id)
    if len(nodes) < 2:
        return 0.0
    diffs = [abs(b - a) for a, b in zip(nodes[:-1], nodes[1:])]
    return float(np.mean(diffs))


def planner_latency(planner: GraphPlanner, n_nodes: int, goal_node: int, samples: int = 80) -> tuple[float, float]:
    if n_nodes <= 1:
        return 0.0, 0.0
    sample_idx = np.linspace(0, n_nodes - 1, num=min(samples, n_nodes), dtype=int)
    times = []
    success = 0
    for s in sample_idx:
        t0 = time.perf_counter()
        path = planner.shortest_path(int(s), int(goal_node))
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
        if len(path) > 0:
            success += 1
    return float(np.median(times)), float(success / max(1, len(sample_idx)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--rebuild-map", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--motion-stride", type=int, default=8)
    parser.add_argument("--idle-stride", type=int, default=40)
    parser.add_argument("--max-gap", type=int, default=24)
    parser.add_argument("--top-k-loops", type=int, default=24)
    parser.add_argument("--min-loop-gap", type=int, default=18)
    parser.add_argument("--straight-anchor-stride", type=int, default=18)
    parser.add_argument("--straight-run-min-len", type=int, default=54)
    parser.add_argument("--no-overfit-localization", action="store_true")
    parser.add_argument("--report", type=str, default=str(CACHE_DIR / "eval_report.json"))
    args = parser.parse_args()

    builder = MapBuilder(
        data_info_path=DATA_INFO,
        image_dir=IMAGE_DIR,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
        rebuild_map=args.rebuild_map,
        motion_stride=args.motion_stride,
        idle_stride=args.idle_stride,
        max_gap=args.max_gap,
        top_k_loops=args.top_k_loops,
        min_loop_gap=args.min_loop_gap,
        straight_anchor_stride=args.straight_anchor_stride,
        straight_run_min_len=args.straight_run_min_len,
    )
    artifacts = builder.build()
    planner = GraphPlanner(graph=artifacts.graph)
    localizer = HybridLocalizer(
        embedder=builder.embedder,
        features=artifacts.features,
        wall_left=artifacts.wall_left,
        wall_right=artifacts.wall_right,
        graph=artifacts.graph,
        layout=artifacts.layout,
        image_paths=[IMAGE_DIR / kf.image_name for kf in artifacts.keyframes],
        history_size=4,
        wall_retrieval_top_k=56,
        overfit_mode=not args.no_overfit_localization,
        template_weight=0.58,
        device="cuda",
        require_cuda=True,
    )

    keyframes = artifacts.keyframes
    raw_frames = len(artifacts.data)
    keyframe_count = len(keyframes)
    query_stride = max(1, keyframe_count // 300)
    query_indices = list(range(0, keyframe_count, query_stride))

    top1, top3 = localization_topk(artifacts.features, query_indices, k=3)
    jitter = temporal_jitter(localizer=localizer, keyframes=keyframes, image_dir=IMAGE_DIR)
    goal_node = keyframe_count - 1 if keyframe_count > 0 else 0
    median_plan_ms, reachability = planner_latency(planner, keyframe_count, goal_node=goal_node)

    temporal_edges = sum(1 for _, _, d in artifacts.graph.edges(data=True) if d.get("edge_type") == "temporal")
    loop_edges = sum(1 for _, _, d in artifacts.graph.edges(data=True) if d.get("edge_type") == "loop")
    left_right_turn_edges = sum(
        1
        for _, _, d in artifacts.graph.edges(data=True)
        if d.get("edge_type") == "temporal" and d.get("action_hint") in {"LEFT", "RIGHT"}
    )

    report = {
        "map_quality": {
            "raw_frames": raw_frames,
            "keyframes": keyframe_count,
            "compression_ratio": float(keyframe_count / max(1, raw_frames)),
            "temporal_edges": temporal_edges,
            "loop_edges": loop_edges,
            "turn_edge_ratio": float(left_right_turn_edges / max(1, temporal_edges)),
            "loop_candidates_proposed": builder.loop_candidates_proposed,
            "loop_candidates_verified": builder.loop_candidates_verified,
            "loop_precision_estimate": float(
                builder.loop_candidates_verified / max(1, builder.loop_candidates_proposed)
            ),
        },
        "localization": {
            "top1": float(top1),
            "top3": float(top3),
            "temporal_jitter_nodes_mean": float(jitter),
        },
        "planning": {
            "median_replan_ms": float(median_plan_ms),
            "reachable_ratio": float(reachability),
        },
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
