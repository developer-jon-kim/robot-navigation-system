from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import pickle

import cv2
import networkx as nx
import numpy as np


NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
IDLE_ACTION = "IDLE"
LOOP_ACTION = "VISUAL_REJOIN"
WALL_WIDTH_RATIO = 0.34
WALL_BANDS: tuple[tuple[float, float], ...] = (
    (0.02, 0.30),
    (0.22, 0.56),
    (0.46, 0.80),
    (0.70, 0.98),
)


@dataclass
class Keyframe:
    node_id: int
    raw_index: int
    image_name: str
    action: str


@dataclass
class MappingArtifacts:
    keyframes: list[Keyframe]
    features: np.ndarray
    wall_left: np.ndarray
    wall_right: np.ndarray
    graph: nx.Graph
    layout: np.ndarray
    data: list[dict]


class VPREmbedder:
    """Lightweight deterministic image embedding used for VPR and loop proposals."""

    def __init__(self, gray_size: tuple[int, int] = (32, 24)):
        self.gray_size = gray_size

    def extract(self, bgr_img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, self.gray_size, interpolation=cv2.INTER_AREA)
        gray_vec = gray_small.astype(np.float32).reshape(-1) / 255.0
        gray_vec -= float(gray_vec.mean())
        gray_norm = float(np.linalg.norm(gray_vec))
        if gray_norm > 0:
            gray_vec /= gray_norm

        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        hist = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        hist_sum = float(hist.sum())
        if hist_sum > 0:
            hist /= hist_sum

        feat = np.concatenate([gray_vec, hist]).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 0:
            feat /= norm
        return feat

    def extract_batch(self, image_paths: list[Path]) -> np.ndarray:
        feats: list[np.ndarray] = []
        dim = self.gray_size[0] * self.gray_size[1] + 32
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                feats.append(np.zeros(dim, dtype=np.float32))
                continue
            feats.append(self.extract(img))
        return np.vstack(feats).astype(np.float32)


def first_navigation_action(actions: list[str]) -> str:
    for action in actions:
        if action in NAV_ACTIONS:
            return action
    return IDLE_ACTION


def summarize_actions(entries: list[dict]) -> str:
    counts: dict[str, int] = {k: 0 for k in ("FORWARD", "LEFT", "RIGHT", "BACKWARD", "IDLE")}
    for entry in entries:
        counts[first_navigation_action(entry["action"])] += 1
    total_non_idle = counts["FORWARD"] + counts["LEFT"] + counts["RIGHT"] + counts["BACKWARD"]
    if total_non_idle > 0:
        best_non_idle = max(
            ("FORWARD", "LEFT", "RIGHT", "BACKWARD"),
            key=lambda label: counts[label],
        )
        if counts[best_non_idle] > 0:
            return best_non_idle
    if counts["IDLE"] > 0:
        return "IDLE"
    return IDLE_ACTION


def _safe_crop(img: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    h, w = img.shape[:2]
    y0 = max(0, min(y0, h - 1))
    y1 = max(y0 + 1, min(y1, h))
    x0 = max(0, min(x0, w - 1))
    x1 = max(x0 + 1, min(x1, w))
    return img[y0:y1, x0:x1]


def extract_wall_band_features(embedder: VPREmbedder, bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns two matrices of shape (num_bands, dim):
    left wall bands and right wall bands.
    """
    h, w = bgr_img.shape[:2]
    side_w = max(12, int(w * WALL_WIDTH_RATIO))
    left_roi = _safe_crop(bgr_img, 0, h, 0, side_w)
    right_roi = _safe_crop(bgr_img, 0, h, w - side_w, w)

    left_feats: list[np.ndarray] = []
    right_feats: list[np.ndarray] = []
    for y0_ratio, y1_ratio in WALL_BANDS:
        y0 = int(h * y0_ratio)
        y1 = int(h * y1_ratio)
        left_band = _safe_crop(left_roi, y0, y1, 0, left_roi.shape[1])
        right_band = _safe_crop(right_roi, y0, y1, 0, right_roi.shape[1])
        left_feats.append(embedder.extract(left_band))
        right_feats.append(embedder.extract(right_band))
    return np.vstack(left_feats).astype(np.float32), np.vstack(right_feats).astype(np.float32)


def infer_transition_action(
    entries: list[dict],
    left_action: str,
    right_action: str,
) -> str:
    """Favor actionable transitions over idle-only spans."""
    if right_action != IDLE_ACTION:
        return right_action
    if left_action != IDLE_ACTION:
        return left_action
    return summarize_actions(entries)


def downsample_indices_with_budget(
    data: list[dict],
    indices: list[int],
    max_keyframes: int,
) -> list[int]:
    if len(indices) <= max_keyframes:
        return indices
    if max_keyframes < 3:
        return [indices[0], indices[-1]]

    indices_set = set(indices)
    must_keep = {indices[0], indices[-1]}
    for idx in indices:
        action = first_navigation_action(data[idx]["action"])
        if action != IDLE_ACTION:
            must_keep.add(idx)
    if len(must_keep) >= max_keyframes:
        keep_sorted = sorted(must_keep)
        stride = max(1, len(keep_sorted) // max_keyframes)
        reduced = keep_sorted[::stride]
        if reduced[-1] != keep_sorted[-1]:
            reduced.append(keep_sorted[-1])
        return sorted(set(reduced))

    remaining_budget = max_keyframes - len(must_keep)
    optional = [idx for idx in indices if idx not in must_keep]
    if remaining_budget > 0 and optional:
        stride = max(1, len(optional) // remaining_budget)
        sampled = optional[::stride][:remaining_budget]
    else:
        sampled = []
    merged = sorted(must_keep.union(sampled))
    if merged[-1] != indices[-1]:
        merged.append(indices[-1])
    return merged


def _build_action_keyframe_indices(
    data: list[dict],
    motion_stride: int,
    idle_stride: int,
    max_gap: int,
) -> list[int]:
    if not data:
        return []

    indices = {0, len(data) - 1}
    run_start = 0
    run_action = tuple(data[0]["action"])

    for i in range(1, len(data) + 1):
        at_end = i == len(data)
        current = None if at_end else tuple(data[i]["action"])
        if at_end or current != run_action:
            run_end = i - 1
            action_label = first_navigation_action(list(run_action))
            stride = idle_stride if action_label == IDLE_ACTION else motion_stride
            for j in range(run_start, run_end + 1, stride):
                indices.add(j)
            indices.add(run_start)
            indices.add(run_end)
            if run_start > 0:
                indices.add(run_start - 1)
            if run_end < len(data) - 1:
                indices.add(run_end + 1)

            run_start = i
            if not at_end:
                run_action = current

    sorted_indices = sorted(indices)
    densified = [sorted_indices[0]]
    prev = sorted_indices[0]
    for idx in sorted_indices[1:]:
        while idx - prev > max_gap:
            prev += max_gap
            densified.append(prev)
        densified.append(idx)
        prev = idx
    return sorted(set(densified))


def _inject_visual_novelty_indices(
    data: list[dict],
    image_dir: Path,
    base_indices: set[int],
    embedder: VPREmbedder,
    novelty_stride: int,
    novelty_threshold: float,
) -> set[int]:
    if not data:
        return base_indices

    indices = set(base_indices)
    last_feat = None
    last_idx = 0
    for idx in range(0, len(data), novelty_stride):
        img_path = image_dir / data[idx]["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        feat = embedder.extract(img)
        if last_feat is None:
            indices.add(idx)
            last_feat = feat
            last_idx = idx
            continue
        similarity = float(feat @ last_feat)
        if similarity < novelty_threshold:
            indices.add(idx)
            indices.add(last_idx)
            last_feat = feat
            last_idx = idx
    indices.add(len(data) - 1)
    return indices


def _inject_straight_anchor_indices(
    data: list[dict],
    base_indices: set[int],
    anchor_stride: int,
    run_min_len: int,
) -> set[int]:
    """
    Add uniform anchors inside long straight-motion runs so routing cost does not
    depend only on where appearance changed.
    """
    if not data:
        return base_indices
    indices = set(base_indices)
    run_start = 0
    run_label = first_navigation_action(data[0]["action"])

    def flush_run(start: int, end: int, label: str):
        run_len = end - start + 1
        if label not in {"FORWARD", "BACKWARD"}:
            return
        if run_len < run_min_len:
            return
        for j in range(start, end + 1, anchor_stride):
            indices.add(j)
        indices.add(end)

    for i in range(1, len(data) + 1):
        at_end = i == len(data)
        cur = None if at_end else first_navigation_action(data[i]["action"])
        if at_end or cur != run_label:
            flush_run(run_start, i - 1, run_label)
            run_start = i
            if not at_end:
                run_label = cur
    indices.add(0)
    indices.add(len(data) - 1)
    return indices


def select_keyframe_indices(
    data: list[dict],
    image_dir: Path,
    embedder: VPREmbedder,
    motion_stride: int = 4,
    idle_stride: int = 20,
    max_gap: int = 12,
    novelty_stride: int = 20,
    novelty_threshold: float = 0.80,
    max_keyframes: int = 2200,
    straight_anchor_stride: int = 18,
    straight_run_min_len: int = 54,
) -> list[int]:
    action_indices = _build_action_keyframe_indices(
        data,
        motion_stride=motion_stride,
        idle_stride=idle_stride,
        max_gap=max_gap,
    )
    merged = _inject_visual_novelty_indices(
        data,
        image_dir=image_dir,
        base_indices=set(action_indices),
        embedder=embedder,
        novelty_stride=novelty_stride,
        novelty_threshold=novelty_threshold,
    )
    merged = _inject_straight_anchor_indices(
        data=data,
        base_indices=merged,
        anchor_stride=straight_anchor_stride,
        run_min_len=straight_run_min_len,
    )

    sorted_indices = sorted(merged)
    densified = [sorted_indices[0]]
    prev = sorted_indices[0]
    for idx in sorted_indices[1:]:
        while idx - prev > max_gap:
            prev += max_gap
            densified.append(prev)
        densified.append(idx)
        prev = idx
    final_indices = sorted(set(densified))
    return downsample_indices_with_budget(
        data=data,
        indices=final_indices,
        max_keyframes=max_keyframes,
    )


def geometric_inlier_ratio(img_a: np.ndarray, img_b: np.ndarray, orb: cv2.ORB) -> float:
    def wall_mask(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        side_w = max(12, int(w * WALL_WIDTH_RATIO))
        y0 = int(h * 0.12)
        y1 = int(h * 0.90)
        mask[y0:y1, :side_w] = 255
        mask[y0:y1, w - side_w :] = 255
        return mask

    mask_a = wall_mask(img_a)
    mask_b = wall_mask(img_b)
    kp_a, des_a = orb.detectAndCompute(img_a, mask_a)
    kp_b, des_b = orb.detectAndCompute(img_b, mask_b)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 8:
        return 0.0

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    _, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 1.5, 0.99)
    if mask is None:
        return 0.0
    inliers = int(mask.sum())
    return float(inliers / max(len(good), 1))


def _temporal_motion_step(action_hint: str, gap: int, max_gap: int) -> float:
    if action_hint == IDLE_ACTION:
        return max(0.2, gap / float(max_gap * 4))
    return max(1.0, gap / float(max_gap))


def _integrate_initial_layout(
    keyframes: list[Keyframe],
    graph: nx.Graph,
    max_gap: int,
) -> tuple[np.ndarray, list[int]]:
    heading = 1  # north
    headings = [heading]
    points = [np.array([0.0, 0.0], dtype=np.float32)]
    heading_vec = {
        0: np.array([1.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0], dtype=np.float32),
        2: np.array([-1.0, 0.0], dtype=np.float32),
        3: np.array([0.0, -1.0], dtype=np.float32),
    }

    for left, right in zip(keyframes[:-1], keyframes[1:]):
        edge = graph[left.node_id][right.node_id]
        action = edge.get("action_hint", IDLE_ACTION)
        if action == "LEFT":
            heading = (heading + 1) % 4
        elif action == "RIGHT":
            heading = (heading - 1) % 4
        elif action == "BACKWARD":
            heading = (heading + 2) % 4

        step = _temporal_motion_step(action, edge.get("gap", right.raw_index - left.raw_index), max_gap)
        points.append(points[-1] + heading_vec[heading] * step)
        headings.append(heading)

    return np.vstack(points), headings


def refine_layout(
    graph: nx.Graph,
    keyframes: list[Keyframe],
    max_gap: int,
    iterations: int = 160,
    loop_gain: float = 1.0,
) -> np.ndarray:
    if not keyframes:
        return np.zeros((0, 2), dtype=np.float32)

    points, headings = _integrate_initial_layout(keyframes, graph, max_gap=max_gap)
    heading_vec = {
        0: np.array([1.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0], dtype=np.float32),
        2: np.array([-1.0, 0.0], dtype=np.float32),
        3: np.array([0.0, -1.0], dtype=np.float32),
    }

    temporal_constraints = []
    for i, (left, right) in enumerate(zip(keyframes[:-1], keyframes[1:])):
        edge = graph[left.node_id][right.node_id]
        action = edge.get("action_hint", IDLE_ACTION)
        step = _temporal_motion_step(action, edge.get("gap", right.raw_index - left.raw_index), max_gap)
        temporal_constraints.append((left.node_id, right.node_id, heading_vec[headings[i + 1]] * step))

    loop_edges = [
        (a, b, float(d.get("geom_score", 0.0)), float(d.get("vpr_score", 0.0)))
        for a, b, d in graph.edges(data=True)
        if d.get("edge_type") == "loop"
    ]

    for _ in range(iterations):
        updated = points.copy()

        for a, b, delta in temporal_constraints:
            midpoint = 0.5 * (points[a] + points[b])
            target_a = midpoint - delta / 2.0
            target_b = midpoint + delta / 2.0
            updated[a] += 0.20 * (target_a - points[a])
            updated[b] += 0.20 * (target_b - points[b])

        for a, b, geom_score, vpr_score in loop_edges:
            score = 0.5 * geom_score + 0.5 * vpr_score
            target_dist = max(0.6, 1.8 - score)
            diff = points[b] - points[a]
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            pull = 0.10 * loop_gain * (dist - target_dist) * (diff / dist)
            updated[a] += pull
            updated[b] -= pull

        for i in range(1, len(points) - 1):
            neighbor_mean = 0.5 * (points[i - 1] + points[i + 1])
            updated[i] += 0.08 * (neighbor_mean - points[i])

        updated[0] = points[0]
        points = updated

    points[:, 0] = np.round(points[:, 0], 2)
    points[:, 1] = np.round(points[:, 1], 2)
    return points


class MapBuilder:
    def __init__(
        self,
        data_info_path: Path,
        image_dir: Path,
        cache_dir: Path,
        use_cache: bool = True,
        rebuild_map: bool = False,
        motion_stride: int = 4,
        idle_stride: int = 20,
        max_gap: int = 12,
        top_k_loops: int = 24,
        min_loop_gap: int = 18,
        straight_anchor_stride: int = 18,
        straight_run_min_len: int = 54,
    ):
        self.data_info_path = data_info_path
        self.image_dir = image_dir
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.rebuild_map = rebuild_map
        self.motion_stride = motion_stride
        self.idle_stride = idle_stride
        self.max_gap = max_gap
        self.top_k_loops = top_k_loops
        self.min_loop_gap = min_loop_gap
        self.straight_anchor_stride = straight_anchor_stride
        self.straight_run_min_len = straight_run_min_len
        self.embedder = VPREmbedder()
        self.orb = cv2.ORB_create(1200)
        self.loop_candidates_proposed = 0
        self.loop_candidates_verified = 0

        self.keyframes_file = self.cache_dir / "keyframes.pkl"
        self.features_file = self.cache_dir / "features.npy"
        self.wall_left_file = self.cache_dir / "wall_left.npy"
        self.wall_right_file = self.cache_dir / "wall_right.npy"
        self.graph_file = self.cache_dir / "pose_graph.pkl"
        self.layout_file = self.cache_dir / "map_layout.npy"
        self.meta_file = self.cache_dir / "meta.json"

    def _cache_exists(self) -> bool:
        return (
            self.keyframes_file.exists()
            and self.features_file.exists()
            and self.wall_left_file.exists()
            and self.wall_right_file.exists()
            and self.graph_file.exists()
            and self.layout_file.exists()
        )

    def _load_data(self) -> list[dict]:
        with open(self.data_info_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_keyframes(self, data: list[dict]) -> tuple[list[Keyframe], list[Path]]:
        indices = select_keyframe_indices(
            data=data,
            image_dir=self.image_dir,
            embedder=self.embedder,
            motion_stride=self.motion_stride,
            idle_stride=self.idle_stride,
            max_gap=self.max_gap,
            straight_anchor_stride=self.straight_anchor_stride,
            straight_run_min_len=self.straight_run_min_len,
        )
        keyframes: list[Keyframe] = []
        image_paths: list[Path] = []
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
            image_paths.append(self.image_dir / entry["image"])
        return keyframes, image_paths

    def _build_graph(
        self,
        data: list[dict],
        keyframes: list[Keyframe],
        features: np.ndarray,
    ) -> nx.Graph:
        graph = nx.Graph()
        for frame in keyframes:
            graph.add_node(
                frame.node_id,
                raw_index=frame.raw_index,
                image_name=frame.image_name,
                action=frame.action,
            )

        images = [cv2.imread(str(self.image_dir / frame.image_name)) for frame in keyframes]
        for left, right in zip(keyframes[:-1], keyframes[1:]):
            span = data[left.raw_index : right.raw_index + 1]
            action_hint = infer_transition_action(
                entries=span,
                left_action=left.action,
                right_action=right.action,
            )
            gap = right.raw_index - left.raw_index

            img_a = images[left.node_id]
            img_b = images[right.node_id]
            geom_score = geometric_inlier_ratio(img_a, img_b, self.orb) if img_a is not None and img_b is not None else 0.0
            uncertainty = float(np.clip(1.0 - geom_score, 0.08, 1.0))
            weight = max(1.0, gap / float(self.max_gap)) * (1.0 + 0.45 * uncertainty)
            distance_cost = max(1.0, float(gap))
            graph.add_edge(
                left.node_id,
                right.node_id,
                edge_type="temporal",
                action_hint=action_hint,
                weight=float(weight),
                distance_cost=distance_cost,
                uncertainty=uncertainty,
                geom_score=geom_score,
                gap=gap,
            )

        loops = self._select_loop_edges(features=features, images=images)
        for score, geom_score, i, j in loops:
            uncertainty = float(np.clip(1.0 - 0.5 * (score + geom_score), 0.05, 0.95))
            weight = float(1.3 + (1.0 - score) + 0.3 * (1.0 - geom_score))
            gap = abs(keyframes[j].raw_index - keyframes[i].raw_index)
            distance_cost = max(3.0, 0.30 * float(gap))
            graph.add_edge(
                i,
                j,
                edge_type="loop",
                action_hint=LOOP_ACTION,
                weight=weight,
                distance_cost=distance_cost,
                uncertainty=uncertainty,
                vpr_score=score,
                geom_score=geom_score,
                gap=gap,
            )
        return graph

    def _build_wall_feature_mats(self, image_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        left_list: list[np.ndarray] = []
        right_list: list[np.ndarray] = []

        # infer descriptor dim from embedder output
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        dummy_dim = int(self.embedder.extract(dummy).shape[0])
        zero_band = np.zeros((len(WALL_BANDS), dummy_dim), dtype=np.float32)

        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                left_list.append(zero_band.copy())
                right_list.append(zero_band.copy())
                continue
            left_band, right_band = extract_wall_band_features(self.embedder, img)
            left_list.append(left_band)
            right_list.append(right_band)
        return np.stack(left_list).astype(np.float32), np.stack(right_list).astype(np.float32)

    def _select_loop_edges(
        self,
        features: np.ndarray,
        images: list[np.ndarray | None],
    ) -> list[tuple[float, float, int, int]]:
        n = len(features)
        if n < 2:
            return []

        candidates: list[tuple[float, int, int]] = []
        per_row = 6
        chunk_size = 256
        self.loop_candidates_proposed = 0
        self.loop_candidates_verified = 0
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sim = features[start:end] @ features.T
            for local_row, row in enumerate(sim):
                i = start + local_row
                lo = max(0, i - self.min_loop_gap)
                hi = min(n, i + self.min_loop_gap + 1)
                row[lo:hi] = -1.0
                row[: i + 1] = -1.0
                if np.all(row <= -1.0):
                    continue
                k = min(per_row, n - i - 1)
                if k <= 0:
                    continue
                top_idx = np.argpartition(row, -k)[-k:]
                for j in top_idx:
                    score = float(row[j])
                    if score <= 0:
                        continue
                    candidates.append((score, i, int(j)))

        candidates.sort(reverse=True)
        accepted: list[tuple[float, float, int, int]] = []
        used: set[tuple[int, int]] = set()
        for score, i, j in candidates:
            pair = (min(i, j), max(i, j))
            if pair in used:
                continue
            self.loop_candidates_proposed += 1
            img_a = images[pair[0]]
            img_b = images[pair[1]]
            if img_a is None or img_b is None:
                continue
            geom_score = geometric_inlier_ratio(img_a, img_b, self.orb)
            if geom_score < 0.18:
                continue
            used.add(pair)
            accepted.append((score, geom_score, pair[0], pair[1]))
            self.loop_candidates_verified += 1
            if len(accepted) >= self.top_k_loops:
                break
        return accepted

    def _save_cache(self, artifacts: MappingArtifacts):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(self.keyframes_file, "wb") as f:
            pickle.dump([asdict(kf) for kf in artifacts.keyframes], f)
        np.save(self.features_file, artifacts.features)
        np.save(self.wall_left_file, artifacts.wall_left)
        np.save(self.wall_right_file, artifacts.wall_right)
        with open(self.graph_file, "wb") as f:
            pickle.dump(artifacts.graph, f)
        np.save(self.layout_file, artifacts.layout)
        meta = {
            "raw_frames": len(artifacts.data),
            "keyframes": len(artifacts.keyframes),
            "nodes": artifacts.graph.number_of_nodes(),
            "edges": artifacts.graph.number_of_edges(),
            "loop_edges": sum(
                1 for _, _, d in artifacts.graph.edges(data=True) if d.get("edge_type") == "loop"
            ),
            "loop_candidates_proposed": self.loop_candidates_proposed,
            "loop_candidates_verified": self.loop_candidates_verified,
            "loop_precision_estimate": (
                float(self.loop_candidates_verified / max(self.loop_candidates_proposed, 1))
            ),
        }
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _load_cache(self, data: list[dict]) -> MappingArtifacts:
        with open(self.keyframes_file, "rb") as f:
            keyframes_raw = pickle.load(f)
        keyframes = [Keyframe(**obj) for obj in keyframes_raw]
        features = np.load(self.features_file)
        wall_left = np.load(self.wall_left_file)
        wall_right = np.load(self.wall_right_file)
        with open(self.graph_file, "rb") as f:
            graph = pickle.load(f)
        layout = np.load(self.layout_file)
        return MappingArtifacts(
            keyframes=keyframes,
            features=features,
            wall_left=wall_left,
            wall_right=wall_right,
            graph=graph,
            layout=layout,
            data=data,
        )

    def build(self) -> MappingArtifacts:
        data = self._load_data()
        if self.use_cache and not self.rebuild_map and self._cache_exists():
            return self._load_cache(data=data)

        keyframes, image_paths = self._build_keyframes(data=data)
        features = self.embedder.extract_batch(image_paths=image_paths)
        wall_left, wall_right = self._build_wall_feature_mats(image_paths=image_paths)
        graph = self._build_graph(data=data, keyframes=keyframes, features=features)
        layout = refine_layout(graph=graph, keyframes=keyframes, max_gap=self.max_gap, iterations=180)

        artifacts = MappingArtifacts(
            keyframes=keyframes,
            features=features,
            wall_left=wall_left,
            wall_right=wall_right,
            graph=graph,
            layout=layout,
            data=data,
        )
        self._save_cache(artifacts=artifacts)
        return artifacts
