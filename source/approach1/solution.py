"""
Approach 1: assisted topological navigation.

This player keeps the robot under manual keyboard control while providing
navigation hints derived from the exploration trajectory. It compresses the
recorded exploration run into keyframes, builds a topological graph, localizes
the live camera view against that graph, estimates the goal from the target
images, and shows the driver the next recommended move.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import pickle

import cv2
import networkx as nx
import numpy as np
import pygame
from vis_nav_game import Action, Phase, Player


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent
DATA_DIR = PROJECT_DIR / "data" / "exploration_data"
DATA_INFO = DATA_DIR / "data_info.json"
IMAGE_DIR = DATA_DIR / "images"
CACHE_DIR = SOURCE_DIR / "cache"

NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
IDLE_ACTION = "IDLE"
SHORTCUT_ACTION = "VISUAL REJOIN"
LOCALIZATION_HISTORY = 5
MIN_LOCALIZE_SCORE = 0.45
RELOCALIZE_MARGIN = 0.015
PANEL_TITLE = "Approach1 Assistant"
MAP_PANEL_SIZE = (360, 360)


@dataclass
class Keyframe:
    node_id: int
    raw_index: int
    image_name: str
    action: str


class CompactVisualExtractor:
    """Simple deterministic embedding with no external model downloads."""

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
        feats = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                feats.append(np.zeros(self.gray_size[0] * self.gray_size[1] + 32, dtype=np.float32))
                continue
            feats.append(self.extract(img))
        return np.vstack(feats).astype(np.float32)


def first_navigation_action(actions: list[str]) -> str:
    for action in actions:
        if action in NAV_ACTIONS:
            return action
    return IDLE_ACTION


def reverse_action(action: str) -> str:
    reverse = {
        "FORWARD": "BACKWARD",
        "BACKWARD": "FORWARD",
        "LEFT": "RIGHT",
        "RIGHT": "LEFT",
    }
    return reverse.get(action, IDLE_ACTION)


def summarize_actions(entries: list[dict]) -> str:
    counts = Counter(first_navigation_action(entry["action"]) for entry in entries)
    for preferred in ("FORWARD", "LEFT", "RIGHT", "BACKWARD", "IDLE"):
        if counts[preferred]:
            return preferred
    return IDLE_ACTION


def build_keyframe_indices(
    data: list[dict],
    motion_stride: int = 4,
    idle_stride: int = 20,
    max_gap: int = 12,
) -> list[int]:
    """Sample keyframes aggressively while preserving route structure."""
    if not data:
        return []

    indices = {0, len(data) - 1}
    last_kept = 0
    run_start = 0
    run_action = tuple(data[0]["action"])

    for i in range(1, len(data) + 1):
        at_end = i == len(data)
        current_action = None if at_end else tuple(data[i]["action"])
        if at_end or current_action != run_action:
            run_end = i - 1
            action_label = first_navigation_action(list(run_action))
            stride = idle_stride if action_label == IDLE_ACTION else motion_stride
            for j in range(run_start, run_end + 1, stride):
                indices.add(j)
            indices.add(run_end)
            if run_start > 0:
                indices.add(run_start)
                indices.add(max(run_start - 1, 0))
            if run_end < len(data) - 1:
                indices.add(min(run_end + 1, len(data) - 1))
            run_start = i
            if not at_end:
                run_action = current_action

    sorted_indices = sorted(indices)
    densified = [sorted_indices[0]]
    last_kept = sorted_indices[0]
    for idx in sorted_indices[1:]:
        while idx - last_kept > max_gap:
            last_kept += max_gap
            densified.append(last_kept)
        densified.append(idx)
        last_kept = idx
    return sorted(set(densified))


def select_shortcut_pairs(
    features: np.ndarray,
    top_k: int,
    min_gap: int,
    per_row: int = 6,
    chunk_size: int = 256,
) -> list[tuple[float, int, int]]:
    if top_k <= 0 or len(features) < 2:
        return []

    n = len(features)
    candidates: list[tuple[float, int, int]] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = features[start:end] @ features.T
        for local_row, row in enumerate(sim):
            i = start + local_row
            lo = max(0, i - min_gap)
            hi = min(n, i + min_gap + 1)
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
    deduped: list[tuple[float, int, int]] = []
    used = set()
    for score, i, j in candidates:
        pair = (min(i, j), max(i, j))
        if pair in used:
            continue
        used.add(pair)
        deduped.append((score, pair[0], pair[1]))
        if len(deduped) >= top_k:
            break
    return deduped


def similarity_top2(features: np.ndarray, query: np.ndarray) -> tuple[int, float, float]:
    scores = features @ query
    if len(scores) == 1:
        return 0, float(scores[0]), 0.0
    top_idx = np.argpartition(scores, -2)[-2:]
    order = top_idx[np.argsort(scores[top_idx])[::-1]]
    best = int(order[0])
    best_score = float(scores[best])
    second_score = float(scores[int(order[1])])
    return best, best_score, second_score


class AssistedTopologicalNavigator(Player):
    def __init__(
        self,
        motion_stride: int = 4,
        idle_stride: int = 20,
        max_gap: int = 12,
        top_k_shortcuts: int = 18,
        min_shortcut_gap: int = 20,
    ):
        self.motion_stride = motion_stride
        self.idle_stride = idle_stride
        self.max_gap = max_gap
        self.top_k_shortcuts = top_k_shortcuts
        self.min_shortcut_gap = min_shortcut_gap

        self.fpv: np.ndarray | None = None
        self.last_act = Action.IDLE
        self.screen = None
        self.keymap = None

        self.extractor = CompactVisualExtractor()
        self.raw_data: list[dict] | None = None
        self.keyframes: list[Keyframe] = []
        self.image_paths: list[Path] = []
        self.features: np.ndarray | None = None
        self.G: nx.Graph | None = None

        self.goal_node: int | None = None
        self.goal_candidates: list[int] = []
        self.current_node: int | None = None
        self.current_score = 0.0
        self.current_margin = 0.0
        self.localization_history: deque[int] = deque(maxlen=LOCALIZATION_HISTORY)
        self.last_path: list[int] = []
        self.last_hint = "BUILDING MAP"
        self.last_status = ""
        self.last_confidence = "LOW"
        self.map_points: np.ndarray | None = None
        self.map_base_panel: np.ndarray | None = None

        super().__init__()

    def reset(self):
        self.fpv = None
        self.last_act = Action.IDLE
        self.screen = None
        self.current_node = None
        self.current_score = 0.0
        self.current_margin = 0.0
        self.last_path = []
        self.last_hint = "BUILDING MAP"
        self.last_status = ""
        self.last_confidence = "LOW"
        self.map_base_panel = None
        self.localization_history.clear()

        pygame.init()
        self.keymap = {
            pygame.K_LEFT: Action.LEFT,
            pygame.K_RIGHT: Action.RIGHT,
            pygame.K_UP: Action.FORWARD,
            pygame.K_DOWN: Action.BACKWARD,
            pygame.K_SPACE: Action.CHECKIN,
            pygame.K_ESCAPE: Action.QUIT,
        }

    def act(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.last_act = Action.QUIT
                return Action.QUIT
            if event.type == pygame.KEYDOWN:
                if event.key in self.keymap:
                    self.last_act |= self.keymap[event.key]
                else:
                    self.show_target_images()
            if event.type == pygame.KEYUP and event.key in self.keymap:
                self.last_act ^= self.keymap[event.key]
        return self.last_act

    def see(self, fpv):
        if fpv is None or len(fpv.shape) < 3:
            return

        self.fpv = fpv
        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))

        pygame.display.set_caption("Approach1: fpv")
        rgb = pygame.image.frombuffer(fpv[:, :, ::-1].tobytes(), fpv.shape[1::-1], "RGB")
        self.screen.blit(rgb, (0, 0))
        pygame.display.update()

        if self._state and self._state[1] == Phase.NAVIGATION and self.features is not None:
            self._update_navigation_state()
            self.display_assistant_panel()

    def set_target_images(self, images):
        super().set_target_images(images)
        self.show_target_images()
        if images and self.features is not None and self.goal_node is None:
            self._setup_goal()

    def pre_navigation(self):
        super().pre_navigation()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._load_or_build_navigation_assets()
        self._setup_goal()

    def show_target_images(self):
        targets = self.get_target_images()
        if not targets:
            return
        top = cv2.hconcat(targets[:2])
        bottom = cv2.hconcat(targets[2:])
        img = cv2.vconcat([top, bottom])
        h, w = img.shape[:2]
        cv2.line(img, (w // 2, 0), (w // 2, h), (0, 0, 0), 2)
        cv2.line(img, (0, h // 2), (w, h // 2), (0, 0, 0), 2)
        for label, pos in (
            ("Front", (10, 25)),
            ("Right", (w // 2 + 10, 25)),
            ("Back", (10, h // 2 + 25)),
            ("Left", (w // 2 + 10, h // 2 + 25)),
        ):
            cv2.putText(img, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imshow("Approach1 Targets", img)
        cv2.waitKey(1)

    def _load_or_build_navigation_assets(self):
        cache_name = (
            f"assets_ms{self.motion_stride}_is{self.idle_stride}"
            f"_mg{self.max_gap}_tk{self.top_k_shortcuts}_sg{self.min_shortcut_gap}.pkl"
        )
        cache_path = CACHE_DIR / cache_name
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                payload = pickle.load(f)
            self.raw_data = payload["raw_data"]
            self.keyframes = [Keyframe(**item) for item in payload["keyframes"]]
            self.features = payload["features"]
            self.G = payload["graph"]
            self.map_points = payload.get("map_points")
            self.image_paths = [IMAGE_DIR / frame.image_name for frame in self.keyframes]
            print(
                f"Loaded cached graph: {len(self.keyframes)} keyframes, "
                f"{self.G.number_of_edges()} edges"
            )
            if self.map_points is None:
                self.map_points = self._reconstruct_map_points()
            self.map_base_panel = self._render_map_base()
            return

        with open(DATA_INFO, "r", encoding="utf-8") as f:
            self.raw_data = json.load(f)
        keyframe_indices = build_keyframe_indices(
            self.raw_data,
            motion_stride=self.motion_stride,
            idle_stride=self.idle_stride,
            max_gap=self.max_gap,
        )
        self.keyframes = []
        self.image_paths = []
        for node_id, raw_index in enumerate(keyframe_indices):
            entry = self.raw_data[raw_index]
            frame = Keyframe(
                node_id=node_id,
                raw_index=raw_index,
                image_name=entry["image"],
                action=first_navigation_action(entry["action"]),
            )
            self.keyframes.append(frame)
            self.image_paths.append(IMAGE_DIR / entry["image"])

        print(f"Selected {len(self.keyframes)} keyframes from {len(self.raw_data)} frames")
        self.features = self.extractor.extract_batch(self.image_paths)
        self.G = self._build_graph()
        self.map_points = self._reconstruct_map_points()
        self.map_base_panel = self._render_map_base()

        payload = {
            "raw_data": self.raw_data,
            "keyframes": [frame.__dict__ for frame in self.keyframes],
            "features": self.features,
            "graph": self.G,
            "map_points": self.map_points,
        }
        with open(cache_path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Saved approach1 cache -> {cache_path}")

    def _build_graph(self) -> nx.Graph:
        G = nx.Graph()
        for frame in self.keyframes:
            G.add_node(
                frame.node_id,
                raw_index=frame.raw_index,
                image_name=frame.image_name,
                action=frame.action,
            )

        for left, right in zip(self.keyframes[:-1], self.keyframes[1:]):
            raw_span = self.raw_data[left.raw_index : right.raw_index + 1]
            dominant = summarize_actions(raw_span)
            gap = right.raw_index - left.raw_index
            weight = max(1.0, gap / float(self.max_gap))
            G.add_edge(
                left.node_id,
                right.node_id,
                edge_type="temporal",
                weight=weight,
                action=dominant,
                gap=gap,
            )

        shortcuts = select_shortcut_pairs(
            self.features,
            top_k=self.top_k_shortcuts,
            min_gap=self.min_shortcut_gap,
        )
        for score, i, j in shortcuts:
            weight = max(1.2, 3.0 - 2.0 * score)
            G.add_edge(
                i,
                j,
                edge_type="visual",
                weight=weight,
                action=SHORTCUT_ACTION,
                score=score,
            )

        print(
            f"Graph ready: {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges ({len(shortcuts)} visual)"
        )
        return G

    def _integrate_dead_reckoning(self) -> np.ndarray:
        positions = [np.array([0.0, 0.0], dtype=np.float32)]
        heading = np.array([1.0, 0.0], dtype=np.float32)
        turn_left = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)
        turn_right = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)

        for left, right in zip(self.keyframes[:-1], self.keyframes[1:]):
            edge = self.G[left.node_id][right.node_id]
            action = edge.get("action", IDLE_ACTION)
            gap = max(1, right.raw_index - left.raw_index)

            if action == "LEFT":
                heading = turn_left @ heading
            elif action == "RIGHT":
                heading = turn_right @ heading
            elif action == "BACKWARD":
                heading = -heading

            if action == IDLE_ACTION:
                step = heading * (2.0 + gap / 16.0)
            else:
                step = heading * (8.0 + gap / 8.0)
            positions.append(positions[-1] + step)

        return np.vstack(positions)

    def _reconstruct_map_points(self) -> np.ndarray:
        if not self.keyframes:
            return np.zeros((0, 2), dtype=np.float32)

        base = self._integrate_dead_reckoning()
        initial = {idx: base[idx] for idx in range(len(base))}

        layout_graph = nx.Graph()
        for node_id in range(len(self.keyframes)):
            layout_graph.add_node(node_id)
        for a, b, edge in self.G.edges(data=True):
            weight = 2.2 if edge.get("edge_type") == "temporal" else 0.8
            layout_graph.add_edge(a, b, weight=weight)

        pos = nx.spring_layout(
            layout_graph,
            pos=initial,
            iterations=250,
            seed=42,
            weight="weight",
            k=2.5 / max(np.sqrt(len(self.keyframes)), 1.0),
        )
        ordered = np.array([pos[i] for i in range(len(self.keyframes))], dtype=np.float32)

        blend = 0.65 * ordered + 0.35 * base
        for _ in range(2):
            smooth = blend.copy()
            for i in range(1, len(blend) - 1):
                smooth[i] = 0.2 * blend[i - 1] + 0.6 * blend[i] + 0.2 * blend[i + 1]
            blend = smooth
        return blend

    def _normalize_map_points(self, width: int, height: int, margin: int = 18) -> np.ndarray:
        if self.map_points is None or len(self.map_points) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        points = self.map_points.astype(np.float32)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        span = np.maximum(maxs - mins, 1e-3)
        scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
        normed = (points - mins) * scale + margin
        normed[:, 1] = height - normed[:, 1]
        return normed

    def _render_map_base(self) -> np.ndarray:
        width, height = MAP_PANEL_SIZE
        panel = np.full((height, width, 3), 245, dtype=np.uint8)
        points = self._normalize_map_points(width, height)
        if len(points) == 0:
            return panel

        for a, b, edge in self.G.edges(data=True):
            pa = tuple(np.round(points[a]).astype(int))
            pb = tuple(np.round(points[b]).astype(int))
            color = (120, 120, 120) if edge.get("edge_type") == "temporal" else (185, 125, 210)
            thickness = 2 if edge.get("edge_type") == "temporal" else 1
            cv2.line(panel, pa, pb, color, thickness, cv2.LINE_AA)

        step = max(1, len(points) // 100)
        for idx in range(0, len(points), step):
            pt = tuple(np.round(points[idx]).astype(int))
            cv2.circle(panel, pt, 2, (75, 125, 225), -1, cv2.LINE_AA)

        cv2.putText(panel, "Reconstructed Maze", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(panel, "Gray=topology  Purple=loop closure", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (85, 85, 85), 1, cv2.LINE_AA)
        return panel

    def _render_navigation_map(self, path: list[int]) -> np.ndarray:
        if self.map_base_panel is None:
            self.map_base_panel = self._render_map_base()
        panel = self.map_base_panel.copy()
        points = self._normalize_map_points(panel.shape[1], panel.shape[0])
        if len(points) == 0:
            return panel

        if len(path) > 1:
            for a, b in zip(path[:-1], path[1:]):
                pa = tuple(np.round(points[a]).astype(int))
                pb = tuple(np.round(points[b]).astype(int))
                cv2.line(panel, pa, pb, (40, 80, 235), 3, cv2.LINE_AA)

        if self.goal_node is not None:
            goal_pt = tuple(np.round(points[self.goal_node]).astype(int))
            cv2.circle(panel, goal_pt, 7, (50, 205, 60), -1, cv2.LINE_AA)
            cv2.putText(panel, "Goal", (goal_pt[0] + 8, goal_pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (35, 140, 35), 1, cv2.LINE_AA)

        if self.current_node is not None:
            cur_pt = tuple(np.round(points[self.current_node]).astype(int))
            cv2.circle(panel, cur_pt, 7, (40, 40, 220), -1, cv2.LINE_AA)
            cv2.putText(panel, "You", (cur_pt[0] + 8, cur_pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 180), 1, cv2.LINE_AA)

        return panel

    def _setup_goal(self):
        targets = self.get_target_images()
        if not targets or self.features is None:
            return
        target_feats = np.vstack([self.extractor.extract(img) for img in targets[:4]])
        scores = (self.features @ target_feats.T).mean(axis=1)
        self.goal_node = int(np.argmax(scores))
        top_idx = np.argpartition(scores, -min(5, len(scores)))[-min(5, len(scores)) :]
        self.goal_candidates = [int(i) for i in top_idx[np.argsort(scores[top_idx])[::-1]]]
        print(
            f"Goal node: {self.goal_node} "
            f"(top candidates: {self.goal_candidates[:3]})"
        )

    def _localize_current_view(self) -> tuple[int, float, float]:
        query = self.extractor.extract(self.fpv)
        return similarity_top2(self.features, query)

    def _update_navigation_state(self):
        if self.goal_node is None:
            self.last_hint = "WAITING FOR TARGET"
            self.last_status = "Set target images to compute a route."
            return

        best, best_score, second_score = self._localize_current_view()
        margin = best_score - second_score
        self.localization_history.append(best)

        stable_best = Counter(self.localization_history).most_common(1)[0][0]
        should_update = self.current_node is None
        if not should_update and stable_best != self.current_node:
            better = best_score > self.current_score + RELOCALIZE_MARGIN
            confident = best_score >= MIN_LOCALIZE_SCORE and margin >= 0.0
            should_update = better or confident
        if should_update:
            self.current_node = stable_best
            self.current_score = best_score
            self.current_margin = margin

        if self.current_node is None:
            self.last_hint = "LOCALIZING"
            self.last_status = "Matching the current view against keyframes."
            return

        self.last_path = self._get_path(self.current_node)
        self.last_hint = self._path_hint(self.last_path)
        self.last_confidence = self._confidence_label(self.current_score, self.current_margin)
        self.last_status = (
            f"loc={self.current_node} sim={self.current_score:.3f} "
            f"margin={self.current_margin:.3f}"
        )

    def _get_path(self, start: int) -> list[int]:
        if self.goal_node is None:
            return [start]
        try:
            return nx.shortest_path(self.G, start, self.goal_node, weight="weight")
        except nx.NetworkXNoPath:
            return [start]

    def _path_hint(self, path: list[int]) -> str:
        if not path:
            return "NO ROUTE"
        if len(path) == 1:
            if self.current_score >= 0.55:
                return "AT GOAL - PRESS SPACE"
            return "POSSIBLY AT GOAL"
        edge = self.G[path[0]][path[1]]
        if edge["edge_type"] == "visual":
            return SHORTCUT_ACTION
        return edge.get("action", IDLE_ACTION)

    def _confidence_label(self, score: float, margin: float) -> str:
        if score >= 0.70 and margin >= 0.03:
            return "HIGH"
        if score >= 0.58 and margin >= 0.015:
            return "MED"
        return "LOW"

    def _load_img(self, node_id: int) -> np.ndarray | None:
        if node_id is None or node_id < 0 or node_id >= len(self.image_paths):
            return None
        return cv2.imread(str(self.image_paths[node_id]))

    def display_assistant_panel(self):
        if self.fpv is None or self.current_node is None:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        aa = cv2.LINE_AA
        tile_w, tile_h = 260, 195
        small_w, small_h = 104, 117
        preview_count = 5
        panel_w = tile_w * 3

        path = self.last_path or [self.current_node]
        hops = max(0, len(path) - 1)
        temporal_steps = 0
        visual_steps = 0
        preview_edges: list[tuple[str, str]] = []
        for a, b in zip(path[:-1], path[1:]):
            edge = self.G[a][b]
            if edge["edge_type"] == "temporal":
                temporal_steps += 1
            else:
                visual_steps += 1
            preview_edges.append((edge["edge_type"], edge.get("action", IDLE_ACTION)))

        bar = np.zeros((52, panel_w, 3), dtype=np.uint8)
        if self.last_confidence == "HIGH":
            bar[:] = (40, 100, 25)
        elif self.last_confidence == "MED":
            bar[:] = (20, 75, 120)
        else:
            bar[:] = (25, 35, 110)
        title = (
            f"Node {self.current_node}  |  Goal {self.goal_node}  |  "
            f"{hops} hops ({temporal_steps}t + {visual_steps}v)  |  Next: {self.last_hint}"
        )
        cv2.putText(bar, title, (8, 21), font, 0.48, (255, 255, 255), 1, aa)
        cv2.putText(
            bar,
            f"Confidence {self.last_confidence}  |  {self.last_status}",
            (8, 41),
            font,
            0.45,
            (225, 225, 225),
            1,
            aa,
        )

        def thumb(img: np.ndarray | None, label: str, color: tuple[int, int, int], extra: str = ""):
            if img is None:
                img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            tile = cv2.resize(img, (tile_w, tile_h))
            cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), color, 2)
            cv2.putText(tile, label, (8, 22), font, 0.55, color, 1, aa)
            if extra:
                cv2.putText(tile, extra, (8, 44), font, 0.45, (220, 220, 220), 1, aa)
            return tile

        current_match = self._load_img(self.current_node)
        goal_match = self._load_img(self.goal_node) if self.goal_node is not None else None
        row1 = cv2.hconcat(
            [
                thumb(self.fpv, "Live FPV", (255, 255, 255)),
                thumb(
                    current_match,
                    f"Best Match: node {self.current_node}",
                    (0, 255, 0),
                    f"sim={self.current_score:.3f} margin={self.current_margin:.3f}",
                ),
                thumb(goal_match, f"Goal Match: node {self.goal_node}", (0, 140, 255)),
            ]
        )

        map_panel = self._render_navigation_map(path)
        map_panel = cv2.resize(map_panel, (tile_w, tile_h))

        cells = []
        preview_nodes = path[1 : 1 + preview_count]
        for idx in range(preview_count):
            if idx < len(preview_nodes):
                node_id = preview_nodes[idx]
                img = self._load_img(node_id)
                if img is None:
                    img = np.zeros((small_h, small_w, 3), dtype=np.uint8)
                cell = cv2.resize(img, (small_w, small_h))
                edge_type, action = preview_edges[idx]
                color = (0, 220, 220) if edge_type == "temporal" else (200, 100, 255)
                cv2.rectangle(cell, (0, 0), (small_w - 1, small_h - 1), color, 1)
                cv2.putText(cell, f"+{idx + 1} node {node_id}", (4, 16), font, 0.38, (255, 255, 255), 1, aa)
                cv2.putText(cell, action, (4, 34), font, 0.38, color, 1, aa)
            else:
                cell = np.zeros((small_h, small_w, 3), dtype=np.uint8)
            cells.append(cell)
        row2 = cv2.hconcat(cells)
        right_col = cv2.vconcat([row2, np.zeros((tile_h - small_h, row2.shape[1], 3), dtype=np.uint8)])
        row2_full = cv2.hconcat([map_panel, right_col])
        if row2_full.shape[1] < panel_w:
            pad = np.zeros((row2_full.shape[0], panel_w - row2_full.shape[1], 3), dtype=np.uint8)
            row2_full = cv2.hconcat([row2_full, pad])

        panel = cv2.vconcat([bar, row1, row2_full])
        cv2.imshow(PANEL_TITLE, panel)
        cv2.waitKey(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion-stride", type=int, default=4)
    parser.add_argument("--idle-stride", type=int, default=20)
    parser.add_argument("--max-gap", type=int, default=12)
    parser.add_argument("--top-k-shortcuts", type=int, default=18)
    parser.add_argument("--min-shortcut-gap", type=int, default=20)
    args = parser.parse_args()

    import vis_nav_game

    vis_nav_game.play(
        the_player=AssistedTopologicalNavigator(
            motion_stride=args.motion_stride,
            idle_stride=args.idle_stride,
            max_gap=args.max_gap,
            top_k_shortcuts=args.top_k_shortcuts,
            min_shortcut_gap=args.min_shortcut_gap,
        )
    )
