from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import pygame
from vis_nav_game import Action, Phase, Player

SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent

try:
    from .orbslam_backend import ORBSLAM3Backend, ORBTrackResult
    from ..approach2.planner import GraphPlanner
    from ..approach2.ui import AssistUI
except ImportError:
    sys.path.append(str(SOURCE_DIR.parent))
    from orbslam_backend import ORBSLAM3Backend, ORBTrackResult
    from approach2.planner import GraphPlanner
    from approach2.ui import AssistUI

EXPL_DIR = PROJECT_DIR / "data" / "exploration_data"
CACHE_DIR = SOURCE_DIR / "cache"
DEFAULT_ORB_VOCAB = Path("C:/ORB_SLAM3/Vocabulary/ORBvoc.txt")

NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
ACTION_HINT_TO_FLAG = {
    "FORWARD": Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT": Action.LEFT,
    "RIGHT": Action.RIGHT,
    "AT_GOAL": Action.CHECKIN,
}


def _resolve_exploration_paths() -> tuple[Path, Path]:
    candidates = [
        (EXPL_DIR / "data_info.json", EXPL_DIR / "images"),
        (EXPL_DIR / "traj_0" / "data_info.json", EXPL_DIR / "traj_0"),
    ]
    for info, image_dir in candidates:
        if info.exists() and image_dir.exists():
            return info, image_dir
    raise FileNotFoundError(
        "Could not resolve exploration paths. Expected either "
        "`data/exploration_data/data_info.json` + `images/` or `traj_0/` format."
    )


def first_nav_action(actions: list[str]) -> str:
    for action in actions:
        if action in NAV_ACTIONS:
            return action
    return "IDLE"


def compact_feature(bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(bgr, (320, 180))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)
    gray_vec = gray_small.astype(np.float32).reshape(-1) / 255.0
    gray_vec -= float(gray_vec.mean())
    n = float(np.linalg.norm(gray_vec))
    if n > 0:
        gray_vec /= n

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = np.concatenate(
        [
            cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten(),
            cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten(),
            cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten(),
        ]
    ).astype(np.float32)
    hsum = float(hist.sum())
    if hsum > 0:
        hist /= hsum

    feat = np.concatenate([gray_vec, hist]).astype(np.float32)
    fn = float(np.linalg.norm(feat))
    if fn > 0:
        feat /= fn
    return feat


@dataclass
class Keyframe:
    node_id: int
    raw_index: int
    image_name: str
    action: str


@dataclass
class MapArtifacts6:
    keyframes: list[Keyframe]
    features: np.ndarray
    graph: nx.Graph
    layout: np.ndarray
    data: list[dict]


def select_keyframes(
    data: list[dict],
    motion_stride: int,
    idle_stride: int,
    max_gap: int,
) -> list[int]:
    if not data:
        return []
    n = len(data)
    indices: set[int] = {0, n - 1}
    run_start = 0
    run_action = tuple(data[0]["action"])

    for i in range(1, n + 1):
        at_end = i == n
        current = None if at_end else tuple(data[i]["action"])
        if at_end or current != run_action:
            run_end = i - 1
            label = first_nav_action(list(run_action))
            stride = idle_stride if label == "IDLE" else motion_stride
            for j in range(run_start, run_end + 1, stride):
                indices.add(j)
            indices.add(run_start)
            indices.add(run_end)
            if run_start > 0:
                indices.add(run_start - 1)
            if run_end < n - 1:
                indices.add(run_end + 1)
            run_start = i
            if not at_end:
                run_action = current

    sorted_idx = sorted(indices)
    densified = [sorted_idx[0]]
    prev = sorted_idx[0]
    for idx in sorted_idx[1:]:
        while idx - prev > max_gap:
            prev += max_gap
            densified.append(prev)
        densified.append(idx)
        prev = idx
    return sorted(set(densified))


def _temporal_step(action_hint: str, gap: int, max_gap: int) -> float:
    if action_hint == "IDLE":
        return max(0.2, gap / float(max_gap * 4))
    return max(1.0, gap / float(max_gap))


def _integrate_layout(keyframes: list[Keyframe], graph: nx.Graph, max_gap: int) -> np.ndarray:
    if not keyframes:
        return np.zeros((0, 2), dtype=np.float32)
    heading = 1
    heading_vec = {
        0: np.array([1.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0], dtype=np.float32),
        2: np.array([-1.0, 0.0], dtype=np.float32),
        3: np.array([0.0, -1.0], dtype=np.float32),
    }
    points = [np.array([0.0, 0.0], dtype=np.float32)]
    for left, right in zip(keyframes[:-1], keyframes[1:]):
        edge = graph[left.node_id][right.node_id]
        action = str(edge.get("action_hint", "FORWARD"))
        if action == "LEFT":
            heading = (heading + 1) % 4
        elif action == "RIGHT":
            heading = (heading - 1) % 4
        elif action == "BACKWARD":
            heading = (heading + 2) % 4
        step = _temporal_step(action, int(edge.get("gap", 1)), max_gap=max_gap)
        points.append(points[-1] + step * heading_vec[heading])
    return np.vstack(points).astype(np.float32)


class MapBuilder6:
    def __init__(
        self,
        data_info_path: Path,
        image_dir: Path,
        cache_dir: Path,
        use_cache: bool = True,
        rebuild_map: bool = False,
        motion_stride: int = 8,
        idle_stride: int = 40,
        max_gap: int = 24,
        loop_top_k: int = 18,
        loop_min_gap: int = 20,
        loop_match_thr: float = 18.0,
    ):
        self.data_info_path = data_info_path
        self.image_dir = image_dir
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.rebuild_map = rebuild_map
        self.motion_stride = motion_stride
        self.idle_stride = idle_stride
        self.max_gap = max_gap
        self.loop_top_k = loop_top_k
        self.loop_min_gap = loop_min_gap
        self.loop_match_thr = loop_match_thr

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.keyframes_file = self.cache_dir / "a6_keyframes.pkl"
        self.features_file = self.cache_dir / "a6_features.npy"
        self.graph_file = self.cache_dir / "a6_graph.pkl"
        self.layout_file = self.cache_dir / "a6_layout.npy"
        self.orb_file = self.cache_dir / "a6_orb.pkl"

    def _can_load(self) -> bool:
        return (
            self.keyframes_file.exists()
            and self.features_file.exists()
            and self.graph_file.exists()
            and self.layout_file.exists()
            and self.orb_file.exists()
        )

    def _read_data(self) -> list[dict]:
        with open(self.data_info_path, encoding="utf-8") as f:
            return json.load(f)

    def build(self) -> MapArtifacts6:
        data = self._read_data()
        if self.use_cache and (not self.rebuild_map) and self._can_load():
            with open(self.keyframes_file, "rb") as f:
                keyframes = pickle.load(f)
            features = np.load(self.features_file)
            with open(self.graph_file, "rb") as f:
                graph = pickle.load(f)
            layout = np.load(self.layout_file)
            return MapArtifacts6(
                keyframes=keyframes,
                features=features,
                graph=graph,
                layout=layout,
                data=data,
            )
        return self._build_from_scratch(data)

    def _build_from_scratch(self, data: list[dict]) -> MapArtifacts6:
        indices = select_keyframes(
            data=data,
            motion_stride=self.motion_stride,
            idle_stride=self.idle_stride,
            max_gap=self.max_gap,
        )
        keyframes: list[Keyframe] = []
        image_paths: list[Path] = []
        for node_id, raw_idx in enumerate(indices):
            entry = data[raw_idx]
            keyframes.append(
                Keyframe(
                    node_id=node_id,
                    raw_index=raw_idx,
                    image_name=entry["image"],
                    action=first_nav_action(entry["action"]),
                )
            )
            image_paths.append(self.image_dir / entry["image"])

        features: list[np.ndarray] = []
        orb = cv2.ORB_create(800)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        orb_descs: list[np.ndarray | None] = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                features.append(np.zeros((32 * 24 + 32,), dtype=np.float32))
                orb_descs.append(None)
                continue
            img = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
            features.append(compact_feature(img))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, des = orb.detectAndCompute(gray, None)
            orb_descs.append(des)
        feat_mat = np.vstack(features).astype(np.float32)

        graph = nx.Graph()
        for kf in keyframes:
            graph.add_node(kf.node_id, raw_index=kf.raw_index, image_name=kf.image_name)

        for left, right in zip(keyframes[:-1], keyframes[1:]):
            span = data[left.raw_index : right.raw_index + 1]
            counts: dict[str, int] = {}
            for entry in span:
                label = first_nav_action(entry["action"])
                counts[label] = counts.get(label, 0) + 1
            best_action = max(counts, key=counts.get)
            if best_action == "IDLE":
                non_idle = [a for a in counts if a != "IDLE"]
                if non_idle:
                    best_action = max(non_idle, key=lambda x: counts[x])
            gap = max(1, right.raw_index - left.raw_index)
            dist = _temporal_step(best_action, gap=gap, max_gap=self.max_gap)
            graph.add_edge(
                left.node_id,
                right.node_id,
                edge_type="temporal",
                action_hint=best_action,
                gap=gap,
                weight=dist,
                distance_cost=dist,
                uncertainty=0.05,
            )

        norms = np.linalg.norm(feat_mat, axis=1, keepdims=True) + 1e-8
        feats_n = feat_mat / norms
        n = len(feat_mat)
        sim = feats_n @ feats_n.T
        np.fill_diagonal(sim, -1.0)

        loop_edges = 0
        for i in range(n):
            lo = max(0, i - self.loop_min_gap)
            hi = min(n, i + self.loop_min_gap + 1)
            sim[i, lo:hi] = -1.0
            top = np.argpartition(sim[i], -min(self.loop_top_k, n))[-min(self.loop_top_k, n) :]
            des_i = orb_descs[i]
            for j in top:
                j = int(j)
                if j <= i or graph.has_edge(i, j):
                    continue
                score = float(sim[i, j])
                if score < 0.12:
                    continue
                cnt = self._orb_good_matches(des_i, orb_descs[j], matcher)
                if cnt < self.loop_match_thr:
                    continue
                loop_weight = max(0.9, 1.8 - score)
                graph.add_edge(
                    i,
                    j,
                    edge_type="loop",
                    action_hint="FORWARD",
                    gap=1,
                    weight=loop_weight,
                    distance_cost=loop_weight,
                    uncertainty=0.35,
                    vpr_score=score,
                    geom_matches=cnt,
                )
                loop_edges += 1

        layout = _integrate_layout(keyframes, graph, max_gap=self.max_gap)

        with open(self.keyframes_file, "wb") as f:
            pickle.dump(keyframes, f)
        np.save(self.features_file, feat_mat)
        with open(self.graph_file, "wb") as f:
            pickle.dump(graph, f)
        np.save(self.layout_file, layout)
        with open(self.orb_file, "wb") as f:
            pickle.dump(orb_descs, f)

        print(
            f"[Approach6] map built: keyframes={len(keyframes)} edges={graph.number_of_edges()} "
            f"loop_edges={loop_edges}"
        )

        return MapArtifacts6(
            keyframes=keyframes,
            features=feat_mat,
            graph=graph,
            layout=layout,
            data=data,
        )

    @staticmethod
    def _orb_good_matches(des_a: np.ndarray | None, des_b: np.ndarray | None, matcher: cv2.BFMatcher) -> float:
        if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
            return 0.0
        pairs = matcher.knnMatch(des_a, des_b, k=2)
        good = 0
        for pair in pairs:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good += 1
        return float(good)


@dataclass
class Localization6:
    node_id: int
    score: float
    margin: float
    confidence: float
    confidence_label: str
    top_candidates: list[int]


class TopologicalLocalizer6:
    def __init__(
        self,
        features: np.ndarray,
        graph: nx.Graph,
        history_size: int = 5,
        retrieval_top_k: int = 22,
        switch_margin: float = 0.018,
        temporal_penalty: float = 0.006,
    ):
        self.features = features.astype(np.float32)
        norms = np.linalg.norm(self.features, axis=1, keepdims=True) + 1e-8
        self.features_norm = self.features / norms
        self.graph = graph
        self.retrieval_top_k = retrieval_top_k
        self.switch_margin = switch_margin
        self.temporal_penalty = temporal_penalty
        self.history = deque(maxlen=history_size)
        self.last_node = 0
        self.last_score = -1.0

    @staticmethod
    def _confidence(score: float, margin: float) -> tuple[float, str]:
        conf = float(np.clip(0.68 * max(0.0, score) + 2.2 * max(0.0, margin), 0.0, 1.0))
        if conf >= 0.78:
            return conf, "HIGH"
        if conf >= 0.50:
            return conf, "MED"
        return conf, "LOW"

    def localize(self, bgr_img: np.ndarray, allow_switch: bool = True) -> Localization6:
        query = compact_feature(bgr_img)
        scores = self.features_norm @ query

        k = min(self.retrieval_top_k, len(scores))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        cands = set(int(i) for i in top_idx.tolist())
        if self.last_node in self.graph:
            cands.add(self.last_node)
            for nb in self.graph.neighbors(self.last_node):
                cands.add(int(nb))

        ranked = sorted(cands, key=lambda idx: float(scores[idx]), reverse=True)
        scored: list[tuple[float, int]] = []
        for idx in ranked:
            temporal = self.temporal_penalty * abs(int(idx) - int(self.last_node))
            scored.append((float(scores[idx]) - temporal, int(idx)))
        scored.sort(reverse=True)

        best_score, best_idx = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        margin = max(0.0, float(best_score - second))

        chosen = best_idx
        if (not allow_switch) and self.last_node is not None:
            chosen = int(self.last_node)
        elif self.last_node is not None and chosen != self.last_node:
            incumbent_score = float(scores[self.last_node])
            if (best_score - incumbent_score) < self.switch_margin:
                chosen = int(self.last_node)

        self.history.append(chosen)
        chosen = int(Counter(self.history).most_common(1)[0][0])
        stable_score = float(scores[chosen])
        best_other = max((float(scores[i]) for i in ranked if i != chosen), default=0.0)
        stable_margin = max(0.0, stable_score - best_other)
        conf, conf_label = self._confidence(stable_score, stable_margin)

        self.last_node = chosen
        self.last_score = stable_score
        return Localization6(
            node_id=chosen,
            score=stable_score,
            margin=stable_margin,
            confidence=conf,
            confidence_label=conf_label,
            top_candidates=ranked[:5],
        )

    def localize_targets(self, target_images: list[np.ndarray]) -> tuple[int, list[int], float]:
        if not target_images:
            return 0, [0], 0.0
        feats = [compact_feature(img) for img in target_images[:4]]
        stacked = np.vstack(feats).astype(np.float32)
        scores = self.features_norm @ stacked.T
        agg = scores.mean(axis=1)
        best = int(np.argmax(agg))
        k = min(5, len(agg))
        top = np.argpartition(agg, -k)[-k:]
        top = top[np.argsort(agg[top])[::-1]]
        return best, [int(i) for i in top], float(agg[best])


def _write_orbslam_settings_yaml(path: Path, width: int, height: int, k_matrix: np.ndarray) -> None:
    fx = float(k_matrix[0, 0])
    fy = float(k_matrix[1, 1])
    cx = float(k_matrix[0, 2])
    cy = float(k_matrix[1, 2])
    content = f"""%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera.width: {int(width)}
Camera.height: {int(height)}
Camera.fx: {fx:.8f}
Camera.fy: {fy:.8f}
Camera.cx: {cx:.8f}
Camera.cy: {cy:.8f}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.k3: 0.0
Camera.fps: 30.0
Camera.RGB: 1

ORBextractor.nFeatures: 1600
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3
Viewer.ViewpointX: 0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class Approach6Player(Player):
    def __init__(
        self,
        mode: str = "assist",
        use_cache: bool = True,
        rebuild_map: bool = False,
        cache_dir: Path | None = None,
        orb_vocab: Path | None = None,
        orb_settings: Path | None = None,
        orb_viewer: bool = False,
        orb_strict: bool = True,
        motion_stride: int = 8,
        idle_stride: int = 40,
        max_gap: int = 24,
    ):
        self.mode = mode.lower()
        if self.mode not in {"assist", "auto"}:
            self.mode = "assist"
        self.use_cache = use_cache
        self.rebuild_map = rebuild_map
        self.cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
        self.orb_vocab = Path(orb_vocab) if orb_vocab is not None else None
        self.orb_settings = Path(orb_settings) if orb_settings is not None else None
        self.orb_viewer = orb_viewer
        self.orb_strict = orb_strict
        self.motion_stride = motion_stride
        self.idle_stride = idle_stride
        self.max_gap = max_gap

        self.data_info_path, self.image_dir = _resolve_exploration_paths()
        self.fpv: np.ndarray | None = None
        self.manual_act = Action.IDLE
        self.screen = None
        self.keymap = None

        self.artifacts: MapArtifacts6 | None = None
        self.localizer: TopologicalLocalizer6 | None = None
        self.planner: GraphPlanner | None = None
        self.ui = AssistUI()

        self.goal_node: int | None = None
        self.goal_candidates: list[int] = []
        self.goal_score = 0.0

        self.current_node: int | None = None
        self.current_conf_label = "LOW"
        self.current_score = 0.0
        self.current_margin = 0.0
        self.current_path: list[int] = []
        self.current_next_hint = "WAITING"
        self.current_path_cost = 0.0
        self.current_status = "init"
        self.current_top_candidates: list[int] = []

        self.orb_backend: ORBSLAM3Backend | None = None
        self.orb_last: ORBTrackResult | None = None
        self.orb_ready = False
        self._t0 = time.time()
        self._orb_state = "NOT_STARTED"

        self.auto_queue: list[Action] = []
        self.auto_replan_every = 8
        self.auto_step = 0

        super().__init__()

    def reset(self):
        self.fpv = None
        self.manual_act = Action.IDLE
        self.screen = None
        self.current_node = None
        self.current_conf_label = "LOW"
        self.current_score = 0.0
        self.current_margin = 0.0
        self.current_path = []
        self.current_next_hint = "WAITING"
        self.current_path_cost = 0.0
        self.current_status = "reset"
        self.current_top_candidates = []
        self.auto_queue = []
        self.auto_step = 0
        self.orb_last = None
        self._orb_state = "NOT_STARTED"
        if self.orb_backend is not None:
            try:
                self.orb_backend.reset()
            except Exception:
                pass

        pygame.init()
        self.keymap = {
            pygame.K_LEFT: Action.LEFT,
            pygame.K_RIGHT: Action.RIGHT,
            pygame.K_UP: Action.FORWARD,
            pygame.K_DOWN: Action.BACKWARD,
            pygame.K_SPACE: Action.CHECKIN,
            pygame.K_ESCAPE: Action.QUIT,
        }

    def pre_navigation(self):
        super().pre_navigation()
        builder = MapBuilder6(
            data_info_path=self.data_info_path,
            image_dir=self.image_dir,
            cache_dir=self.cache_dir,
            use_cache=self.use_cache,
            rebuild_map=self.rebuild_map,
            motion_stride=self.motion_stride,
            idle_stride=self.idle_stride,
            max_gap=self.max_gap,
        )
        self.artifacts = builder.build()
        self.localizer = TopologicalLocalizer6(
            features=self.artifacts.features,
            graph=self.artifacts.graph,
        )
        self.planner = GraphPlanner(graph=self.artifacts.graph)
        self.current_status = (
            f"map ready: {len(self.artifacts.keyframes)} keyframes, "
            f"{self.artifacts.graph.number_of_edges()} edges"
        )
        self._resolve_goal_from_targets()

    def _ensure_orb_backend(self, frame_shape: tuple[int, int, int]):
        if self.orb_ready:
            return
        h, w = frame_shape[:2]
        K = self.get_camera_intrinsic_matrix()
        if K is None:
            K = np.array([[320.0, 0.0, w / 2], [0.0, 320.0, h / 2], [0.0, 0.0, 1.0]], dtype=np.float32)

        orb_settings = self.orb_settings
        if orb_settings is None:
            orb_settings = self.cache_dir / "orbslam3_auto.yaml"
            _write_orbslam_settings_yaml(orb_settings, width=w, height=h, k_matrix=np.asarray(K, dtype=np.float32))

        orb_vocab = self.orb_vocab
        if orb_vocab is None:
            local_vocab = PROJECT_DIR / "ORBvoc.txt"
            if local_vocab.exists():
                orb_vocab = local_vocab
            elif DEFAULT_ORB_VOCAB.exists():
                orb_vocab = DEFAULT_ORB_VOCAB
            else:
                raise FileNotFoundError(
                    "ORB vocabulary path not provided. Pass --orb-vocab <path-to-ORBvoc.txt>."
                )

        self.orb_backend = ORBSLAM3Backend(
            vocab_path=orb_vocab,
            settings_path=orb_settings,
            use_viewer=self.orb_viewer,
            strict=self.orb_strict,
        )
        self.orb_ready = True
        self._orb_state = "READY"

    def set_target_images(self, images):
        super().set_target_images(images)
        self.ui.show_target_images(images)
        self._resolve_goal_from_targets()

    def _resolve_goal_from_targets(self):
        if self.localizer is None:
            return
        targets = self.get_target_images()
        if not targets:
            return
        goal, candidates, score = self.localizer.localize_targets(targets)
        self.goal_node = int(goal)
        self.goal_candidates = candidates
        self.goal_score = float(score)
        self.current_status = (
            f"goal={self.goal_node} score={self.goal_score:.3f} "
            f"cands={self.goal_candidates[:3]}"
        )

    def see(self, fpv):
        if fpv is None or len(fpv.shape) < 3:
            return
        self.fpv = fpv

        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Approach6: fpv")
        rgb = pygame.image.frombuffer(fpv[:, :, ::-1].tobytes(), fpv.shape[1::-1], "RGB")
        self.screen.blit(rgb, (0, 0))
        pygame.display.update()

        if self._state and self._state[1] == Phase.NAVIGATION:
            self._update_navigation_state()
            self._render_assistant_panel()

    def act(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.manual_act = Action.QUIT
                return Action.QUIT
            if event.type == pygame.KEYDOWN:
                if event.key in self.keymap:
                    self.manual_act |= self.keymap[event.key]
                else:
                    self.ui.show_target_images(self.get_target_images() or [])
            if event.type == pygame.KEYUP and event.key in self.keymap:
                self.manual_act ^= self.keymap[event.key]

        if self.manual_act & Action.QUIT:
            return Action.QUIT
        if not (self._state and self._state[1] == Phase.NAVIGATION):
            return self.manual_act
        if self.mode == "assist":
            return self.manual_act
        direction_mask = Action.FORWARD | Action.BACKWARD | Action.LEFT | Action.RIGHT | Action.CHECKIN
        manual_override = self.manual_act & direction_mask
        if manual_override != Action.IDLE:
            return manual_override
        return self._auto_action()

    def _update_navigation_state(self):
        if self.localizer is None or self.planner is None or self.artifacts is None or self.fpv is None:
            return
        if self.goal_node is None:
            self.current_next_hint = "WAITING_FOR_TARGET"
            self.current_status = "target images not available yet"
            return

        try:
            self._ensure_orb_backend(self.fpv.shape)
        except Exception as exc:
            self.current_status = f"ORB init failed: {exc}"
            self.current_next_hint = "UNCERTAIN"
            return

        if self.orb_backend is not None:
            ts = time.time() - self._t0
            try:
                self.orb_last = self.orb_backend.track(self.fpv, timestamp_s=ts)
                self._orb_state = self.orb_last.tracking_label
            except Exception as exc:
                self._orb_state = "TRACK_ERR"
                self.current_status = f"ORB track error: {exc}"
                self.current_next_hint = "UNCERTAIN"
                return

        orb_tracking_ok = bool(self.orb_last.is_tracking) if self.orb_last is not None else False
        loc = self.localizer.localize(self.fpv, allow_switch=orb_tracking_ok)
        self.current_node = int(loc.node_id)
        self.current_score = float(loc.score)
        self.current_margin = float(loc.margin)
        self.current_conf_label = loc.confidence_label
        self.current_top_candidates = list(loc.top_candidates[:3])

        plan = self.planner.make_plan(self.current_node, self.goal_node)
        self.current_path = plan.path
        low_conf = (self.current_conf_label != "HIGH") or (self.current_margin < 0.02)
        if (not orb_tracking_ok) or low_conf or plan.uncertainty_flag:
            self.current_next_hint = "UNCERTAIN"
        else:
            self.current_next_hint = plan.decision_action_hint
        self.current_path_cost = plan.total_cost
        hops = max(0, len(plan.path) - 1)
        self.current_status = (
            f"node={self.current_node} score={self.current_score:.3f} "
            f"margin={self.current_margin:.3f} cost={self.current_path_cost:.2f} hops={hops} "
            f"orb={self._orb_state} top3={self.current_top_candidates}"
        )

        if self.mode == "auto" and (self.auto_step % self.auto_replan_every == 0 or len(self.auto_queue) == 0):
            self.auto_queue = self._build_auto_queue(plan.path)

    def _build_auto_queue(self, path: list[int]) -> list[Action]:
        if self.planner is None:
            return []
        hints = self.planner.action_sequence(path)
        queue: list[Action] = []
        for hint in hints[:5]:
            if hint in {"UNCERTAIN", "VISUAL_REJOIN", "TURN_AROUND"}:
                queue.append(Action.IDLE)
                break
            if hint in ACTION_HINT_TO_FLAG:
                queue.append(ACTION_HINT_TO_FLAG[hint])
        if not queue and self.current_node == self.goal_node:
            queue.append(Action.CHECKIN)
        return queue

    def _auto_action(self) -> Action:
        self.auto_step += 1
        if self.current_conf_label != "HIGH":
            return Action.IDLE
        if self.current_next_hint == "UNCERTAIN":
            return Action.IDLE
        if self.current_node is not None and self.goal_node is not None and self.current_node == self.goal_node:
            return Action.CHECKIN
        if not self.auto_queue:
            self.auto_queue = self._build_auto_queue(self.current_path)
        if self.auto_queue:
            return self.auto_queue.pop(0)
        return Action.IDLE

    def _load_keyframe_image(self, node_id: int | None) -> np.ndarray | None:
        if self.artifacts is None or node_id is None:
            return None
        if node_id < 0 or node_id >= len(self.artifacts.keyframes):
            return None
        image_name = self.artifacts.keyframes[node_id].image_name
        return cv2.imread(str(self.image_dir / image_name))

    def _path_preview(self) -> list[tuple[int, str]]:
        if self.planner is None or len(self.current_path) < 2:
            return []
        hints = self.planner.action_sequence(self.current_path)
        out: list[tuple[int, str]] = []
        for i, b in enumerate(self.current_path[1:]):
            if i >= len(hints):
                break
            hint = hints[i]
            if hint == "IDLE":
                continue
            out.append((b, hint))
            if len(out) >= 5:
                break
        return out

    def _render_assistant_panel(self):
        if self.artifacts is None or self.fpv is None:
            return
        map_panel = self.ui.render_map(
            graph=self.artifacts.graph,
            layout=self.artifacts.layout,
            current_node=self.current_node,
            goal_node=self.goal_node,
            path=self.current_path,
        )
        current_match = self._load_keyframe_image(self.current_node)
        goal_match = self._load_keyframe_image(self.goal_node)
        hops = max(0, len(self.current_path) - 1)
        status = f"mode={self.mode} | {self.current_status}"
        panel = self.ui.render_dashboard(
            fpv=self.fpv,
            current_match=current_match,
            goal_match=goal_match,
            map_panel=map_panel,
            next_action=self.current_next_hint,
            confidence_label=self.current_conf_label,
            status=status,
            hops=hops,
            path_preview=self._path_preview(),
        )
        cv2.imshow("Approach6 Assistant", panel)
        cv2.waitKey(1)

    def __del__(self):
        if self.orb_backend is not None:
            try:
                self.orb_backend.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="assist", choices=["assist", "auto"])
    parser.add_argument("--rebuild-map", action="store_true")
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--motion-stride", type=int, default=8)
    parser.add_argument("--idle-stride", type=int, default=40)
    parser.add_argument("--max-gap", type=int, default=24)
    parser.add_argument("--orb-vocab", type=str, default=None)
    parser.add_argument("--orb-settings", type=str, default=None)
    parser.add_argument("--orb-viewer", action="store_true")
    parser.add_argument("--no-orb-strict", action="store_true")
    args = parser.parse_args()

    import vis_nav_game

    vis_nav_game.play(
        the_player=Approach6Player(
            mode=args.mode,
            use_cache=not args.no_cache,
            rebuild_map=args.rebuild_map,
            cache_dir=Path(args.cache_dir),
            orb_vocab=Path(args.orb_vocab) if args.orb_vocab else None,
            orb_settings=Path(args.orb_settings) if args.orb_settings else None,
            orb_viewer=args.orb_viewer,
            orb_strict=not args.no_orb_strict,
            motion_stride=args.motion_stride,
            idle_stride=args.idle_stride,
            max_gap=args.max_gap,
        )
    )
