"""
Approach 3 – ORB-VSLAM topological navigation.

Map building (first run, cached afterwards):
  1. Keyframes are sampled from the exploration trajectory using action-run
     stride + max-gap densification (same as approaches 1 & 2).
  2. Each keyframe gets two descriptors:
       • compact_feature  – mean-subtracted grayscale patch + HSV histogram
         (fast global retrieval, same form as approaches 1/2)
       • ORB descriptors  – 500-point binary descriptors for geometric
         verification (the SLAM part: loop-closure with inlier count)
  3. A topological pose-graph is built:
       • temporal edges  – consecutive keyframes, action_hint from dominant
         action in the raw span
       • loop-closure edges – top-K compact-feature candidates filtered by
         ORB ratio-test inlier count (>= geom_threshold)

Localization (real-time, every frame):
  Stage 1 – compact cosine retrieval: top-30 candidates + graph neighbours
  Stage 2 – ORB match-count re-ranking on top-8 of those candidates
  Hysteresis: only switch if new candidate has >= switch_min_good good
              matches; after any non-idle action the anchor advances by one
              hop (dead reckoning) to break sticky-localizer loops.

Navigation (fully automatic):
  Dijkstra on the pose-graph → action sequence → queue of up to 25 actions.
  Queue is rebuilt when empty or when localized node leaves the current path.
  Default action is FORWARD so the robot never fully stalls.
"""

from __future__ import annotations

import json
import pickle
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import pygame
from vis_nav_game import Action, Phase, Player

# ── paths ──────────────────────────────────────────────────────────────────────
SOURCE_DIR  = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent          # …/vis_nav_player/
DATA_INFO   = PROJECT_DIR / "data" / "exploration_data" / "data_info.json"
IMAGE_DIR   = PROJECT_DIR / "data" / "exploration_data" / "images"
CACHE_DIR   = SOURCE_DIR / "cache"

NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
ACTION_FLAG = {
    "FORWARD":  Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT":     Action.LEFT,
    "RIGHT":    Action.RIGHT,
    "AT_GOAL":  Action.CHECKIN,
}


# ── feature helpers ────────────────────────────────────────────────────────────

def first_nav_action(actions: list[str]) -> str:
    for a in actions:
        if a in NAV_ACTIONS:
            return a
    return "IDLE"


def compact_feature(bgr: np.ndarray, gray_size: tuple[int, int] = (32, 24)) -> np.ndarray:
    """Mean-subtracted grayscale patch + HSV histogram, L2-normalised."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gs   = cv2.resize(gray, gray_size, interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) / 255.0
    gs  -= gs.mean()
    gn   = float(np.linalg.norm(gs))
    if gn > 0:
        gs /= gn

    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = np.concatenate([
        cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten(),
        cv2.calcHist([hsv], [1], None, [8],  [0, 256]).flatten(),
        cv2.calcHist([hsv], [2], None, [8],  [0, 256]).flatten(),
    ]).astype(np.float32)
    hs = hist.sum()
    if hs > 0:
        hist /= hs

    feat = np.concatenate([gs, hist])
    fn   = float(np.linalg.norm(feat))
    if fn > 0:
        feat /= fn
    return feat


def orb_good_matches(des_a: np.ndarray | None, des_b: np.ndarray | None,
                     matcher: cv2.BFMatcher) -> int:
    """Count Lowe-ratio-test good matches between two ORB descriptor sets."""
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return 0
    raw = matcher.knnMatch(des_a, des_b, k=2)
    return sum(1 for pair in raw if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance)


# ── keyframe selection (same logic as approach 1/2) ───────────────────────────

def select_keyframes(
    data:          list[dict],
    motion_stride: int = 6,
    idle_stride:   int = 30,
    max_gap:       int = 20,
) -> list[int]:
    n       = len(data)
    indices: set[int] = {0, n - 1}
    run_start  = 0
    run_action = tuple(data[0]["action"])

    for i in range(1, n + 1):
        at_end  = i == n
        current = None if at_end else tuple(data[i]["action"])
        if at_end or current != run_action:
            run_end = i - 1
            label   = first_nav_action(list(run_action))
            stride  = idle_stride if label == "IDLE" else motion_stride
            for j in range(run_start, run_end + 1, stride):
                indices.add(j)
            indices.update({run_start, run_end})
            if run_start > 0:
                indices.add(run_start - 1)
            if run_end < n - 1:
                indices.add(run_end + 1)
            run_start = i
            if not at_end:
                run_action = current

    sorted_idx = sorted(indices)
    dense = [sorted_idx[0]]
    prev  = sorted_idx[0]
    for idx in sorted_idx[1:]:
        while idx - prev > max_gap:
            prev += max_gap
            dense.append(prev)
        dense.append(idx)
        prev = idx
    return sorted(set(dense))


# ── data class ────────────────────────────────────────────────────────────────

@dataclass
class Keyframe:
    node_id:    int
    raw_index:  int
    image_name: str
    action:     str      # dominant nav action label for this node


# ── VSLAM map ─────────────────────────────────────────────────────────────────

class VSLAMMap:
    """
    Topological map with ORB-verified loop closures.

    Stored artefacts (cached to disk after first build):
      a3_kf.pkl       – list[Keyframe]
      a3_feats.npy    – compact features  (N, D)  float32
      a3_orb.pkl      – list of ORB descriptor matrices (N,) × (Mi, 32) uint8
      a3_graph.pkl    – nx.Graph
    """

    _CACHE = ("a3_kf.pkl", "a3_feats.npy", "a3_orb.pkl", "a3_graph.pkl")

    def __init__(
        self,
        data_info:     Path  = DATA_INFO,
        image_dir:     Path  = IMAGE_DIR,
        cache_dir:     Path  = CACHE_DIR,
        use_cache:     bool  = True,
        rebuild:       bool  = False,
        motion_stride: int   = 6,
        idle_stride:   int   = 30,
        max_gap:       int   = 20,
        loop_top_k:    int   = 12,
        loop_min_gap:  int   = 25,
        loop_geom_thr: float = 0.10,
    ):
        self.data_info     = data_info
        self.image_dir     = image_dir
        self.cache_dir     = cache_dir
        self.use_cache     = use_cache
        self.rebuild       = rebuild
        self.motion_stride = motion_stride
        self.idle_stride   = idle_stride
        self.max_gap       = max_gap
        self.loop_top_k    = loop_top_k
        self.loop_min_gap  = loop_min_gap
        self.loop_geom_thr = loop_geom_thr

        self._orb     = cv2.ORB_create(500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.keyframes:   list[Keyframe]           = []
        self.image_paths: list[Path]               = []
        self.features:    np.ndarray               = np.empty((0,))
        self.orb_descs:   list[np.ndarray | None]  = []
        self.graph:       nx.Graph                 = nx.Graph()

        cache_dir.mkdir(parents=True, exist_ok=True)

    def _cp(self, name: str) -> Path:
        return self.cache_dir / name

    def _cache_ok(self) -> bool:
        return all(self._cp(f).exists() for f in self._CACHE)

    # ── public entry point ─────────────────────────────────────────────────────

    def build(self) -> None:
        with open(self.data_info, encoding="utf-8") as f:
            data = json.load(f)
        if self.use_cache and not self.rebuild and self._cache_ok():
            self._load(data)
            return
        self._build_from_scratch(data)

    # ── build ──────────────────────────────────────────────────────────────────

    def _build_from_scratch(self, data: list[dict]) -> None:
        # 1. keyframe indices
        indices = select_keyframes(data, self.motion_stride,
                                   self.idle_stride, self.max_gap)
        self.keyframes   = []
        self.image_paths = []
        for nid, raw in enumerate(indices):
            entry  = data[raw]
            action = first_nav_action(entry["action"])
            self.keyframes.append(Keyframe(nid, raw, entry["image"], action))
            self.image_paths.append(self.image_dir / entry["image"])
        n = len(self.keyframes)
        print(f"[VSLAMMap] {n} keyframes from {len(data)} frames")

        # 2. feature extraction
        print("[VSLAMMap] extracting features …")
        feat_list: list[np.ndarray]           = []
        self.orb_descs                        = []
        for path in self.image_paths:
            img = cv2.imread(str(path))
            if img is None:
                img = np.zeros((180, 320, 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, (320, 180))
            feat_list.append(compact_feature(img))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, des = self._orb.detectAndCompute(gray, None)
            self.orb_descs.append(des)
        self.features = np.vstack(feat_list).astype(np.float32)

        # normalise once for cosine similarity
        norms      = np.linalg.norm(self.features, axis=1, keepdims=True) + 1e-8
        feats_norm = (self.features / norms).astype(np.float32)

        # 3. build graph – temporal edges
        print("[VSLAMMap] building graph …")
        self.graph = nx.Graph()
        for kf in self.keyframes:
            self.graph.add_node(kf.node_id, raw_index=kf.raw_index,
                                image_name=kf.image_name)

        for left, right in zip(self.keyframes[:-1], self.keyframes[1:]):
            span  = data[left.raw_index: right.raw_index + 1]
            cnts: dict[str, int] = {}
            for entry in span:
                a = first_nav_action(entry["action"])
                cnts[a] = cnts.get(a, 0) + 1
            best = max(cnts, key=cnts.get)
            if best == "IDLE":
                non_idle = [a for a in cnts if a != "IDLE"]
                if non_idle:
                    best = max(non_idle, key=lambda a: cnts[a])
            gap    = right.raw_index - left.raw_index
            weight = max(1.0, gap / float(self.max_gap))
            self.graph.add_edge(
                left.node_id, right.node_id,
                edge_type="temporal",
                action_hint=best,
                weight=weight,
                gap=gap,
            )

        # 4. loop closure edges – compact retrieval + ORB verification
        print("[VSLAMMap] detecting loop closures …")
        loops = 0
        for i in range(n):
            sim = feats_norm[i] @ feats_norm.T
            lo  = max(0, i - self.loop_min_gap)
            hi  = min(n, i + self.loop_min_gap + 1)
            sim[lo:hi]  = -1.0
            sim[:i + 1] = -1.0          # upper-triangular only

            if not (sim > 0.05).any():
                continue
            k    = min(self.loop_top_k, int((sim > 0.05).sum()))
            topk = np.argpartition(sim, -k)[-k:]

            des_i = self.orb_descs[i]
            for j in topk:
                j = int(j)
                if sim[j] < 0.05 or self.graph.has_edge(i, j):
                    continue
                des_j = self.orb_descs[j]
                cnt   = orb_good_matches(des_i, des_j, self._matcher)
                ratio = cnt / max(500, 1)         # normalised by max ORB features
                if ratio >= self.loop_geom_thr:
                    self.graph.add_edge(
                        i, j,
                        edge_type="loop",
                        action_hint="FORWARD",
                        weight=max(0.8, 1.5 - float(sim[j])),
                        geom_score=ratio,
                        bow_score=float(sim[j]),
                    )
                    loops += 1

        print(f"[VSLAMMap] {loops} loop closures | "
              f"{self.graph.number_of_edges()} total edges")
        self._save()

    # ── cache ──────────────────────────────────────────────────────────────────

    def _save(self) -> None:
        with open(self._cp("a3_kf.pkl"),  "wb") as f: pickle.dump(self.keyframes, f)
        np.save(self._cp("a3_feats.npy"),          self.features)
        with open(self._cp("a3_orb.pkl"), "wb") as f: pickle.dump(self.orb_descs, f)
        with open(self._cp("a3_graph.pkl"),"wb") as f: pickle.dump(self.graph, f)
        print("[VSLAMMap] cache saved")

    def _load(self, data: list[dict]) -> None:
        with open(self._cp("a3_kf.pkl"),  "rb") as f: self.keyframes  = pickle.load(f)
        self.features = np.load(self._cp("a3_feats.npy"))
        with open(self._cp("a3_orb.pkl"), "rb") as f: self.orb_descs  = pickle.load(f)
        with open(self._cp("a3_graph.pkl"),"rb") as f: self.graph      = pickle.load(f)
        self.image_paths = [self.image_dir / kf.image_name for kf in self.keyframes]
        print(f"[VSLAMMap] loaded: {len(self.keyframes)} kf, "
              f"{self.graph.number_of_edges()} edges")


# ── localizer ─────────────────────────────────────────────────────────────────

class VSLAMLocalizer:
    """
    Two-stage localization:
      1. Compact cosine retrieval → top-30 candidates + graph neighbours
      2. ORB good-match count re-ranking on top-8 candidates
    Hysteresis: only switch to a candidate with >= switch_min_good ORB matches.
    """

    def __init__(
        self,
        vmap:            VSLAMMap,
        retrieval_top_k: int = 30,
        orb_top_k:       int = 8,
        history_size:    int = 5,
        switch_min_good: int = 5,
    ):
        self.vmap            = vmap
        self.retrieval_top_k = retrieval_top_k
        self.orb_top_k       = orb_top_k
        self.switch_min_good = switch_min_good

        self._orb     = cv2.ORB_create(500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._history: deque[int] = deque(maxlen=history_size)

        # pre-normalise compact features for fast dot-product cosine
        norms          = np.linalg.norm(vmap.features, axis=1, keepdims=True) + 1e-8
        self.feats_n   = (vmap.features / norms).astype(np.float32)

        # image cache to avoid repeated disk reads
        self._img_cache: dict[int, np.ndarray] = {}

        self.last_node:  int   = 0
        self.last_score: float = 0.0

    # ── public ─────────────────────────────────────────────────────────────────

    def localize(self, bgr: np.ndarray) -> tuple[int, float]:
        """Return (node_id, compact_similarity_score)."""
        img_s  = cv2.resize(bgr, (320, 180))
        feat_n = compact_feature(img_s)
        feat_n = feat_n / (np.linalg.norm(feat_n) + 1e-8)

        # stage 1: compact cosine retrieval
        sim    = self.feats_n @ feat_n
        k      = min(self.retrieval_top_k, len(sim))
        top_k  = set(int(i) for i in np.argpartition(sim, -k)[-k:])
        # always include last node and its direct neighbours
        if self.last_node in self.vmap.graph:
            top_k.add(self.last_node)
            top_k.update(int(nb) for nb in self.vmap.graph.neighbors(self.last_node))

        sorted_cands = sorted(top_k, key=lambda i: float(sim[i]), reverse=True)

        # stage 2: ORB re-ranking on best compact candidates
        gray_q = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
        _, des_q = self._orb.detectAndCompute(gray_q, None)

        best_node  = sorted_cands[0]
        best_count = -1
        for idx in sorted_cands[:self.orb_top_k]:
            cnt = orb_good_matches(des_q, self.vmap.orb_descs[idx], self._matcher)
            if cnt > best_count:
                best_count = cnt
                best_node  = idx

        # hysteresis: require minimum ORB matches to switch
        if best_node != self.last_node and best_count < self.switch_min_good:
            best_node = self.last_node

        # temporal voting over recent history
        self._history.append(best_node)
        voted: int = Counter(self._history).most_common(1)[0][0]

        self.last_node  = voted
        self.last_score = float(sim[voted])
        return voted, self.last_score

    def localize_targets(self, targets: list[np.ndarray]) -> tuple[int, float]:
        """Return (goal_node, score) matching the given target images."""
        if not targets:
            return 0, 0.0

        # aggregate compact similarity across up to 4 views
        agg = np.zeros(len(self.feats_n), dtype=np.float32)
        for img in targets[:4]:
            img_s  = cv2.resize(img, (320, 180))
            feat   = compact_feature(img_s)
            feat  /= (np.linalg.norm(feat) + 1e-8)
            agg   += self.feats_n @ feat
        agg /= max(1, len(targets[:4]))

        # top-30 compact candidates
        k     = min(30, len(agg))
        top_k = np.argpartition(agg, -k)[-k:]
        top_k = top_k[np.argsort(agg[top_k])[::-1]]

        # ORB re-ranking over first 2 target images
        orb_sc = np.zeros(len(self.vmap.keyframes), dtype=np.float32)
        for img in targets[:2]:
            img_s    = cv2.resize(img, (320, 180))
            gray_q   = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
            _, des_q = self._orb.detectAndCompute(gray_q, None)
            for idx in top_k[:20]:
                cnt = orb_good_matches(des_q, self.vmap.orb_descs[int(idx)], self._matcher)
                orb_sc[int(idx)] += cnt

        # combine: 60 % ORB + 40 % compact (both scaled to [0,1])
        max_orb = orb_sc.max() + 1e-8
        max_agg = agg.max() + 1e-8
        combined = 0.60 * (orb_sc / max_orb) + 0.40 * (agg / max_agg)

        best     = int(np.argmax(combined))
        best_sc  = float(combined[best])

        # avoid dead-end goal if a non-dead-end is nearly as good
        if self.vmap.graph.degree[best] <= 1:
            for idx in top_k:
                idx = int(idx)
                if self.vmap.graph.degree[idx] > 1:
                    if best_sc - float(combined[idx]) <= 0.08:
                        best   = idx
                        best_sc = float(combined[idx])
                        break

        return best, float(agg[best])


# ── planner ───────────────────────────────────────────────────────────────────

class VSLAMPlanner:
    def __init__(self, graph: nx.Graph):
        self.graph = graph

    def shortest_path(self, start: int, goal: int) -> list[int]:
        if start == goal:
            return [start]
        try:
            return nx.dijkstra_path(self.graph, start, goal, weight="weight")
        except nx.NetworkXNoPath:
            return [start]

    def action_sequence(self, path: list[int], max_len: int = 600) -> list[str]:
        """
        Convert node path to a flat list of per-frame action strings.
        Each edge is repeated `gap` times so the robot physically traverses
        the full distance between keyframes (each gap = 1 game frame in the
        original exploration recording).
        Loop-closure edges get gap=1 FORWARD (they connect visually similar
        but possibly distant nodes; one step is enough to "confirm" arrival).
        """
        if len(path) < 2:
            return ["AT_GOAL"]
        seq: list[str] = []
        for a, b in zip(path[:-1], path[1:]):
            if len(seq) >= max_len:
                break
            edge = self.graph[a][b]
            hint = str(edge.get("action_hint", "FORWARD"))
            gap  = int(edge.get("gap", 1)) if edge.get("edge_type") == "temporal" else 1

            if hint in ("IDLE", "LOOP", "VISUAL_REJOIN", "VISUAL REJOIN"):
                hint = "FORWARD"

            repeats = min(gap, max_len - len(seq))
            seq.extend([hint] * repeats)
        return seq or ["FORWARD"]


# ── player ────────────────────────────────────────────────────────────────────

class Approach3Player(Player):
    """
    Fully autonomous player using VSLAM-based topological navigation.

    Automatically navigates from the start position to the target location
    identified from the 4 provided target images.
    """

    def __init__(self, use_cache: bool = True, rebuild: bool = False):
        self.use_cache = use_cache
        self.rebuild   = rebuild

        self.vmap:      VSLAMMap       | None = None
        self.localizer: VSLAMLocalizer | None = None
        self.planner:   VSLAMPlanner   | None = None

        self.fpv         = None
        self.screen      = None
        self.keymap: dict | None = None
        self.manual_act  = Action.IDLE

        self.current_node:  int | None    = None
        self.goal_node:     int | None    = None
        self.current_path:  list[int]     = []
        self.action_queue:  list[Action]  = []
        self._path_cumul:   list[int]     = []   # cumulative game steps to each path node
        self._queue_total:  int           = 0    # total actions when queue was built
        self.status = "init"

        super().__init__()

    # ── lifecycle ──────────────────────────────────────────────────────────────

    def reset(self) -> None:
        self.fpv        = None
        self.manual_act = Action.IDLE
        self.screen     = None
        self.current_node  = None
        self.current_path  = []
        self.action_queue  = []
        self._path_cumul   = []
        self._queue_total  = 0
        self._nav_ready    = False
        self.status = "reset"

        pygame.init()
        self.keymap = {
            pygame.K_LEFT:   Action.LEFT,
            pygame.K_RIGHT:  Action.RIGHT,
            pygame.K_UP:     Action.FORWARD,
            pygame.K_DOWN:   Action.BACKWARD,
            pygame.K_SPACE:  Action.CHECKIN,
            pygame.K_ESCAPE: Action.QUIT,
        }

    def pre_navigation(self) -> None:
        super().pre_navigation()
        self.vmap = VSLAMMap(use_cache=self.use_cache, rebuild=self.rebuild)
        self.vmap.build()
        self.localizer = VSLAMLocalizer(self.vmap)
        self.planner   = VSLAMPlanner(self.vmap.graph)
        self.status    = (f"ready – {len(self.vmap.keyframes)} kf / "
                          f"{self.vmap.graph.number_of_edges()} edges")
        self._nav_ready = True
        self._resolve_goal()

    def set_target_images(self, images) -> None:
        super().set_target_images(images)
        self._resolve_goal()

    # ── goal identification ────────────────────────────────────────────────────

    def _resolve_goal(self) -> None:
        if self.localizer is None:
            return
        targets = self.get_target_images()
        if not targets:
            return
        node, score = self.localizer.localize_targets(targets)
        self.goal_node = node
        self.status    = f"goal={node} score={score:.3f}"
        print(f"[Approach3] goal node = {node}, compact score = {score:.3f}")

    # ── see ────────────────────────────────────────────────────────────────────

    def see(self, fpv: np.ndarray) -> None:
        if fpv is None or len(fpv.shape) < 3:
            return
        self.fpv = fpv

        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption(f"Approach3 VSLAM | {self.status}")
        rgb = pygame.image.frombuffer(
            fpv[:, :, ::-1].tobytes(), fpv.shape[1::-1], "RGB"
        )
        self.screen.blit(rgb, (0, 0))
        pygame.display.update()

        if self._state and self._state[1] == Phase.NAVIGATION:
            self._update_nav()

    # ── navigation state update ────────────────────────────────────────────────

    def _update_nav(self) -> None:
        if (self.localizer is None or self.planner is None
                or self.fpv is None or self.goal_node is None):
            return

        node, conf = self.localizer.localize(self.fpv)
        self.current_node = node

        path = self.planner.shortest_path(node, self.goal_node)
        hops = max(0, len(path) - 1)
        self.status = f"node={node} conf={conf:.2f} goal={self.goal_node} hops={hops}"

        # Replan when: queue empty OR robot drifted off the current planned path.
        # "On path" = localized node appears in the first 8 nodes of the old path,
        # meaning we haven't diverged and can continue consuming the current queue.
        on_path = bool(self.current_path and node in self.current_path[:8])
        if not self.action_queue or not on_path:
            self.current_path = path
            # precompute cumulative game steps to each path node
            self._path_cumul = [0]
            for a, b in zip(path[:-1], path[1:]):
                edge = self.vmap.graph[a][b]
                gap  = int(edge.get("gap", 1)) if edge.get("edge_type") == "temporal" else 1
                self._path_cumul.append(self._path_cumul[-1] + gap)
            self.action_queue = [
                ACTION_FLAG.get(h, Action.FORWARD)
                for h in self.planner.action_sequence(path)
            ]
            self._queue_total = len(self.action_queue)

    # ── act ────────────────────────────────────────────────────────────────────

    def act(self) -> Action:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return Action.QUIT
            if event.type == pygame.KEYDOWN and event.key in (self.keymap or {}):
                self.manual_act |= self.keymap[event.key]
            if event.type == pygame.KEYUP and event.key in (self.keymap or {}):
                self.manual_act &= ~self.keymap[event.key]

        if self.manual_act & Action.QUIT:
            return Action.QUIT

        # During exploration (before pre_navigation), immediately quit so the
        # game advances to the navigation phase.  Once pre_navigation has run
        # (_nav_ready=True) we proceed normally even if the phase flag lags.
        if not self._nav_ready:
            return Action.QUIT

        # manual override (keyboard)
        dir_mask = (Action.FORWARD | Action.BACKWARD
                    | Action.LEFT | Action.RIGHT | Action.CHECKIN)
        override = self.manual_act & dir_mask
        if override != Action.IDLE:
            return override

        return self._auto_act()

    def _auto_act(self) -> Action:
        # check-in if already at goal
        if (self.current_node is not None
                and self.goal_node is not None
                and self.current_node == self.goal_node):
            return Action.CHECKIN

        # no valid path → keep moving forward
        if len(self.current_path) <= 1:
            return Action.FORWARD

        if not self.action_queue:
            return Action.FORWARD

        action = self.action_queue.pop(0)

        # ── dead reckoning ──────────────────────────────────────────────────
        # Advance the localizer's anchor proportionally to how many queue
        # steps have been consumed.  _path_cumul[i] = game steps to path[i],
        # so we find the deepest path node whose cumulative step count is <=
        # steps_done and set last_node to that node.
        if (action != Action.IDLE
                and self.localizer is not None
                and self.current_path
                and self._path_cumul
                and self._queue_total > 0):
            steps_done = self._queue_total - len(self.action_queue)
            node_idx = 0
            for i, c in enumerate(self._path_cumul):
                if c <= steps_done:
                    node_idx = i
                else:
                    break
            node_idx = min(node_idx, len(self.current_path) - 1)
            self.localizer.last_node  = int(self.current_path[node_idx])
            self.localizer.last_score = 0.0

        return action


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Approach 3 – ORB-VSLAM player")
    parser.add_argument("--rebuild",  action="store_true",
                        help="Ignore cache and rebuild map from scratch")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable all caching (rebuild every run)")
    args = parser.parse_args()

    import vis_nav_game
    vis_nav_game.play(
        the_player=Approach3Player(
            use_cache=not args.no_cache,
            rebuild=args.rebuild,
        )
    )
