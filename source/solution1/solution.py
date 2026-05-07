"""
DINOv2 VSLAM navigation (manual + auto + both).

Pipeline:
  - DINOv2 ViT-S/14 (384-dim, L2-normalised) global descriptors for keyframes,
    goal localization, and real-time relocalization.
  - ORB-verified loop closure edges (geometric inlier ratio gate).
  - Per-edge action sequences (faithful replay; no vote-collapsing).
  - Loop edges treated as zero-cost teleports during planning, so Dijkstra can
    take shortcuts without inventing fake actions.
  - Auto mode periodically relocalizes and replans on drift.
  - Manual hints show next action plus run-length lookahead (e.g. "^x12 >x3 ^x8").

Modes (--mode argument):
  auto   : open-loop replay from node 0 with periodic relocalize+replan
  manual : DINOv2 hints shown on screen, human drives with keyboard
  both   : auto navigation + hint overlay + keyboard override (default)

First run builds the DINOv2 feature cache (~30s GPU / ~3min CPU).
DINOv2 model downloaded from torch.hub on very first use (needs internet).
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
import torch
import torchvision.transforms as T
from PIL import Image
from vis_nav_game import Action, Phase, Player

# -- paths ----------------------------------------------------------------------
SOURCE_DIR  = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent          # .../vis_nav_player/
_EXPL_DIR   = PROJECT_DIR / "data" / "exploration_data"
_TRAJ_DIR   = _EXPL_DIR / "traj_0"
DATA_INFO   = _TRAJ_DIR / "data_info.json"
IMAGE_DIR   = _TRAJ_DIR
CACHE_DIR   = SOURCE_DIR / "cache"

NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
ACTION_FLAG = {
    "FORWARD":  Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT":     Action.LEFT,
    "RIGHT":    Action.RIGHT,
}
ACTION_ARROW = {
    "FORWARD":  "^",
    "BACKWARD": "v",
    "LEFT":     "<",
    "RIGHT":    ">",
    "IDLE":     "?",
}
TARGET_WINDOW_NAME = "Targets"
TARGET_LABELS = ("Front View", "Left View", "Back View", "Right View")


# -- DINOv2 feature extractor --------------------------------------------------

class DINOv2Extractor:
    """
    DINOv2 ViT-S/14 global CLS-token descriptor (384-dim, L2-normalised).
    Uses CUDA if available, falls back to CPU.
    Model is downloaded from torch.hub on first use (cached afterwards).
    """

    def __init__(self, model_name: str = "dinov2_vits14"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[DINOv2] loading {model_name} on {self.device} ...")
        self.model = torch.hub.load(
            "facebookresearch/dinov2", model_name, verbose=False
        )
        self.model.eval().to(self.device)

        # Single transform pipeline; no pre-resize loss before this point.
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224, device=self.device)
            self.dim = int(self.model(dummy).shape[1])
        print(f"[DINOv2] ready  dim={self.dim}  device={self.device}")

    def _bgr_to_pil(self, bgr: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    @torch.no_grad()
    def extract(self, bgr: np.ndarray) -> np.ndarray:
        tensor = self.transform(self._bgr_to_pil(bgr)).unsqueeze(0).to(self.device)
        feat = self.model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        n = float(np.linalg.norm(feat))
        return feat / n if n > 0 else feat

    @torch.no_grad()
    def extract_batch(self, paths: list[Path], batch_size: int = 32) -> np.ndarray:
        all_feats: list[np.ndarray] = []
        total = len(paths)
        for start in range(0, total, batch_size):
            batch = paths[start:start + batch_size]
            tensors: list[torch.Tensor] = []
            for p in batch:
                img = cv2.imread(str(p))
                if img is None:
                    tensors.append(torch.zeros(3, 224, 224))
                    continue
                tensors.append(self.transform(self._bgr_to_pil(img)))
            t = torch.stack(tensors).to(self.device)
            feats = self.model(t).cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            all_feats.append(feats / norms)
            if (start // batch_size) % 20 == 0:
                print(f"  [{start}/{total}] ...")
        return np.vstack(all_feats).astype(np.float32)


# -- helpers --------------------------------------------------------------------

def first_nav_action(actions: list[str]) -> str:
    for a in actions:
        if a in NAV_ACTIONS:
            return a
    return "IDLE"


def orb_good_matches(des_a, des_b, matcher: cv2.BFMatcher) -> int:
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return 0
    raw = matcher.knnMatch(des_a, des_b, k=2)
    return sum(1 for p in raw if len(p) == 2 and p[0].distance < 0.75 * p[1].distance)


def select_keyframes(
    data: list[dict],
    motion_stride: int = 6,
    idle_stride: int = 30,
    max_gap: int = 20,
) -> list[int]:
    n = len(data)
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


def run_length_encode(actions: list[str], skip_idle: bool = True) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    if not actions:
        return out
    cur, cnt = actions[0], 1
    for a in actions[1:]:
        if a == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur, cnt = a, 1
    out.append((cur, cnt))
    if skip_idle:
        out = [(a, c) for a, c in out if a != "IDLE"]
    return out


@dataclass
class Keyframe:
    node_id:    int
    raw_index:  int
    image_name: str
    action:     str


# -- topological map -----------------------------------------------------------

class TopologicalMap:
    """
    Topological map using DINOv2 features + ORB-verified loop closures.

    Edge attributes:
      edge_type:  'temporal' or 'loop'
      action_seq: list[str] of NAV_ACTIONS|IDLE (temporal only) -- exact replay
      gap:       len(action_seq) (temporal) or 0 (loop -- teleport, no actions)
      weight:    Dijkstra cost; loops are near-zero so shortcuts are favoured
    """

    _CACHE = ("kf.pkl", "feats.npy", "orb.pkl", "graph.pkl")

    def __init__(
        self,
        extractor:     DINOv2Extractor,
        data_info:     Path  = DATA_INFO,
        image_dir:     Path  = IMAGE_DIR,
        cache_dir:     Path  = CACHE_DIR,
        rebuild:       bool  = False,
        motion_stride: int   = 6,
        idle_stride:   int   = 30,
        max_gap:       int   = 20,
        loop_top_k:    int   = 12,
        loop_min_gap:  int   = 25,
        loop_geom_thr: float = 0.20,
    ):
        self.extractor     = extractor
        self.data_info     = data_info
        self.image_dir     = image_dir
        self.cache_dir     = cache_dir
        self.rebuild       = rebuild
        self.motion_stride = motion_stride
        self.idle_stride   = idle_stride
        self.max_gap       = max_gap
        self.loop_top_k    = loop_top_k
        self.loop_min_gap  = loop_min_gap
        self.loop_geom_thr = loop_geom_thr

        self._orb     = cv2.ORB_create(500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.keyframes:   list[Keyframe]          = []
        self.image_paths: list[Path]              = []
        self.features:    np.ndarray              = np.empty((0,))
        self.orb_descs:   list[np.ndarray | None] = []
        self.graph:       nx.Graph                = nx.Graph()

        cache_dir.mkdir(parents=True, exist_ok=True)

    def _cp(self, name: str) -> Path:
        return self.cache_dir / name

    def _cache_ok(self) -> bool:
        return all(self._cp(f).exists() for f in self._CACHE)

    def build(self) -> None:
        with open(self.data_info, encoding="utf-8") as f:
            data = json.load(f)
        if not self.rebuild and self._cache_ok():
            self._load(data)
            return
        self._build_from_scratch(data)

    def _build_from_scratch(self, data: list[dict]) -> None:
        indices = select_keyframes(
            data, self.motion_stride, self.idle_stride, self.max_gap
        )
        self.keyframes   = []
        self.image_paths = []
        for nid, raw in enumerate(indices):
            entry  = data[raw]
            action = first_nav_action(entry["action"])
            self.keyframes.append(Keyframe(nid, raw, entry["image"], action))
            self.image_paths.append(self.image_dir / entry["image"])
        n = len(self.keyframes)
        print(f"[map] {n} keyframes from {len(data)} frames")

        print("[map] extracting DINOv2 features ...")
        self.features = self.extractor.extract_batch(self.image_paths)

        print("[map] extracting ORB descriptors ...")
        self.orb_descs = []
        for path in self.image_paths:
            img = cv2.imread(str(path))
            if img is None:
                self.orb_descs.append(None)
                continue
            gray = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2GRAY)
            _, des = self._orb.detectAndCompute(gray, None)
            self.orb_descs.append(des)

        norms      = np.linalg.norm(self.features, axis=1, keepdims=True) + 1e-8
        feats_norm = (self.features / norms).astype(np.float32)

        print("[map] building graph ...")
        self.graph = nx.Graph()
        for kf in self.keyframes:
            self.graph.add_node(kf.node_id, raw_index=kf.raw_index,
                                image_name=kf.image_name)

        # Temporal edges: store the EXACT action sequence between keyframes so
        # multi-action spans (e.g. forward-forward-left-left-forward) replay
        # faithfully instead of collapsing to one repeated action.
        for left, right in zip(self.keyframes[:-1], self.keyframes[1:]):
            span_actions = [
                first_nav_action(data[k]["action"])
                for k in range(left.raw_index + 1, right.raw_index + 1)
            ]
            gap = len(span_actions)
            weight = max(1.0, gap / float(self.max_gap))
            self.graph.add_edge(
                left.node_id, right.node_id,
                edge_type="temporal",
                action_seq=span_actions,
                gap=gap,
                weight=weight,
            )

        print("[map] detecting loop closures ...")
        loops = 0
        for i in range(n):
            sim = feats_norm[i] @ feats_norm.T
            lo = max(0, i - self.loop_min_gap)
            hi = min(n, i + self.loop_min_gap + 1)
            sim[lo:hi]  = -1.0
            sim[:i + 1] = -1.0
            if not (sim > 0.05).any():
                continue
            k    = min(self.loop_top_k, int((sim > 0.05).sum()))
            topk = np.argpartition(sim, -k)[-k:]
            des_i = self.orb_descs[i]
            for j in topk:
                j = int(j)
                if sim[j] < 0.05 or self.graph.has_edge(i, j):
                    continue
                # Adaptive ORB inlier ratio: use min descriptor count, not 500
                des_j = self.orb_descs[j]
                if des_i is None or des_j is None:
                    continue
                denom = max(1, min(len(des_i), len(des_j)))
                cnt   = orb_good_matches(des_i, des_j, self._matcher)
                ratio = cnt / denom
                if ratio >= self.loop_geom_thr:
                    # Loop edges are zero-cost teleports: same physical place,
                    # so traversing them costs no actions.  weight is tiny but
                    # nonzero so Dijkstra has a deterministic tie-break.
                    self.graph.add_edge(
                        i, j,
                        edge_type="loop",
                        action_seq=[],
                        gap=0,
                        weight=1e-3,
                        geom_score=ratio,
                        bow_score=float(sim[j]),
                    )
                    loops += 1
        print(f"[map] {loops} loop closures | "
              f"{self.graph.number_of_edges()} total edges")
        self._save()

    def _save(self) -> None:
        with open(self._cp("kf.pkl"),    "wb") as f: pickle.dump(self.keyframes, f)
        np.save(self._cp("feats.npy"),               self.features)
        with open(self._cp("orb.pkl"),   "wb") as f: pickle.dump(self.orb_descs, f)
        with open(self._cp("graph.pkl"), "wb") as f: pickle.dump(self.graph, f)
        print("[map] cache saved")

    def _load(self, data: list[dict]) -> None:
        with open(self._cp("kf.pkl"),    "rb") as f: self.keyframes = pickle.load(f)
        self.features = np.load(self._cp("feats.npy"))
        with open(self._cp("orb.pkl"),   "rb") as f: self.orb_descs = pickle.load(f)
        with open(self._cp("graph.pkl"), "rb") as f: self.graph     = pickle.load(f)
        self.image_paths = [self.image_dir / kf.image_name for kf in self.keyframes]
        print(f"[map] loaded: {len(self.keyframes)} kf, "
              f"{self.graph.number_of_edges()} edges")


# -- localizer -----------------------------------------------------------------

class DINOv2Localizer:
    """
    DINOv2 cosine retrieval + ORB re-ranking + hysteresis with force-switch
    + history voting.  Runs DINOv2 inference per call -- use sparingly.
    """

    def __init__(
        self,
        vmap:            TopologicalMap,
        extractor:       DINOv2Extractor,
        retrieval_top_k: int   = 20,
        orb_top_k:       int   = 8,
        history_size:    int   = 5,
        switch_margin:   float = 0.03,
        max_reject:      int   = 8,
    ):
        self.vmap            = vmap
        self.extractor       = extractor
        self.retrieval_top_k = retrieval_top_k
        self.orb_top_k       = orb_top_k
        self.switch_margin   = switch_margin
        self.max_reject      = max_reject

        self._orb     = cv2.ORB_create(500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._history: deque[int] = deque(maxlen=history_size)

        norms        = np.linalg.norm(vmap.features, axis=1, keepdims=True) + 1e-8
        self.feats_n = (vmap.features / norms).astype(np.float32)

        self.last_node:     int   = 0
        self.last_score:    float = 0.0
        self._reject_count: int   = 0

    def localize(self, bgr: np.ndarray) -> tuple[int, float]:
        feat = self.extractor.extract(bgr)
        sim  = self.feats_n @ feat

        cands: set[int] = set()
        if self.last_node in self.vmap.graph:
            cands.add(self.last_node)
            cands.update(int(nb) for nb in self.vmap.graph.neighbors(self.last_node))
        k     = min(self.retrieval_top_k, len(sim))
        top_k = set(int(i) for i in np.argpartition(sim, -k)[-k:])
        cands.update(top_k)
        sorted_cands = sorted(cands, key=lambda i: float(sim[i]), reverse=True)

        img_s = cv2.resize(bgr, (320, 180))
        gray  = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
        _, des_q = self._orb.detectAndCompute(gray, None)
        best_node  = sorted_cands[0]
        best_count = -1
        for idx in sorted_cands[:self.orb_top_k]:
            cnt = orb_good_matches(des_q, self.vmap.orb_descs[idx], self._matcher)
            if cnt > best_count:
                best_count = cnt
                best_node  = idx

        # Hysteresis: keep last_node unless margin exceeded OR the new node is
        # a graph neighbour of last_node (implies smooth motion) OR we've been
        # rejecting too many switches in a row (force resync).
        if best_node != self.last_node:
            margin_ok = (
                float(sim[best_node]) - float(sim[self.last_node])
                >= self.switch_margin
            )
            is_neighbor = (
                self.last_node in self.vmap.graph
                and best_node in self.vmap.graph.neighbors(self.last_node)
            )
            if margin_ok or is_neighbor:
                self._reject_count = 0
            else:
                self._reject_count += 1
                if self._reject_count < self.max_reject:
                    best_node = self.last_node
                else:
                    self._reject_count = 0
        else:
            self._reject_count = 0

        self._history.append(best_node)
        voted = Counter(self._history).most_common(1)[0][0]
        self.last_node  = voted
        self.last_score = float(sim[voted])
        return voted, self.last_score

    def localize_targets(self, targets: list[np.ndarray]) -> tuple[int, float]:
        """
        Goal localization weighted toward the front view, since exploration
        keyframes are forward-facing -- side/back views match the same place
        at a different yaw and only serve as soft tie-breakers.
        """
        if not targets:
            return 0, 0.0

        front_feat = self.extractor.extract(targets[0])
        front_sim  = self.feats_n @ front_feat

        aux = np.zeros_like(front_sim)
        aux_views = [t for t in targets[1:4] if t is not None and t.ndim >= 3]
        for img in aux_views:
            aux += self.feats_n @ self.extractor.extract(img)
        if aux_views:
            aux /= len(aux_views)

        combined = 0.7 * front_sim + 0.3 * aux
        best     = int(np.argmax(combined))
        return best, float(combined[best])


# -- planner -------------------------------------------------------------------

class Planner:
    """
    Dijkstra over the graph.  Loop edges are kept (their weights are tiny so
    they act as shortcuts) but they contribute zero actions to the replay.
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph

    def shortest_path(self, start: int, goal: int) -> list[int]:
        if start == goal:
            return [start]
        try:
            return nx.dijkstra_path(self.graph, start, goal, weight="weight")
        except nx.NetworkXNoPath:
            return [start]

    def _edge_actions(self, a: int, b: int) -> list[str]:
        edge = self.graph[a][b]
        if edge.get("edge_type") == "loop":
            return []
        return list(edge.get("action_seq", ["FORWARD"]))

    def action_string(self, path: list[int]) -> list[str]:
        out: list[str] = []
        for a, b in zip(path[:-1], path[1:]):
            out.extend(self._edge_actions(a, b))
        return out

    def action_sequence(self, path: list[int], max_len: int = 10000) -> list[Action]:
        seq: list[Action] = []
        for action in self.action_string(path):
            if len(seq) >= max_len:
                break
            if action in ACTION_FLAG:
                seq.append(ACTION_FLAG[action])
        return seq

    def cumul_steps(self, path: list[int]) -> list[int]:
        cumul = [0]
        for a, b in zip(path[:-1], path[1:]):
            cumul.append(cumul[-1] + len(self._edge_actions(a, b)))
        return cumul

    def hint_summary(
        self, path: list[int], lookahead: int = 3
    ) -> tuple[str, list[tuple[str, int]]]:
        """Returns (next_action, run-length-encoded preview of upcoming actions)."""
        if len(path) < 2:
            return "AT_GOAL", []
        full = self.action_string(path)
        rle  = run_length_encode(full, skip_idle=True)[:lookahead]
        nxt  = rle[0][0] if rle else "FORWARD"
        return nxt, rle


# -- map visualizer -------------------------------------------------------------

class MapVisualizer:
    """
    Top-down view of the topological map.

    Keyframe positions come from integrating exploration actions into approximate
    (x, y, theta).  The fwd_step / turn_deg constants are arbitrary -- the map is
    NOT metric, but locally faithful enough to see "where am I and where is the
    goal."  Tune the constants if the layout looks too stretched/compressed in
    one axis or rotates incorrectly.

    Real-time loop:
        canvas = mapviz.render(current_node=N, goal_node=G, path=[N,..,G])
        cv2.imshow("Map", canvas)
    The static base (nodes + edges) is rendered once and cached.
    """

    BG_COLOR        = (25, 25, 25)
    NODE_COLOR      = (140, 140, 140)
    TEMPORAL_COLOR  = (70, 70, 70)
    LOOP_COLOR      = (255, 140, 0)     # blue-ish in BGR for loop closures
    PATH_COLOR      = (0, 255, 255)     # cyan-yellow
    CURRENT_COLOR   = (0, 255, 0)
    GOAL_COLOR      = (0, 165, 255)     # orange in BGR

    def __init__(
        self,
        vmap:           TopologicalMap,
        data_info_path: Path  = DATA_INFO,
        fwd_step:       float = 1.0,
        turn_deg:       float = 5.0,
        canvas_size:    int   = 600,
    ):
        self.vmap        = vmap
        self.canvas_size = canvas_size
        self.fwd_step    = fwd_step
        self.turn_deg    = turn_deg

        self.kf_pos: np.ndarray = self._integrate(data_info_path)  # (N, 3) -> x,y,th
        self._compute_canvas_pts()
        self._background = self._render_background()
        print(f"[map-viz] {len(self.kf_pos)} keyframes plotted "
              f"(fwd_step={fwd_step}, turn_deg={turn_deg})")

    # -- integration --------------------------------------------------------

    def _integrate(self, data_info_path: Path) -> np.ndarray:
        with open(data_info_path, encoding="utf-8") as f:
            data = json.load(f)
        x = y = th = 0.0
        positions: list[tuple[float, float, float]] = []
        cos = np.cos
        sin = np.sin
        rad = np.radians
        for entry in data:
            a = first_nav_action(entry["action"])
            if a == "FORWARD":
                x += self.fwd_step * cos(rad(th))
                y += self.fwd_step * sin(rad(th))
            elif a == "BACKWARD":
                x -= self.fwd_step * cos(rad(th))
                y -= self.fwd_step * sin(rad(th))
            elif a == "LEFT":
                th += self.turn_deg
            elif a == "RIGHT":
                th -= self.turn_deg
            positions.append((x, y, th))
        return np.array(
            [positions[kf.raw_index] for kf in self.vmap.keyframes],
            dtype=np.float32,
        )

    def _compute_canvas_pts(self) -> None:
        x = self.kf_pos[:, 0]
        y = self.kf_pos[:, 1]
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        margin = 25
        s = self.canvas_size - 2 * margin
        span = max(xmax - xmin, ymax - ymin, 1.0)
        cx = margin + (x - xmin) / span * s
        cy = margin + s - (y - ymin) / span * s    # flip y for canvas coords
        self.pts = np.column_stack([cx, cy]).astype(int)
        self._world_to_canvas_scale = s / span
        self._world_origin = (xmin, ymin)

    # -- rendering ----------------------------------------------------------

    def _render_background(self) -> np.ndarray:
        canvas = np.full(
            (self.canvas_size, self.canvas_size, 3), self.BG_COLOR[0], dtype=np.uint8
        )
        canvas[:] = self.BG_COLOR
        # Edges: temporal first (gray), loops on top (blue) so they stand out.
        for u, v, edata in self.vmap.graph.edges(data=True):
            if edata.get("edge_type") != "temporal":
                continue
            cv2.line(canvas, tuple(self.pts[u]), tuple(self.pts[v]),
                     self.TEMPORAL_COLOR, 1, cv2.LINE_AA)
        for u, v, edata in self.vmap.graph.edges(data=True):
            if edata.get("edge_type") != "loop":
                continue
            cv2.line(canvas, tuple(self.pts[u]), tuple(self.pts[v]),
                     self.LOOP_COLOR, 1, cv2.LINE_AA)
        for px, py in self.pts:
            cv2.circle(canvas, (int(px), int(py)), 1, self.NODE_COLOR, -1)
        return canvas

    def render(
        self,
        current_node: int | None = None,
        goal_node:    int | None = None,
        path:         list[int] | None = None,
    ) -> np.ndarray:
        canvas = self._background.copy()
        n = len(self.pts)

        # Highlight the planned path
        if path and len(path) > 1:
            for u, v in zip(path[:-1], path[1:]):
                if 0 <= u < n and 0 <= v < n:
                    cv2.line(canvas, tuple(self.pts[u]), tuple(self.pts[v]),
                             self.PATH_COLOR, 2, cv2.LINE_AA)

        # Goal marker
        if goal_node is not None and 0 <= goal_node < n:
            gx, gy = self.pts[goal_node]
            cv2.circle(canvas, (int(gx), int(gy)), 8, self.GOAL_COLOR, -1)
            cv2.circle(canvas, (int(gx), int(gy)), 11, self.GOAL_COLOR, 2)
            cv2.putText(canvas, "GOAL", (int(gx) + 12, int(gy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        self.GOAL_COLOR, 1, cv2.LINE_AA)

        # Current position + heading
        if current_node is not None and 0 <= current_node < n:
            cx, cy = self.pts[current_node]
            cv2.circle(canvas, (int(cx), int(cy)), 6, self.CURRENT_COLOR, -1)
            cv2.circle(canvas, (int(cx), int(cy)), 9, self.CURRENT_COLOR, 2)
            th = float(self.kf_pos[current_node, 2])
            ex = cx + 18 * np.cos(np.radians(th))
            ey = cy - 18 * np.sin(np.radians(th))   # canvas y is flipped
            cv2.arrowedLine(canvas, (int(cx), int(cy)), (int(ex), int(ey)),
                            self.CURRENT_COLOR, 2, line_type=cv2.LINE_AA,
                            tipLength=0.4)
            cv2.putText(canvas, f"YOU  n={current_node}",
                        (int(cx) + 12, int(cy) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        self.CURRENT_COLOR, 1, cv2.LINE_AA)

        # Legend
        legend = [
            ("temporal",  self.TEMPORAL_COLOR),
            ("loop",      self.LOOP_COLOR),
            ("path",      self.PATH_COLOR),
            ("you",       self.CURRENT_COLOR),
            ("goal",      self.GOAL_COLOR),
        ]
        for i, (label, color) in enumerate(legend):
            ly = 14 + i * 16
            cv2.line(canvas, (8, ly), (24, ly), color, 2)
            cv2.putText(canvas, label, (28, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (220, 220, 220), 1, cv2.LINE_AA)
        return canvas


# -- player --------------------------------------------------------------------

class SolutionPlayer(Player):
    """
    Modes:
      'auto'   -- automatic replay with periodic relocalize+replan
      'manual' -- hints shown on screen, human drives
      'both'   -- auto navigation + hint display + keyboard override (default)
    """

    # Auto-mode periodic relocalization.  At ~10-20 Hz simulation, 200 frames
    # is roughly every 10-20 seconds -- frequent enough to catch drift, rare
    # enough that DINOv2 inference doesn't dominate the loop.
    AUTO_RELOCALIZE_INTERVAL = 200
    # How far off-path before we replan.
    REPLAN_HOPS_THRESHOLD    = 3

    def __init__(
        self,
        mode:         str   = "both",
        rebuild:      bool  = False,
        show_map:     bool  = True,
        map_fwd_step: float = 1.0,
        map_turn_deg: float = 5.0,
    ):
        self.mode         = mode.lower()
        self.rebuild      = rebuild
        self.show_map     = show_map
        self.map_fwd_step = map_fwd_step
        self.map_turn_deg = map_turn_deg

        self.extractor:  DINOv2Extractor   | None = None
        self.vmap:       TopologicalMap    | None = None
        self.localizer:  DINOv2Localizer   | None = None
        self.planner:    Planner           | None = None
        self.mapviz:     MapVisualizer     | None = None

        self.fpv:           np.ndarray | None = None
        self.goal_node:     int | None        = None
        self.current_node:  int | None        = None
        self.current_path:  list[int]         = []
        self.action_queue:  list[Action]      = []
        self._path_cumul:   list[int]         = []
        self._queue_total:  int               = 0
        self._frame:        int               = 0
        self._last_relocalize_frame: int      = 0
        self._nav_ready:    bool              = False
        self._done:         bool              = False

        # Hint state for display
        self._hint_node:    int                    = 0
        self._hint_score:   float                  = 0.0
        self._hint_action:  str                    = "IDLE"
        self._hint_summary: list[tuple[str, int]]  = []
        self._hint_hops:    int                    = 0
        self.status:        str                    = "init"

        self.screen   = None
        self.keymap:  dict | None = None
        self.manual_act = Action.IDLE
        self._bootstrap_failed: bool = False

        super().__init__()

    def _bootstrap_stack(self) -> None:
        if self.extractor is None:
            self.extractor = DINOv2Extractor()
        if self.vmap is None:
            self.vmap = TopologicalMap(self.extractor, rebuild=self.rebuild)
            self.vmap.build()
        if self.localizer is None:
            self.localizer = DINOv2Localizer(self.vmap, self.extractor)
        if self.planner is None:
            self.planner = Planner(self.vmap.graph)
        if self.show_map and self.mapviz is None and self.vmap is not None:
            self.mapviz = MapVisualizer(
                self.vmap,
                fwd_step=self.map_fwd_step,
                turn_deg=self.map_turn_deg,
            )

    # -- lifecycle --------------------------------------------------------------

    def reset(self) -> None:
        self.fpv           = None
        self.current_node  = None
        self.current_path  = []
        self.action_queue  = []
        self._path_cumul   = []
        self._queue_total  = 0
        self._frame        = 0
        self._last_relocalize_frame = 0
        self._nav_ready    = False
        self._done         = False
        self.manual_act    = Action.IDLE
        self.screen        = None
        self.status        = "reset"

        pygame.init()
        for win in (TARGET_WINDOW_NAME, "Map"):
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass

        if not self._bootstrap_failed:
            try:
                self._bootstrap_stack()
            except Exception as exc:
                self._bootstrap_failed = True
                self.status = f"bootstrap error: {exc}"
                print(f"[nav] bootstrap failed in reset: {exc}")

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
        if self.extractor is None or self.vmap is None or self.localizer is None or self.planner is None:
            self._bootstrap_stack()

        self._resolve_goal()
        self._plan_from(0)

        self._nav_ready = True
        self.status = f"ready  goal={self.goal_node}  mode={self.mode}"
        print(f"[nav] pre_navigation done  goal={self.goal_node}  mode={self.mode}")

    def set_target_images(self, images) -> None:
        super().set_target_images(images)
        self._show_target_images(images)

    # -- planning helpers ------------------------------------------------------

    def _plan_from(self, start_node: int) -> None:
        if self.planner is None or self.goal_node is None:
            return
        path = self.planner.shortest_path(start_node, self.goal_node)
        self.current_path  = path
        self._path_cumul   = self.planner.cumul_steps(path)
        self.action_queue  = self.planner.action_sequence(path)
        self._queue_total  = len(self.action_queue)
        nxt, rle           = self.planner.hint_summary(path)
        self._hint_action  = nxt
        self._hint_summary = rle
        self._hint_hops    = max(0, len(path) - 1)
        if self.mode in ("auto", "both"):
            print(f"[nav] plan {start_node}->{self.goal_node} "
                  f"hops={self._hint_hops} actions={self._queue_total}")

    # -- goal ------------------------------------------------------------------

    def _resolve_goal(self) -> None:
        targets = self.get_target_images()
        if not targets or self.localizer is None:
            return
        node, score = self.localizer.localize_targets(targets)
        self.goal_node      = node
        self._hint_node     = node
        self._hint_score    = score
        print(f"[nav] goal node={node}  score={score:.3f}")

    # -- see -------------------------------------------------------------------

    def see(self, fpv: np.ndarray) -> None:
        if fpv is None or fpv.ndim < 3:
            return
        self.fpv = fpv
        self._frame += 1

        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))

        if not self._nav_ready:
            pygame.display.set_caption("VSLAM Nav | exploring...")
            self._blit(fpv)
            return

        if self._state and self._state[1] == Phase.NAVIGATION:
            do_localize = self._should_localize()
            if do_localize and self.localizer is not None and self.goal_node is not None:
                node, score = self.localizer.localize(fpv)
                self.current_node = node
                self._hint_node   = node
                self._hint_score  = score
                self._last_relocalize_frame = self._frame

                if self.mode == "manual":
                    # Manual: replan every localization so hint follows the user.
                    if self.planner is not None:
                        path = self.planner.shortest_path(node, self.goal_node)
                        self.current_path = path
                        nxt, rle = self.planner.hint_summary(path)
                        self._hint_action  = nxt
                        self._hint_summary = rle
                        self._hint_hops    = max(0, len(path) - 1)
                else:
                    # Auto/both: replan only if drifted off the planned path.
                    self._maybe_replan(node)

            # Dead-reckoning hint advance for auto/both: the queue is how we
            # know where we "should" be along the planned path, so display the
            # next-upcoming action even between relocalizations.
            if (self.mode in ("auto", "both")
                    and self._queue_total > 0
                    and self.current_path
                    and self.planner is not None):
                self._update_dr_hint()

        q = len(self.action_queue)
        self.status = (f"node={self._hint_node} goal={self.goal_node} "
                       f"hops={self._hint_hops} q={q}")
        pygame.display.set_caption(f"VSLAM Nav [{self.mode}] | {self.status}")
        self._draw_hint(fpv)

        # Refresh the map view at ~6 Hz so cv2.imshow doesn't dominate the loop.
        if self.show_map and self.mapviz is not None and self._frame % 5 == 0:
            self._render_map()

    def _render_map(self) -> None:
        if self.mapviz is None:
            return
        canvas = self.mapviz.render(
            current_node=self._hint_node,
            goal_node=self.goal_node,
            path=self.current_path,
        )
        try:
            cv2.imshow("Map", canvas)
            cv2.waitKey(1)
        except cv2.error:
            pass

    def _should_localize(self) -> bool:
        if self.mode == "manual":
            return self._frame % 10 == 0
        if self.mode == "both":
            return self._frame % 10 == 0
        # auto: relocalize on a coarser interval, plus a denser pass at the
        # tail of the queue to catch the goal precisely.
        if len(self.action_queue) < 200:
            return self._frame % 10 == 0
        return self._frame - self._last_relocalize_frame >= self.AUTO_RELOCALIZE_INTERVAL

    def _maybe_replan(self, localized_node: int) -> None:
        if self.planner is None or self.goal_node is None:
            return
        if not self.current_path:
            self._plan_from(localized_node)
            return
        # On-path means the localized node sits on (or near) the remaining path.
        if localized_node in self.current_path:
            idx = self.current_path.index(localized_node)
            # Truncate path to current position; rebuild queue from here so the
            # remaining replay aligns with where we actually are.
            remaining = self.current_path[idx:]
            new_queue = self.planner.action_sequence(remaining)
            # Only adopt the truncation if it doesn't shorten by a wild amount
            # (guards against a localizer false-positive jumping us forward).
            consumed_estimate = self._queue_total - len(self.action_queue)
            expected_consumed = self._path_cumul[idx] if idx < len(self._path_cumul) else 0
            if abs(expected_consumed - consumed_estimate) <= self.AUTO_RELOCALIZE_INTERVAL:
                self.current_path = remaining
                self._path_cumul  = self.planner.cumul_steps(remaining)
                self.action_queue = new_queue
                self._queue_total = len(new_queue)
                return
        # Off-path: replan from scratch.
        print(f"[nav] off-path (loc={localized_node}); replanning")
        self._plan_from(localized_node)

    def _update_dr_hint(self) -> None:
        steps_done = self._queue_total - len(self.action_queue)
        node_idx = 0
        for i, c in enumerate(self._path_cumul):
            if c <= steps_done:
                node_idx = i
            else:
                break
        node_idx = min(node_idx, len(self.current_path) - 1)
        dr_node = self.current_path[node_idx]
        self._hint_node = dr_node
        self._hint_hops = max(0, len(self.current_path) - 1 - node_idx)
        if node_idx + 1 < len(self.current_path) and self.planner is not None:
            sub = self.current_path[node_idx:]
            nxt, rle = self.planner.hint_summary(sub)
            self._hint_action  = nxt
            self._hint_summary = rle

    # -- display ----------------------------------------------------------------

    def _blit(self, fpv: np.ndarray) -> None:
        surf = pygame.image.frombuffer(
            fpv[:, :, ::-1].tobytes(), fpv.shape[1::-1], "RGB"
        )
        self.screen.blit(surf, (0, 0))
        pygame.display.update()

    def _draw_hint(self, fpv: np.ndarray) -> None:
        surf = pygame.image.frombuffer(
            fpv[:, :, ::-1].tobytes(), fpv.shape[1::-1], "RGB"
        )
        self.screen.blit(surf, (0, 0))

        font_big   = pygame.font.SysFont("Arial", 48, bold=True)
        font_med   = pygame.font.SysFont("Arial", 22, bold=True)
        font_small = pygame.font.SysFont("Arial", 18)
        w, h = fpv.shape[1], fpv.shape[0]

        bar = pygame.Surface((w, 30), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 160))
        self.screen.blit(bar, (0, 0))
        info = (f"node={self._hint_node}  goal={self.goal_node}  "
                f"hops={self._hint_hops}  conf={self._hint_score:.2f}  "
                f"q={len(self.action_queue)}")
        txt = font_small.render(info, True, (255, 255, 255))
        self.screen.blit(txt, (6, 6))

        # Big action arrow at bottom-centre
        arrow = ACTION_ARROW.get(self._hint_action, "?")
        arrow_surf = font_big.render(arrow, True, (0, 255, 80))
        arrow_rect = arrow_surf.get_rect(center=(w // 2, h - 60))
        bg = pygame.Surface((60, 60), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 140))
        self.screen.blit(bg, (arrow_rect.x - 6, arrow_rect.y - 6))
        self.screen.blit(arrow_surf, arrow_rect)

        # Lookahead summary -- e.g. "^x12  >x3  ^x8"
        if self._hint_summary:
            preview = "  ".join(
                f"{ACTION_ARROW.get(a, '?')}x{c}" for a, c in self._hint_summary
            )
        else:
            preview = self._hint_action
        prev_surf = font_med.render(preview, True, (200, 255, 200))
        prev_rect = prev_surf.get_rect(center=(w // 2, h - 18))
        prev_bg = pygame.Surface(
            (prev_rect.width + 12, prev_rect.height + 6), pygame.SRCALPHA
        )
        prev_bg.fill((0, 0, 0, 140))
        self.screen.blit(prev_bg, (prev_rect.x - 6, prev_rect.y - 3))
        self.screen.blit(prev_surf, prev_rect)

        pygame.display.update()

    def _show_target_images(self, images: list[np.ndarray] | None = None) -> None:
        targets = images if images is not None else self.get_target_images()
        if not targets:
            return

        base = targets[0]
        if base is None or base.ndim < 3:
            return
        h, w = base.shape[:2]

        panes: list[np.ndarray] = []
        for i in range(4):
            if i < len(targets) and targets[i] is not None and targets[i].ndim >= 3:
                panes.append(targets[i].copy())
            else:
                panes.append(np.zeros((h, w, 3), dtype=np.uint8))

        top = cv2.hconcat(panes[:2])
        bot = cv2.hconcat(panes[2:])
        canvas = cv2.vconcat([top, bot])

        ch, cw = canvas.shape[:2]
        cv2.line(canvas, (cw // 2, 0), (cw // 2, ch), (0, 0, 0), 2)
        cv2.line(canvas, (0, ch // 2), (cw, ch // 2), (0, 0, 0), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y_off = 24
        x_off = 10
        cv2.putText(canvas, TARGET_LABELS[0], (x_off, y_off), font, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, TARGET_LABELS[1], (cw // 2 + x_off, y_off), font, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, TARGET_LABELS[2], (x_off, ch // 2 + y_off), font, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, TARGET_LABELS[3], (cw // 2 + x_off, ch // 2 + y_off), font, 0.65, (0, 0, 0), 2, cv2.LINE_AA)

        try:
            cv2.imshow(TARGET_WINDOW_NAME, canvas)
            cv2.waitKey(1)
        except cv2.error:
            pass

    # -- act -------------------------------------------------------------------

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

        if not self._nav_ready:
            return Action.QUIT

        if not (self._state and self._state[1] == Phase.NAVIGATION):
            return Action.IDLE

        dir_mask = Action.FORWARD | Action.BACKWARD | Action.LEFT | Action.RIGHT | Action.CHECKIN
        override = self.manual_act & dir_mask
        if override != Action.IDLE:
            return override

        if self.mode == "manual":
            return Action.IDLE

        return self._auto_act()

    def _auto_act(self) -> Action:
        if self._done:
            return Action.CHECKIN

        if (self.current_node is not None
                and self.goal_node is not None
                and self.current_node == self.goal_node):
            print(f"[nav] early arrival at node={self.current_node}")
            self._done = True
            return Action.CHECKIN

        if self.action_queue:
            return self.action_queue.pop(0)

        print("[nav] queue exhausted, attempting CHECKIN")
        self._done = True
        return Action.CHECKIN


# -- entry point ---------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DINOv2 VSLAM navigator")
    parser.add_argument("--mode",    default="both",
                        choices=["auto", "manual", "both"],
                        help="auto=open-loop, manual=hints only, both=auto+hints+override")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild map cache from scratch")
    parser.add_argument("--no-map", action="store_true",
                        help="Disable the live map visualization window")
    parser.add_argument("--map-fwd-step", type=float, default=1.0,
                        help="Units of forward motion per FORWARD frame (visualization only)")
    parser.add_argument("--map-turn-deg", type=float, default=5.0,
                        help="Degrees of yaw per LEFT/RIGHT frame (visualization only)")
    args = parser.parse_args()

    import vis_nav_game
    vis_nav_game.play(the_player=SolutionPlayer(
        mode=args.mode,
        rebuild=args.rebuild,
        show_map=not args.no_map,
        map_fwd_step=args.map_fwd_step,
        map_turn_deg=args.map_turn_deg,
    ))
