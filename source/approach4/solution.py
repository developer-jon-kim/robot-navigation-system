"""
Approach 4 – Exploration-replay VSLAM with Dijkstra shortcuts.

Core idea:
  The exploration data already contains the correct actions to traverse every
  edge in the map.  For temporal edges we replay the recorded action_hint for
  exactly `gap` frames – guaranteed to physically move the robot between the
  two keyframe positions.  For loop-closure shortcut edges (VSLAM) we emit a
  single FORWARD to "confirm" the arrival at the visually-matched node.

  Dijkstra over the topological graph finds the shortest path (hops × weight),
  which may skip detours by jumping through loop-closure edges.

Localization:
  Compact cosine similarity only (no ORB per frame) – runs in < 1 ms.
  A lightweight hysteresis keeps the current node sticky; we only switch when
  the challenger beats the incumbent by a clear margin.  After each action the
  dead-reckoning anchor advances proportionally through the planned path so the
  localizer stays in the right neighbourhood.

Display:
  cv2.imshow – no pygame, eliminates the pygame-event-queue bug that caused
  Approach 3's navigation phase to exit immediately.

Phase handling:
  During the exploration phase the player returns Action.QUIT every frame so
  the game advances to navigation as quickly as possible.  The internal
  _nav_ready flag prevents premature quitting once pre_navigation has been
  called.
"""

from __future__ import annotations

import json
import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from vis_nav_game import Action, Phase, Player

# ── paths ──────────────────────────────────────────────────────────────────────
SOURCE_DIR  = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent          # …/vis_nav_player/
DATA_INFO   = PROJECT_DIR / "data" / "exploration_data" / "data_info.json"
IMAGE_DIR   = PROJECT_DIR / "data" / "exploration_data" / "images"

# Reuse approach3's cache (same map format)
CACHE_DIR   = SOURCE_DIR.parent / "approach3" / "cache"

NAV_ACTIONS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
ACTION_FLAG = {
    "FORWARD":  Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT":     Action.LEFT,
    "RIGHT":    Action.RIGHT,
}


# ── feature helpers ────────────────────────────────────────────────────────────

def first_nav_action(actions: list[str]) -> str:
    for a in actions:
        if a in NAV_ACTIONS:
            return a
    return "IDLE"


def compact_feature(bgr: np.ndarray) -> np.ndarray:
    """Mean-subtracted 32×24 grayscale patch + HSV histogram, L2-normalised."""
    img = cv2.resize(bgr, (320, 180))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gs   = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) / 255.0
    gs  -= gs.mean()
    gn   = float(np.linalg.norm(gs))
    if gn > 0:
        gs /= gn

    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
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


# ── keyframe selection ─────────────────────────────────────────────────────────

def select_keyframes(
    data:          list[dict],
    motion_stride: int = 6,
    idle_stride:   int = 30,
    max_gap:       int = 20,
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


@dataclass
class Keyframe:
    node_id:    int
    raw_index:  int
    image_name: str
    action:     str


# ── map ────────────────────────────────────────────────────────────────────────

class VSLAMMap:
    """Identical to approach3's map – loads from the same cache files."""

    _CACHE = ("a3_kf.pkl", "a3_feats.npy", "a3_orb.pkl", "a3_graph.pkl")

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir  = cache_dir
        self.keyframes:  list[Keyframe]          = []
        self.features:   np.ndarray              = np.empty((0,))
        self.orb_descs:  list[np.ndarray | None] = []
        self.graph:      nx.Graph                = nx.Graph()

    def _cp(self, name: str) -> Path:
        return self.cache_dir / name

    def _cache_ok(self) -> bool:
        return all(self._cp(f).exists() for f in self._CACHE)

    def build(self) -> None:
        if self._cache_ok():
            self._load()
            return
        # Cache missing – need to rebuild.  Delegate to approach3's map builder.
        print("[Approach4] No cache found at", self.cache_dir)
        print("[Approach4] Run approach3 once to build the cache, then retry.")
        raise FileNotFoundError(f"Map cache not found in {self.cache_dir}")

    def _load(self) -> None:
        with open(self._cp("a3_kf.pkl"),   "rb") as f: self.keyframes = pickle.load(f)
        self.features = np.load(self._cp("a3_feats.npy"))
        with open(self._cp("a3_orb.pkl"),  "rb") as f: self.orb_descs = pickle.load(f)
        with open(self._cp("a3_graph.pkl"),"rb") as f: self.graph     = pickle.load(f)
        print(f"[Approach4] map loaded: {len(self.keyframes)} kf, "
              f"{self.graph.number_of_edges()} edges")


# ── localizer ─────────────────────────────────────────────────────────────────

class FastLocalizer:
    """
    Compact-cosine-only localizer with hysteresis.
    No ORB per frame – runs in < 1 ms on CPU.
    """

    def __init__(
        self,
        vmap:          VSLAMMap,
        top_k:         int   = 15,
        switch_margin: float = 0.05,
        history:       int   = 3,
    ):
        self.vmap          = vmap
        self.top_k         = top_k
        self.switch_margin = switch_margin

        norms           = np.linalg.norm(vmap.features, axis=1, keepdims=True) + 1e-8
        self.feats_n    = (vmap.features / norms).astype(np.float32)
        self._hist: deque[int] = deque(maxlen=history)

        self.last_node:  int   = 0
        self.last_score: float = 0.0

    def localize(self, bgr: np.ndarray) -> tuple[int, float]:
        feat = compact_feature(bgr)
        sim  = self.feats_n @ feat

        # always consider current node and its neighbours
        cands: set[int] = set()
        if self.last_node in self.vmap.graph:
            cands.add(self.last_node)
            cands.update(int(nb) for nb in self.vmap.graph.neighbors(self.last_node))

        k     = min(self.top_k, len(sim))
        top_k = set(int(i) for i in np.argpartition(sim, -k)[-k:])
        cands.update(top_k)

        best_idx   = max(cands, key=lambda i: float(sim[i]))
        best_score = float(sim[best_idx])

        # hysteresis: only switch if challenger is clearly better
        if best_idx != self.last_node:
            if best_score - float(sim[self.last_node]) < self.switch_margin:
                best_idx   = self.last_node
                best_score = float(sim[self.last_node])

        self._hist.append(best_idx)
        # majority vote over recent history
        from collections import Counter
        voted = Counter(self._hist).most_common(1)[0][0]

        self.last_node  = voted
        self.last_score = float(sim[voted])
        return voted, self.last_score

    def localize_targets(self, targets: list[np.ndarray]) -> tuple[int, float]:
        """Return (goal_node, score) from target images using compact cosine."""
        if not targets:
            return 0, 0.0
        agg = np.zeros(len(self.feats_n), dtype=np.float32)
        for img in targets[:4]:
            feat  = compact_feature(img)
            agg  += self.feats_n @ feat
        agg /= max(1, len(targets[:4]))
        best = int(np.argmax(agg))
        return best, float(agg[best])


# ── planner ───────────────────────────────────────────────────────────────────

class ExplorationPlanner:
    """
    Dijkstra planner.  Action sequence follows exploration-data actions for
    temporal edges (gap repeats) and emits FORWARD once for loop-closure edges.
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

    def action_sequence(self, path: list[int], max_len: int = 150) -> list[Action]:
        """
        Build the per-frame action list.
        Temporal edges: repeat action_hint for `gap` frames.
        Loop-closure edges: one FORWARD.
        """
        if len(path) < 2:
            return []
        seq: list[Action] = []
        for a, b in zip(path[:-1], path[1:]):
            if len(seq) >= max_len:
                break
            edge = self.graph[a][b]
            hint = str(edge.get("action_hint", "FORWARD"))
            if hint not in ACTION_FLAG:
                hint = "FORWARD"

            if edge.get("edge_type") == "temporal":
                gap = int(edge.get("gap", 1))
            else:
                gap = 1   # loop-closure: one confirmation step

            repeats = min(gap, max_len - len(seq))
            act     = ACTION_FLAG[hint]
            seq.extend([act] * repeats)
        return seq

    def cumul_steps(self, path: list[int]) -> list[int]:
        """Return list of cumulative game steps to reach path[i] from path[0]."""
        cumul = [0]
        for a, b in zip(path[:-1], path[1:]):
            edge = self.graph[a][b]
            gap  = int(edge.get("gap", 1)) if edge.get("edge_type") == "temporal" else 1
            cumul.append(cumul[-1] + gap)
        return cumul


# ── player ────────────────────────────────────────────────────────────────────

class Approach4Player(Player):
    """
    Fully autonomous player using open-loop exploration replay.

    Strategy:
      The robot always starts at node 0 (the beginning of the exploration
      trajectory).  At pre_navigation we run Dijkstra from node 0 to the
      goal node and build the FULL action sequence for that path (no cap).
      We then replay those actions exactly, without relocalizing mid-path.

      Localization is used only to:
        a) Identify the goal node from target images (once, at startup).
        b) Detect early arrival at the goal (CHECKIN opportunity).

      This avoids the instability of replanning on noisy per-frame
      localization: the robot follows the exact exploration actions that
      were physically recorded traversing each edge.
    """

    def __init__(self):
        self._nav_ready  = False
        self.vmap:      VSLAMMap           | None = None
        self.localizer: FastLocalizer      | None = None
        self.planner:   ExplorationPlanner | None = None

        self.fpv:          np.ndarray | None = None
        self.goal_node:    int | None        = None
        self.current_node: int | None        = None
        self.action_queue: list[Action]      = []
        self._total_acts:  int               = 0
        self._done:        bool              = False
        self.status:       str               = "init"

        super().__init__()

    # ── lifecycle ──────────────────────────────────────────────────────────────

    def reset(self) -> None:
        self.fpv          = None
        self.current_node = None
        self.action_queue = []
        self._total_acts  = 0
        self._done        = False
        self._nav_ready   = False
        self.status       = "reset"

    def pre_navigation(self) -> None:
        super().pre_navigation()
        if self.vmap is None:
            self.vmap      = VSLAMMap()
            self.vmap.build()
            self.localizer = FastLocalizer(self.vmap)
            self.planner   = ExplorationPlanner(self.vmap.graph)

        self._resolve_goal()

        # Build the full action sequence from node 0 to goal right now,
        # before navigation starts, so we have no planning latency in-game.
        if self.goal_node is not None and self.planner is not None:
            path = self.planner.shortest_path(0, self.goal_node)
            # No max_len cap – build the complete sequence
            self.action_queue = self.planner.action_sequence(path, max_len=10000)
            self._total_acts  = len(self.action_queue)
            hops = max(0, len(path) - 1)
            print(f"[Approach4] path: 0->{self.goal_node} hops={hops} "
                  f"actions={self._total_acts}")
        else:
            print("[Approach4] WARNING: no goal node, will forward-only")

        self._nav_ready = True
        self.status = f"ready goal={self.goal_node} q={len(self.action_queue)}"
        print(f"[Approach4] pre_navigation done - goal={self.goal_node}")

    def set_target_images(self, images) -> None:
        super().set_target_images(images)
        # Goal is resolved in pre_navigation; this is a no-op after that.

    # ── goal ──────────────────────────────────────────────────────────────────

    def _resolve_goal(self) -> None:
        targets = self.get_target_images()
        if not targets or self.localizer is None:
            return
        node, score = self.localizer.localize_targets(targets)
        self.goal_node = node
        print(f"[Approach4] goal node={node}  score={score:.3f}")

    # ── see ───────────────────────────────────────────────────────────────────

    def see(self, fpv: np.ndarray) -> None:
        if fpv is None or fpv.ndim < 3:
            return
        self.fpv = fpv

        disp = fpv.copy()
        cv2.putText(disp, self.status, (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imshow("Approach4", disp)
        cv2.waitKey(1)

        # Only localize to check for early arrival
        if (self._nav_ready and not self._done
                and self._state and self._state[1] == Phase.NAVIGATION
                and self.localizer is not None and self.goal_node is not None):
            remaining = len(self.action_queue)
            # Check for arrival only when we're near the end of the queue
            if remaining < 200:
                node, _ = self.localizer.localize(fpv)
                self.current_node = node
                q = len(self.action_queue)
                self.status = (f"q={q}/{self._total_acts} "
                               f"node={node} goal={self.goal_node}")

    # ── act ───────────────────────────────────────────────────────────────────

    def act(self) -> Action:
        if not self._nav_ready:
            return Action.QUIT

        if not (self._state and self._state[1] == Phase.NAVIGATION):
            return Action.IDLE

        return self._auto_act()

    def _auto_act(self) -> Action:
        if self._done:
            return Action.CHECKIN

        # Early arrival detection (when localizer found the goal)
        if (self.current_node is not None
                and self.goal_node is not None
                and self.current_node == self.goal_node):
            print(f"[Approach4] early arrival at node={self.current_node}")
            self._done = True
            return Action.CHECKIN

        if self.action_queue:
            q = len(self.action_queue)
            if q % 100 == 0:
                self.status = f"q={q}/{self._total_acts} goal={self.goal_node}"
            return self.action_queue.pop(0)

        # Queue exhausted without early arrival – try checking in anyway
        print("[Approach4] queue exhausted, attempting CHECKIN")
        self._done = True
        return Action.CHECKIN


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Approach 4 – exploration-replay VSLAM")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild approach3 map cache before running")
    args = parser.parse_args()

    if args.rebuild:
        # build the cache via approach3's builder
        import sys
        sys.path.insert(0, str(SOURCE_DIR.parent / "approach3"))
        from solution import VSLAMMap as A3Map, DATA_INFO as A3_DI, IMAGE_DIR as A3_IM
        m = A3Map(data_info=A3_DI, image_dir=A3_IM,
                  cache_dir=SOURCE_DIR.parent / "approach3" / "cache",
                  rebuild=True)
        m.build()
        print("[Approach4] cache rebuilt")

    import vis_nav_game
    vis_nav_game.play(the_player=Approach4Player())
