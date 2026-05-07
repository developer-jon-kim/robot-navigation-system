from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pygame
from vis_nav_game import Action, Phase, Player

try:
    from .localization import HybridLocalizer
    from .mapping import IDLE_ACTION, LOOP_ACTION, MapBuilder, MappingArtifacts
    from .planner import GraphPlanner
    from .ui import AssistUI
except ImportError:
    from localization import HybridLocalizer
    from mapping import IDLE_ACTION, LOOP_ACTION, MapBuilder, MappingArtifacts
    from planner import GraphPlanner
    from ui import AssistUI


SOURCE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SOURCE_DIR.parent.parent
DATA_INFO = PROJECT_DIR / "data" / "exploration_data" / "data_info.json"
IMAGE_DIR = PROJECT_DIR / "data" / "exploration_data" / "images"
CACHE_DIR = SOURCE_DIR / "cache"

ACTION_HINT_TO_FLAG = {
    "FORWARD": Action.FORWARD,
    "BACKWARD": Action.BACKWARD,
    "LEFT": Action.LEFT,
    "RIGHT": Action.RIGHT,
    "AT_GOAL": Action.CHECKIN,
}


class Approach2Player(Player):
    def __init__(
        self,
        mode: str = "assist",
        use_cache: bool = True,
        rebuild_map: bool = False,
        cache_dir: Path | None = None,
        motion_stride: int = 8,
        idle_stride: int = 40,
        max_gap: int = 24,
        top_k_loops: int = 24,
        min_loop_gap: int = 18,
        straight_anchor_stride: int = 18,
        straight_run_min_len: int = 54,
        overfit_localization: bool = True,
    ):
        self.mode = mode.lower()
        if self.mode not in {"assist", "auto"}:
            self.mode = "assist"
        self.use_cache = use_cache
        self.rebuild_map = rebuild_map
        self.cache_dir = cache_dir if cache_dir is not None else CACHE_DIR
        self.motion_stride = motion_stride
        self.idle_stride = idle_stride
        self.max_gap = max_gap
        self.top_k_loops = top_k_loops
        self.min_loop_gap = min_loop_gap
        self.straight_anchor_stride = straight_anchor_stride
        self.straight_run_min_len = straight_run_min_len
        self.overfit_localization = overfit_localization

        self.fpv: np.ndarray | None = None
        self.manual_act = Action.IDLE
        self.screen = None
        self.keymap = None

        self.artifacts: MappingArtifacts | None = None
        self.localizer: HybridLocalizer | None = None
        self.planner: GraphPlanner | None = None
        self.ui = AssistUI()

        self.goal_node: int | None = None
        self.goal_candidates: list[int] = []
        self.goal_score = 0.0
        self.goal_degree = 0

        self.current_node: int | None = None
        self.current_score = 0.0
        self.current_margin = 0.0
        self.current_conf_label = "LOW"
        self.current_heading = "FWD"
        self.current_path: list[int] = []
        self.current_top_candidates: list[int] = []
        self.current_next_hint = "WAITING"
        self.current_decision_hint = "WAITING"
        self.current_hops_to_decision = 0
        self.current_status = "initializing"
        self.current_path_cost = 0.0

        self.auto_queue: list[Action] = []
        self.auto_replan_every = 8
        self.auto_step = 0

        super().__init__()

    def reset(self):
        self.fpv = None
        self.manual_act = Action.IDLE
        self.screen = None
        self.current_node = None
        self.current_score = 0.0
        self.current_margin = 0.0
        self.current_conf_label = "LOW"
        self.current_heading = "FWD"
        self.current_path = []
        self.current_top_candidates = []
        self.current_next_hint = "WAITING"
        self.current_decision_hint = "WAITING"
        self.current_hops_to_decision = 0
        self.current_status = "reset"
        self.current_path_cost = 0.0
        self.goal_degree = 0
        self.auto_queue = []
        self.auto_step = 0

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
        builder = MapBuilder(
            data_info_path=DATA_INFO,
            image_dir=IMAGE_DIR,
            cache_dir=self.cache_dir,
            use_cache=self.use_cache,
            rebuild_map=self.rebuild_map,
            motion_stride=self.motion_stride,
            idle_stride=self.idle_stride,
            max_gap=self.max_gap,
            top_k_loops=self.top_k_loops,
            min_loop_gap=self.min_loop_gap,
            straight_anchor_stride=self.straight_anchor_stride,
            straight_run_min_len=self.straight_run_min_len,
        )
        self.artifacts = builder.build()
        image_paths = [IMAGE_DIR / kf.image_name for kf in self.artifacts.keyframes]
        self.localizer = HybridLocalizer(
            embedder=builder.embedder,
            features=self.artifacts.features,
            wall_left=self.artifacts.wall_left,
            wall_right=self.artifacts.wall_right,
            graph=self.artifacts.graph,
            layout=self.artifacts.layout,
            image_paths=image_paths,
            history_size=4,
            retrieval_top_k=24,
            wall_retrieval_top_k=56,
            geometric_top_k=12,
            geometric_weight=0.30,
            switch_conf_threshold=0.50,
            switch_min_margin=0.015,
            overfit_mode=self.overfit_localization,
            template_weight=0.58,
            device="cuda",
            require_cuda=True,
        )
        self.planner = GraphPlanner(graph=self.artifacts.graph)
        self.current_status = (
            f"map ready: {len(self.artifacts.keyframes)} keyframes, "
            f"{self.artifacts.graph.number_of_edges()} edges"
        )
        self._resolve_goal_from_targets()

    def set_target_images(self, images):
        super().set_target_images(images)
        self.ui.show_target_images(images)
        self._resolve_goal_from_targets()

    def _resolve_goal_from_targets(self):
        if self.localizer is None or self.artifacts is None:
            return
        targets = self.get_target_images()
        if not targets:
            return
        goal, candidates, score = self.localizer.localize_targets(
            targets,
            graph=self.artifacts.graph,
            candidate_k=50,
        )
        self.goal_node = int(goal)
        self.goal_candidates = candidates
        self.goal_score = float(score)
        self.goal_degree = int(self.artifacts.graph.degree[self.goal_node]) if self.goal_node in self.artifacts.graph else 0
        self.current_status = (
            f"goal={self.goal_node} score={self.goal_score:.3f} "
            f"deg={self.goal_degree} cands={self.goal_candidates[:3]}"
        )

    def see(self, fpv):
        if fpv is None or len(fpv.shape) < 3:
            return
        self.fpv = fpv

        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Approach2: fpv")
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

        loc = self.localizer.localize(self.fpv)
        self.current_node = int(loc.node_id)
        self.current_score = float(loc.score)
        self.current_margin = float(loc.margin)
        self.current_conf_label = loc.confidence_label
        self.current_heading = loc.heading_label
        self.current_top_candidates = list(loc.top_candidates[:3])

        plan = self.planner.make_plan(self.current_node, self.goal_node)
        self.current_path = plan.path
        uncertain_localization = self.current_conf_label == "LOW" or self.current_margin < 0.01
        if plan.uncertainty_flag or uncertain_localization:
            self.current_next_hint = "UNCERTAIN"
            self.current_decision_hint = "UNCERTAIN"
            self.current_hops_to_decision = 0
        else:
            self.current_decision_hint = plan.decision_action_hint
            self.current_hops_to_decision = int(plan.hops_to_decision)
            if self.current_hops_to_decision > 0 and self.current_decision_hint not in {"FORWARD", "AT_GOAL"}:
                self.current_next_hint = f"FWD->{self.current_decision_hint} ({self.current_hops_to_decision})"
            else:
                self.current_next_hint = self.current_decision_hint
        self.current_path_cost = plan.total_cost
        hops = max(0, len(plan.path) - 1)
        base_status = (
            f"node={self.current_node} heading={self.current_heading} score={self.current_score:.3f} "
            f"margin={self.current_margin:.3f} cost={self.current_path_cost:.2f} hops={hops} "
            f"decision={self.current_decision_hint}@{self.current_hops_to_decision}"
        )
        if self.current_conf_label == "LOW":
            base_status = f"{base_status} top3={self.current_top_candidates}"
        self.current_status = base_status

        if self.mode == "auto" and len(self.auto_queue) == 0:
            self.auto_queue = self._build_auto_queue(plan.path)

    def _build_auto_queue(self, path: list[int]) -> list[Action]:
        if self.planner is None:
            return []
        hints = self.planner.action_sequence(path)
        queue: list[Action] = []
        for hint in hints[:20]:
            if hint in {"UNCERTAIN", LOOP_ACTION, "TURN_AROUND"}:
                queue.append(Action.IDLE)
                break
            if hint in ACTION_HINT_TO_FLAG:
                queue.append(ACTION_HINT_TO_FLAG[hint])
            elif hint == IDLE_ACTION:
                queue.append(Action.IDLE)
        if not queue and self.current_node == self.goal_node:
            queue.append(Action.CHECKIN)
        return queue

    def _auto_action(self) -> Action:
        self.auto_step += 1
        if self.current_conf_label == "LOW":
            return Action.IDLE
        if self.current_next_hint == "UNCERTAIN":
            return Action.IDLE
        if self.current_node is not None and self.goal_node is not None and self.current_node == self.goal_node:
            return Action.CHECKIN
        if not self.auto_queue:
            self.auto_queue = self._build_auto_queue(self.current_path)
        if self.auto_queue:
            action = self.auto_queue.pop(0)
            # After a non-idle action, advance the localizer's anchor to the next
            # expected node on the path and clear last_adjusted_score so hysteresis
            # doesn't keep it stuck at the same node, causing the robot to loop.
            if (
                action != Action.IDLE
                and self.localizer is not None
                and self.current_path
                and len(self.current_path) > 1
            ):
                self.localizer.last_node = int(self.current_path[1])
                self.localizer.last_adjusted_score = -1.0
            return action
        return Action.IDLE

    def _load_keyframe_image(self, node_id: int | None) -> np.ndarray | None:
        if self.artifacts is None or node_id is None:
            return None
        if node_id < 0 or node_id >= len(self.artifacts.keyframes):
            return None
        image_name = self.artifacts.keyframes[node_id].image_name
        return cv2.imread(str(IMAGE_DIR / image_name))

    def _path_preview(self) -> list[tuple[int, str]]:
        if self.artifacts is None or self.planner is None or len(self.current_path) < 2:
            return []
        hints = self.planner.action_sequence(self.current_path)
        preview: list[tuple[int, str]] = []
        hint_idx = 0
        for b in self.current_path[1:]:
            if hint_idx >= len(hints):
                break
            hint = hints[hint_idx]
            hint_idx += 1
            if hint in {"IDLE"}:
                continue
            preview.append((b, hint))
            if len(preview) >= 5:
                break
        if not preview and len(self.current_path) > 1:
            preview.append((self.current_path[1], "FORWARD"))
        return preview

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
        mode_tag = f"mode={self.mode}"
        status = f"{mode_tag} | {self.current_status}"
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
        cv2.imshow(self.ui.panel_title, panel)
        cv2.waitKey(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="assist", choices=["assist", "auto"])
    parser.add_argument("--rebuild-map", action="store_true")
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--motion-stride", type=int, default=8)
    parser.add_argument("--idle-stride", type=int, default=40)
    parser.add_argument("--max-gap", type=int, default=24)
    parser.add_argument("--top-k-loops", type=int, default=24)
    parser.add_argument("--min-loop-gap", type=int, default=18)
    parser.add_argument("--straight-anchor-stride", type=int, default=18)
    parser.add_argument("--straight-run-min-len", type=int, default=54)
    parser.add_argument("--no-overfit-localization", action="store_true")
    args = parser.parse_args()

    import vis_nav_game

    vis_nav_game.play(
        the_player=Approach2Player(
            mode=args.mode,
            use_cache=not args.no_cache,
            rebuild_map=args.rebuild_map,
            cache_dir=Path(args.cache_dir),
            motion_stride=args.motion_stride,
            idle_stride=args.idle_stride,
            max_gap=args.max_gap,
            top_k_loops=args.top_k_loops,
            min_loop_gap=args.min_loop_gap,
            straight_anchor_stride=args.straight_anchor_stride,
            straight_run_min_len=args.straight_run_min_len,
            overfit_localization=not args.no_overfit_localization,
        )
    )
