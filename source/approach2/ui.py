from __future__ import annotations

from pathlib import Path

import cv2
import networkx as nx
import numpy as np


class AssistUI:
    def __init__(self, map_size: tuple[int, int] = (360, 360)):
        self.map_size = map_size
        self.panel_title = "Approach2 Assistant"
        self.map_title = "Approach2 Map"

    def show_target_images(self, targets: list[np.ndarray], window_name: str = "Approach2 Targets"):
        if not targets:
            return
        top = cv2.hconcat(targets[:2])
        bot = cv2.hconcat(targets[2:])
        img = cv2.vconcat([top, bot])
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
        cv2.imshow(window_name, img)
        cv2.waitKey(1)

    def _normalize_layout(self, layout: np.ndarray) -> np.ndarray:
        width, height = self.map_size
        if layout.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        points = layout.astype(np.float32)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        span = np.maximum(maxs - mins, 1e-3)
        margin = 16
        scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
        normed = (points - mins) * scale + margin
        normed[:, 1] = height - normed[:, 1]
        return normed

    def render_map(
        self,
        graph: nx.Graph,
        layout: np.ndarray,
        current_node: int | None,
        goal_node: int | None,
        path: list[int],
    ) -> np.ndarray:
        width, height = self.map_size
        panel = np.full((height, width, 3), 246, dtype=np.uint8)
        points = self._normalize_layout(layout)
        if len(points) == 0:
            return panel

        for a, b, d in graph.edges(data=True):
            pa = tuple(np.round(points[a]).astype(int))
            pb = tuple(np.round(points[b]).astype(int))
            color = (120, 120, 120) if d.get("edge_type") == "temporal" else (185, 125, 210)
            thickness = 2 if d.get("edge_type") == "temporal" else 1
            cv2.line(panel, pa, pb, color, thickness, cv2.LINE_AA)

        if len(path) > 1:
            for a, b in zip(path[:-1], path[1:]):
                pa = tuple(np.round(points[a]).astype(int))
                pb = tuple(np.round(points[b]).astype(int))
                cv2.line(panel, pa, pb, (35, 90, 240), 3, cv2.LINE_AA)

        step = max(1, len(points) // 120)
        for idx in range(0, len(points), step):
            pt = tuple(np.round(points[idx]).astype(int))
            cv2.circle(panel, pt, 2, (0, 150, 255), -1, cv2.LINE_AA)

        if goal_node is not None and 0 <= goal_node < len(points):
            pt = tuple(np.round(points[goal_node]).astype(int))
            cv2.circle(panel, pt, 6, (50, 205, 50), -1, cv2.LINE_AA)
            cv2.putText(panel, "Goal", (pt[0] + 7, pt[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 140, 40), 1, cv2.LINE_AA)
        if current_node is not None and 0 <= current_node < len(points):
            pt = tuple(np.round(points[current_node]).astype(int))
            cv2.circle(panel, pt, 6, (35, 35, 215), -1, cv2.LINE_AA)
            cv2.putText(panel, "You", (pt[0] + 7, pt[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (35, 35, 190), 1, cv2.LINE_AA)

        cv2.putText(panel, "Reconstructed pose-graph map", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 45, 45), 1, cv2.LINE_AA)
        return panel

    def _thumb(self, img: np.ndarray | None, label: str, color: tuple[int, int, int], size: tuple[int, int], extra: str = "") -> np.ndarray:
        w, h = size
        if img is None:
            img = np.zeros((h, w, 3), dtype=np.uint8)
        tile = cv2.resize(img, (w, h))
        cv2.rectangle(tile, (0, 0), (w - 1, h - 1), color, 2)
        cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        if extra:
            cv2.putText(tile, extra, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        return tile

    def render_dashboard(
        self,
        fpv: np.ndarray,
        current_match: np.ndarray | None,
        goal_match: np.ndarray | None,
        map_panel: np.ndarray,
        next_action: str,
        confidence_label: str,
        status: str,
        hops: int,
        path_preview: list[tuple[int, str]],
    ) -> np.ndarray:
        tile_w, tile_h = 260, 195
        panel_w = tile_w * 3

        bar = np.zeros((52, panel_w, 3), dtype=np.uint8)
        if confidence_label == "HIGH":
            bar[:] = (40, 100, 25)
        elif confidence_label == "MED":
            bar[:] = (20, 75, 120)
        else:
            bar[:] = (25, 35, 110)
        cv2.putText(
            bar,
            f"Next: {next_action} | hops: {hops} | confidence: {confidence_label}",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(bar, status, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 225, 225), 1, cv2.LINE_AA)

        row1 = cv2.hconcat(
            [
                self._thumb(fpv, "Live FPV", (255, 255, 255), (tile_w, tile_h)),
                self._thumb(current_match, "Current Match", (0, 255, 0), (tile_w, tile_h)),
                self._thumb(goal_match, "Goal Match", (0, 140, 255), (tile_w, tile_h)),
            ]
        )

        map_tile = cv2.resize(map_panel, (tile_w, tile_h))
        small_w = (panel_w - tile_w) // 5
        small_h = tile_h
        preview_tiles: list[np.ndarray] = []
        for i in range(5):
            tile = np.zeros((small_h, small_w, 3), dtype=np.uint8)
            if i < len(path_preview):
                node_id, hint = path_preview[i]
                cv2.putText(tile, f"+{i+1}: node {node_id}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(tile, hint, (4, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1, cv2.LINE_AA)
            preview_tiles.append(tile)
        right = cv2.hconcat(preview_tiles)
        row2 = cv2.hconcat([map_tile, right])

        panel = cv2.vconcat([bar, row1, row2])
        return panel
