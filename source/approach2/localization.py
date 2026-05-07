from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import networkx as nx
import torch

try:
    from .mapping import VPREmbedder, extract_wall_band_features, geometric_inlier_ratio
except ImportError:
    from mapping import VPREmbedder, extract_wall_band_features, geometric_inlier_ratio

WALL_RATIO = 0.34


@dataclass
class LocalizationResult:
    node_id: int
    score: float
    margin: float
    confidence: float
    confidence_label: str
    heading_label: str
    top_candidates: list[int]


class HybridLocalizer:
    """
    Localization = global retrieval (VPR) + local temporal stabilization.
    """

    def __init__(
        self,
        embedder: VPREmbedder,
        features: np.ndarray,
        wall_left: np.ndarray,
        wall_right: np.ndarray,
        graph: nx.Graph | None = None,
        layout: np.ndarray | None = None,
        history_size: int = 6,
        retrieval_top_k: int = 18,
        wall_retrieval_top_k: int = 32,
        template_retrieval_top_k: int = 96,
        temporal_penalty: float = 0.010,
        switch_margin: float = 0.020,
        image_paths: list[Path] | None = None,
        geometric_top_k: int = 6,
        geometric_weight: float = 0.20,
        geometric_switch_threshold: float = 0.22,
        layout_penalty: float = 0.085,
        max_layout_jump: float = 2.4,
        jump_margin_override: float = 0.12,
        switch_conf_threshold: float = 0.46,
        switch_min_margin: float = 0.01,
        overfit_mode: bool = True,
        template_weight: float = 0.52,
        template_size: tuple[int, int] = (72, 40),
        device: str = "cuda",
        require_cuda: bool = True,
    ):
        if require_cuda and (not torch.cuda.is_available() or not str(device).startswith("cuda")):
            raise RuntimeError(
                "Approach2 localization is GPU-only now. CUDA GPU is required."
            )
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.embedder = embedder
        self.features = features.astype(np.float32)
        self.wall_left = wall_left.astype(np.float32)
        self.wall_right = wall_right.astype(np.float32)
        self.graph = graph
        self.layout = layout.astype(np.float32) if layout is not None else None
        self.history = deque(maxlen=history_size)  # stores (node, heading_label)
        self.retrieval_top_k = retrieval_top_k
        self.wall_retrieval_top_k = wall_retrieval_top_k
        self.template_retrieval_top_k = template_retrieval_top_k
        self.temporal_penalty = temporal_penalty
        self.switch_margin = switch_margin
        self.image_paths = image_paths or []
        self.geometric_top_k = geometric_top_k
        self.geometric_weight = geometric_weight
        self.geometric_switch_threshold = geometric_switch_threshold
        self.layout_penalty = layout_penalty
        self.max_layout_jump = max_layout_jump
        self.jump_margin_override = jump_margin_override
        self.switch_conf_threshold = switch_conf_threshold
        self.switch_min_margin = switch_min_margin
        self.overfit_mode = overfit_mode
        self.template_weight = float(np.clip(template_weight, 0.0, 0.85))
        self.template_size = template_size
        self.last_node: int | None = None
        self.last_heading: str = "FWD"
        self.last_adjusted_score: float = -1.0
        self.orb = cv2.ORB_create(700)
        self._image_cache: dict[int, np.ndarray] = {}
        self.wall_flat_fwd, self.wall_flat_rev = self._build_wall_flat_descriptors()
        (
            self.template_full_fwd,
            self.template_full_rev,
            self.template_left,
            self.template_right,
        ) = self._build_template_bank() if (self.overfit_mode and self.image_paths) else (None, None, None, None)
        self.features_t = self._to_device(self.features)
        self.wall_flat_fwd_t = self._to_device(self.wall_flat_fwd)
        self.wall_flat_rev_t = self._to_device(self.wall_flat_rev)
        self.template_full_fwd_t = self._to_device(self.template_full_fwd) if self.template_full_fwd is not None else None
        self.template_full_rev_t = self._to_device(self.template_full_rev) if self.template_full_rev is not None else None
        self.template_left_t = self._to_device(self.template_left) if self.template_left is not None else None
        self.template_right_t = self._to_device(self.template_right) if self.template_right is not None else None

    def _compute_scores(self, query_feat: np.ndarray) -> np.ndarray:
        return self._gpu_dot_vec(self.features_t, query_feat)

    def _to_device(self, x: np.ndarray | None) -> torch.Tensor | None:
        if x is None:
            return None
        arr = np.asarray(x, dtype=np.float32)
        return torch.from_numpy(arr).to(self.device, dtype=torch.float32, non_blocking=True)

    def _gpu_dot_vec(self, matrix_t: torch.Tensor, query_vec: np.ndarray) -> np.ndarray:
        q = torch.from_numpy(np.asarray(query_vec, dtype=np.float32)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        with torch.inference_mode():
            out = matrix_t @ q
        return out.detach().cpu().numpy().astype(np.float32, copy=False)

    def _gpu_dot_mat(self, matrix_t: torch.Tensor, query_mat: np.ndarray) -> np.ndarray:
        q = torch.from_numpy(np.asarray(query_mat, dtype=np.float32)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        with torch.inference_mode():
            out = matrix_t @ q
        return out.detach().cpu().numpy().astype(np.float32, copy=False)

    @staticmethod
    def _normalize_vec(x: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(x))
        if n > 0:
            x = x / n
        return x.astype(np.float32)

    @staticmethod
    def _normalize_rows(x: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return (x / denom).astype(np.float32)

    def _build_wall_flat_descriptors(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.wall_left)
        left = self.wall_left.reshape(n, -1)
        right = self.wall_right.reshape(n, -1)
        fwd = np.concatenate([left, right], axis=1)
        rev = np.concatenate([right, left], axis=1)
        return self._normalize_rows(fwd), self._normalize_rows(rev)

    def _query_wall_flat(self, live_left: np.ndarray, live_right: np.ndarray) -> np.ndarray:
        q = np.concatenate([live_left.reshape(-1), live_right.reshape(-1)], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q /= norm
        return q

    def _extract_template_vec(
        self,
        bgr_img: np.ndarray,
        y0: float,
        y1: float,
        x0: float,
        x1: float,
    ) -> np.ndarray:
        h, w = bgr_img.shape[:2]
        yy0 = max(0, min(h - 1, int(h * y0)))
        yy1 = max(yy0 + 1, min(h, int(h * y1)))
        xx0 = max(0, min(w - 1, int(w * x0)))
        xx1 = max(xx0 + 1, min(w, int(w * x1)))
        roi = bgr_img[yy0:yy1, xx0:xx1]
        small = cv2.resize(roi, self.template_size, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        l = lab[:, :, 0] / 255.0
        a = (lab[:, :, 1] - 128.0) / 128.0
        b = (lab[:, :, 2] - 128.0) / 128.0
        gx = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        feat = np.stack([a, b, mag], axis=2).reshape(-1).astype(np.float32)
        return self._normalize_vec(feat)

    def _build_template_bank(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        full_fwd: list[np.ndarray] = []
        full_rev: list[np.ndarray] = []
        left: list[np.ndarray] = []
        right: list[np.ndarray] = []

        for img_path in self.image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                img = np.zeros((180, 320, 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
            flipped = cv2.flip(img, 1)
            full_fwd.append(self._extract_template_vec(img, 0.10, 0.90, 0.0, 1.0))
            full_rev.append(self._extract_template_vec(flipped, 0.10, 0.90, 0.0, 1.0))
            left.append(self._extract_template_vec(img, 0.12, 0.90, 0.0, WALL_RATIO))
            right.append(self._extract_template_vec(img, 0.12, 0.90, 1.0 - WALL_RATIO, 1.0))

        return (
            self._normalize_rows(np.vstack(full_fwd).astype(np.float32)),
            self._normalize_rows(np.vstack(full_rev).astype(np.float32)),
            self._normalize_rows(np.vstack(left).astype(np.float32)),
            self._normalize_rows(np.vstack(right).astype(np.float32)),
        )

    def _template_scores_for_image(self, bgr_img: np.ndarray) -> np.ndarray:
        if (
            self.template_full_fwd_t is None
            or self.template_full_rev_t is None
            or self.template_left_t is None
            or self.template_right_t is None
        ):
            return np.zeros((len(self.features),), dtype=np.float32)

        q_full = self._extract_template_vec(bgr_img, 0.10, 0.90, 0.0, 1.0)
        q_left = self._extract_template_vec(bgr_img, 0.12, 0.90, 0.0, WALL_RATIO)
        q_right = self._extract_template_vec(bgr_img, 0.12, 0.90, 1.0 - WALL_RATIO, 1.0)

        sim_full = np.maximum(
            self._gpu_dot_vec(self.template_full_fwd_t, q_full),
            self._gpu_dot_vec(self.template_full_rev_t, q_full),
        )
        side_fwd = 0.5 * (
            self._gpu_dot_vec(self.template_left_t, q_left)
            + self._gpu_dot_vec(self.template_right_t, q_right)
        )
        side_rev = 0.5 * (
            self._gpu_dot_vec(self.template_left_t, q_right)
            + self._gpu_dot_vec(self.template_right_t, q_left)
        )
        sim_side = np.maximum(side_fwd, side_rev)
        return (0.45 * sim_full + 0.55 * sim_side).astype(np.float32)

    def _confidence(self, score: float, margin: float) -> tuple[float, str]:
        # Conservative confidence calibration to reduce overconfident mismatches.
        conf = float(np.clip(0.72 * max(0.0, score) + 1.8 * max(0.0, margin), 0.0, 1.0))
        if conf >= 0.82:
            return conf, "HIGH"
        if conf >= 0.56:
            return conf, "MED"
        return conf, "LOW"

    @staticmethod
    def _band_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Soft alignment between two wall-band descriptor matrices.
        a,b shape: (num_bands, dim).
        """
        sim = a @ b.T
        row_best = np.max(sim, axis=1)
        col_best = np.max(sim, axis=0)
        return float(0.5 * (row_best.mean() + col_best.mean()))

    def _wall_hypothesis_scores(
        self,
        live_left: np.ndarray,
        live_right: np.ndarray,
        idx: int,
    ) -> tuple[float, float, str]:
        db_left = self.wall_left[idx]
        db_right = self.wall_right[idx]
        fwd = 0.5 * (
            self._band_similarity(live_left, db_left)
            + self._band_similarity(live_right, db_right)
        )
        rev = 0.5 * (
            self._band_similarity(live_left, db_right)
            + self._band_similarity(live_right, db_left)
        )
        if rev > fwd:
            return float(fwd), float(rev), "REV"
        return float(fwd), float(rev), "FWD"

    def localize(self, bgr_img: np.ndarray) -> LocalizationResult:
        query = self.embedder.extract(bgr_img)
        scores = self._compute_scores(query)
        live_left, live_right = extract_wall_band_features(self.embedder, bgr_img)
        q_wall = self._query_wall_flat(live_left, live_right)
        wall_scores_fast = np.maximum(
            self._gpu_dot_vec(self.wall_flat_fwd_t, q_wall),
            self._gpu_dot_vec(self.wall_flat_rev_t, q_wall),
        )
        template_scores = self._template_scores_for_image(bgr_img)

        k_global = min(self.retrieval_top_k, len(scores))
        top_global_idx = np.argpartition(scores, -k_global)[-k_global:]
        top_global_idx = top_global_idx[np.argsort(scores[top_global_idx])[::-1]]

        k_wall = min(self.wall_retrieval_top_k, len(wall_scores_fast))
        top_wall_idx = np.argpartition(wall_scores_fast, -k_wall)[-k_wall:]
        top_wall_idx = top_wall_idx[np.argsort(wall_scores_fast[top_wall_idx])[::-1]]

        k_template = min(self.template_retrieval_top_k, len(template_scores))
        top_template_idx = np.argpartition(template_scores, -k_template)[-k_template:]
        top_template_idx = top_template_idx[np.argsort(template_scores[top_template_idx])[::-1]]

        candidate_ids = set(int(i) for i in top_global_idx.tolist())
        candidate_ids.update(int(i) for i in top_wall_idx.tolist())
        candidate_ids.update(int(i) for i in top_template_idx.tolist())

        if self.last_node is not None and self.graph is not None and self.last_node in self.graph:
            candidate_ids.add(int(self.last_node))
            for nb in self.graph.neighbors(self.last_node):
                candidate_ids.add(int(nb))

        top_candidates = sorted(
            candidate_ids,
            key=lambda idx: float(max(scores[idx], wall_scores_fast[idx], template_scores[idx])),
            reverse=True,
        )

        scored_candidates: list[tuple[float, float, int, str]] = []
        for idx in top_candidates:
            fwd, rev, heading = self._wall_hypothesis_scores(live_left, live_right, idx)
            wall_score = max(fwd, rev)
            global_score = float(scores[idx])
            template_score = float(template_scores[idx])
            if self.overfit_mode and self.template_full_fwd is not None:
                tw = self.template_weight
                remaining = 1.0 - tw
                combined = tw * template_score + remaining * (0.42 * wall_score + 0.58 * global_score)
            else:
                combined = 0.45 * global_score + 0.55 * wall_score
            # Temporal penalty: penalise candidates that are not graph-neighbours of
            # the previous node.  Using raw node-ID distance is wrong because IDs are
            # assigned by traversal order, so loop-closure partners (spatially close
            # but far apart in ID) would be unfairly penalised.
            if self.last_node is None or self.graph is None:
                temporal = 0.0
            elif idx == self.last_node:
                temporal = 0.0
            elif self.last_node in self.graph and idx in self.graph.neighbors(self.last_node):
                temporal = 0.0
            else:
                temporal = self.temporal_penalty
            heading_penalty = 0.03 if heading != self.last_heading else 0.0
            motion_penalty = 0.0
            if (
                self.last_node is not None
                and self.layout is not None
                and 0 <= idx < len(self.layout)
                and 0 <= self.last_node < len(self.layout)
            ):
                jump = float(np.linalg.norm(self.layout[idx] - self.layout[self.last_node]))
                motion_penalty = self.layout_penalty * jump
            adjusted = combined - temporal - heading_penalty - motion_penalty
            scored_candidates.append((adjusted, combined, idx, heading))
        scored_candidates.sort(reverse=True)

        # Runtime geometric verification on top candidates.
        # This is expensive, so only run it when top retrieval is ambiguous.
        raw_margin = float(scored_candidates[0][0] - scored_candidates[1][0]) if len(scored_candidates) > 1 else 1.0
        top_raw_score = float(scored_candidates[0][1]) if scored_candidates else -1.0
        needs_geom = raw_margin < 0.05 or top_raw_score < self.geometric_switch_threshold
        if self.image_paths and needs_geom:
            query_geom = cv2.resize(bgr_img, (320, 180), interpolation=cv2.INTER_AREA)
            verified: list[tuple[float, float, int, str]] = []
            for rank, (adjusted, combined, idx, heading) in enumerate(scored_candidates):
                if rank < self.geometric_top_k:
                    cand_img = self._get_image(idx)
                    geom = geometric_inlier_ratio(query_geom, cand_img, self.orb) if cand_img is not None else 0.0
                    adjusted += self.geometric_weight * geom
                    combined += self.geometric_weight * geom
                verified.append((adjusted, combined, idx, heading))
            scored_candidates = verified
            scored_candidates.sort(reverse=True)

        score_lookup = {int(idx): (float(adjusted), float(combined), str(heading)) for adjusted, combined, idx, heading in scored_candidates}
        ranked_ids = [int(idx) for _, _, idx, _ in scored_candidates]
        best_adjusted, best_combined, best_idx, best_heading = scored_candidates[0]
        second_adjusted = float(scored_candidates[1][0]) if len(scored_candidates) > 1 else 0.0
        margin = float(max(0.0, best_adjusted - second_adjusted))
        conf, conf_label = self._confidence(float(max(0.0, best_adjusted)), margin)

        # Hysteresis: only switch if meaningfully better than the previous stable state.
        chosen_idx = int(best_idx)
        chosen_heading = best_heading
        if self.last_node is not None and chosen_idx != self.last_node:
            keep_last = False
            if best_adjusted < (self.last_adjusted_score + self.switch_margin):
                keep_last = True
            if conf < self.switch_conf_threshold:
                keep_last = True
            if margin < self.switch_min_margin:
                keep_last = True
            if (
                self.layout is not None
                and 0 <= chosen_idx < len(self.layout)
                and 0 <= self.last_node < len(self.layout)
            ):
                layout_jump = float(np.linalg.norm(self.layout[chosen_idx] - self.layout[self.last_node]))
                if layout_jump > self.max_layout_jump and margin < self.jump_margin_override:
                    keep_last = True
            if keep_last:
                chosen_idx = int(self.last_node)
                chosen_heading = self.last_heading

        self.history.append((chosen_idx, chosen_heading))
        if conf >= 0.66 and margin >= 0.035:
            stable_idx = int(chosen_idx)
            stable_heading = chosen_heading
        else:
            node_votes = Counter(node for node, _ in self.history)
            stable_idx = int(node_votes.most_common(1)[0][0])
            heading_votes = Counter(h for n, h in self.history if n == stable_idx)
            stable_heading = heading_votes.most_common(1)[0][0] if heading_votes else chosen_heading

        stable_adjusted, stable_combined, _ = score_lookup.get(int(stable_idx), (float(best_adjusted), float(best_combined), stable_heading))
        best_other_adjusted = 0.0
        for idx in ranked_ids:
            if idx != stable_idx:
                best_other_adjusted = score_lookup[idx][0]
                break
        stable_margin = float(max(0.0, stable_adjusted - best_other_adjusted))
        stable_conf, stable_conf_label = self._confidence(float(max(0.0, stable_adjusted)), stable_margin)

        self.last_node = stable_idx
        self.last_heading = stable_heading
        self.last_adjusted_score = float(stable_adjusted)

        return LocalizationResult(
            node_id=int(stable_idx),
            score=float(stable_adjusted),
            margin=stable_margin,
            confidence=stable_conf,
            confidence_label=stable_conf_label,
            heading_label=stable_heading,
            top_candidates=ranked_ids[:5],
        )

    def _get_image(self, idx: int) -> np.ndarray | None:
        if idx in self._image_cache:
            return self._image_cache[idx]
        if idx < 0 or idx >= len(self.image_paths):
            return None
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            return None
        img = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        # keep a tiny cache to avoid repeated decode cost
        if len(self._image_cache) > 64:
            first_key = next(iter(self._image_cache))
            self._image_cache.pop(first_key, None)
        self._image_cache[idx] = img
        return img

    def localize_targets(
        self,
        target_images: list[np.ndarray],
        graph: Any | None = None,
        candidate_k: int = 40,
    ) -> tuple[int, list[int], float]:
        if not target_images:
            return 0, [0], 0.0
        target_subset = target_images[:4]
        feats = np.vstack([self.embedder.extract(img) for img in target_subset])
        per_view_scores = self._gpu_dot_mat(self.features_t, feats.T)
        global_scores = per_view_scores.mean(axis=1)

        # Build wall-aware target scores to reduce dead-end visual aliasing.
        wall_scores_per_view: list[np.ndarray] = []
        for img in target_subset:
            live_left, live_right = extract_wall_band_features(self.embedder, img)
            q_wall = self._query_wall_flat(live_left, live_right)
            per_node_scores = np.maximum(
                self._gpu_dot_vec(self.wall_flat_fwd_t, q_wall),
                self._gpu_dot_vec(self.wall_flat_rev_t, q_wall),
            )
            wall_scores_per_view.append(per_node_scores)
        wall_scores = np.vstack(wall_scores_per_view).T.mean(axis=1)
        template_scores_per_view = [self._template_scores_for_image(img) for img in target_subset]
        template_scores = np.vstack(template_scores_per_view).T.mean(axis=1)

        # Combined target score: wall-driven with global support.
        if self.overfit_mode and self.template_full_fwd is not None:
            base_scores = 0.40 * template_scores + 0.35 * wall_scores + 0.25 * global_scores
        else:
            base_scores = 0.55 * wall_scores + 0.45 * global_scores
        min_scores = np.minimum(per_view_scores.min(axis=1), wall_scores)

        if graph is None:
            best_idx = int(np.argmax(base_scores))
            k = min(5, len(base_scores))
            top_idx = np.argpartition(base_scores, -k)[-k:]
            top_idx = top_idx[np.argsort(base_scores[top_idx])[::-1]]
            return best_idx, [int(i) for i in top_idx], float(base_scores[best_idx])

        k = min(candidate_k, len(base_scores))
        top_idx = np.argpartition(base_scores, -k)[-k:]
        top_idx = top_idx[np.argsort(base_scores[top_idx])[::-1]]

        reranked: list[tuple[float, int]] = []
        for idx in [int(i) for i in top_idx]:
            neighbors = list(graph.neighbors(idx)) if idx in graph else []
            if neighbors:
                neighbor_scores = base_scores[np.array(neighbors, dtype=np.int32)]
                neighbor_boost = float(np.mean(np.sort(neighbor_scores)[-min(3, len(neighbor_scores)) :]))
            else:
                neighbor_boost = float(base_scores[idx])

            degree = int(graph.degree[idx]) if idx in graph else 0
            dead_end_penalty = 0.22 if degree <= 1 else 0.0
            consistency_boost = 0.06 * float(min_scores[idx])
            final_score = float(base_scores[idx] + 0.26 * neighbor_boost + consistency_boost - dead_end_penalty)
            reranked.append((final_score, idx))

        reranked.sort(reverse=True)
        best_idx = int(reranked[0][1])

        # Guardrail: avoid dead-end goal if near-equivalent non-dead-end exists.
        best_score = float(reranked[0][0])
        if best_idx in graph and graph.degree[best_idx] <= 1:
            for score, idx in reranked[1:]:
                if idx in graph and graph.degree[idx] > 1 and (best_score - float(score)) <= 0.08:
                    best_idx = int(idx)
                    break

        # Additional guardrail: avoid extreme trajectory endpoints unless they are clearly superior.
        if best_idx in graph:
            best_raw = int(graph.nodes[best_idx].get("raw_index", best_idx))
            all_raw = np.array([int(graph.nodes[i].get("raw_index", i)) for i in range(len(base_scores))], dtype=np.int32)
            lo_q = int(np.quantile(all_raw, 0.02))
            hi_q = int(np.quantile(all_raw, 0.98))
            if best_raw <= lo_q or best_raw >= hi_q:
                for score, idx in reranked[1:]:
                    cand_raw = int(graph.nodes[idx].get("raw_index", idx))
                    if (lo_q < cand_raw < hi_q) and (best_score - float(score)) <= 0.10:
                        best_idx = int(idx)
                        break

        top_candidates = [int(idx) for _, idx in reranked[:5]]
        best_final_score = float(reranked[0][0])
        return best_idx, top_candidates, best_final_score
