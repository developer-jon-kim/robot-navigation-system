from __future__ import annotations

from dataclasses import dataclass

import networkx as nx


@dataclass
class PlanResult:
    path: list[int]
    total_cost: float
    next_action_hint: str
    uncertainty_flag: bool
    decision_action_hint: str
    hops_to_decision: int
    decision_node: int | None


class GraphPlanner:
    def __init__(
        self,
        graph: nx.Graph,
        uncertainty_factor: float = 0.8,
        loop_penalty: float = 0.25,
        uncertain_threshold: float = 0.72,
        idle_lookahead: int = 16,
    ):
        self.graph = graph
        self.uncertainty_factor = uncertainty_factor
        self.loop_penalty = loop_penalty
        self.uncertain_threshold = uncertain_threshold
        self.idle_lookahead = idle_lookahead

    def _edge_cost(self, u: int, v: int, data: dict) -> float:
        base = float(data.get("distance_cost", data.get("weight", 1.0)))
        uncertainty = float(data.get("uncertainty", 0.0))
        loop_extra = self.loop_penalty if data.get("edge_type") == "loop" else 0.0
        uncertainty_component = self.uncertainty_factor * uncertainty * max(1.0, 0.25 * base)
        return base + uncertainty_component + loop_extra

    def shortest_path(self, start: int, goal: int) -> list[int]:
        if start == goal:
            return [start]
        try:
            return nx.dijkstra_path(self.graph, start, goal, weight=self._edge_cost)
        except nx.NetworkXNoPath:
            return [start]

    def path_cost(self, path: list[int]) -> float:
        if len(path) < 2:
            return 0.0
        total = 0.0
        for a, b in zip(path[:-1], path[1:]):
            total += self._edge_cost(a, b, self.graph[a][b])
        return float(total)

    def next_action(self, path: list[int]) -> tuple[str, bool]:
        if not path:
            return "UNCERTAIN", True
        if len(path) == 1:
            return "AT_GOAL", False

        considered = 0
        for a, b in zip(path[:-1], path[1:]):
            edge = self.graph[a][b]
            hint = str(edge.get("action_hint", "UNCERTAIN"))
            uncertainty = float(edge.get("uncertainty", 1.0))

            if uncertainty >= self.uncertain_threshold and hint not in {"AT_GOAL"}:
                return "UNCERTAIN", True
            if hint == "VISUAL_REJOIN":
                return "TURN_AROUND", True
            if hint != "IDLE":
                return hint, False

            considered += 1
            if considered >= self.idle_lookahead:
                break

        # If we only saw idle transitions in the near horizon, keep moving.
        return "FORWARD", False

    def action_sequence(self, path: list[int]) -> list[str]:
        if len(path) < 2:
            return ["AT_GOAL"]
        seq: list[str] = []
        idle_run = 0
        for a, b in zip(path[:-1], path[1:]):
            edge = self.graph[a][b]
            hint = str(edge.get("action_hint", "UNCERTAIN"))
            uncertainty = float(edge.get("uncertainty", 1.0))
            if uncertainty >= self.uncertain_threshold:
                seq.append("UNCERTAIN")
                continue
            if hint == "VISUAL_REJOIN":
                seq.append("TURN_AROUND")
                idle_run = 0
                continue
            if hint == "IDLE":
                idle_run += 1
                if idle_run == 1:
                    seq.append("FORWARD")
                continue
            idle_run = 0
            seq.append(hint)
        return seq

    def next_decision(self, path: list[int]) -> tuple[str, int, int | None]:
        """
        Returns (decision_hint, hops_until_decision, decision_node).
        decision_hint is the action to take at the next meaningful junction.
        """
        if not path:
            return "UNCERTAIN", 0, None
        if len(path) == 1:
            return "AT_GOAL", 0, path[0]

        for hop_idx, (a, b) in enumerate(zip(path[:-1], path[1:])):
            edge = self.graph[a][b]
            hint = str(edge.get("action_hint", "UNCERTAIN"))
            uncertainty = float(edge.get("uncertainty", 1.0))

            if uncertainty >= self.uncertain_threshold:
                return "UNCERTAIN", hop_idx, a

            degree = int(self.graph.degree[a]) if a in self.graph else 0
            is_junction = degree >= 3
            is_turn = hint in {"LEFT", "RIGHT", "BACKWARD"}
            is_rejoin = hint == "VISUAL_REJOIN"

            if is_rejoin:
                return "TURN_AROUND", hop_idx, a
            if is_turn:
                return hint, hop_idx, a
            if is_junction and hint != "IDLE":
                return hint, hop_idx, a

        return "FORWARD", max(0, len(path) - 1), path[-1]

    def make_plan(self, start: int, goal: int) -> PlanResult:
        path = self.shortest_path(start, goal)
        next_hint, uncertain = self.next_action(path)
        decision_hint, decision_hops, decision_node = self.next_decision(path)
        return PlanResult(
            path=path,
            total_cost=self.path_cost(path),
            next_action_hint=next_hint,
            uncertainty_flag=uncertain,
            decision_action_hint=decision_hint,
            hops_to_decision=decision_hops,
            decision_node=decision_node,
        )
