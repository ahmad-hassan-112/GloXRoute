import math
from collections import OrderedDict
from typing import Dict, Optional

import networkx as nx
import numpy as np

from core.config import MAX_HOPS, LATENCY_BOUND_EPSILON, ROUTE_CACHE_MAXSIZE, PROTOCOL_PENALTY, TIE_BREAK_TOP_K, COST_TIE_TOLERANCE
from core.coordinator import GlobalCoordinator
from core.models import Agent, Task, RouteDecision
from core.utils import capable_nodes, path_latency, source_can_solve, effective_edge_weight

class RouteCache:
    def __init__(self, maxsize: int = ROUTE_CACHE_MAXSIZE):
        self.maxsize = maxsize
        self.data    = OrderedDict()
        self.hits    = 0
        self.misses  = 0

    def get(self, key):
        if key not in self.data:
            self.misses += 1
            return None
        self.data.move_to_end(key)
        self.hits += 1
        return list(self.data[key])

    def put(self, key, path):
        self.data[key] = list(path)
        self.data.move_to_end(key)
        while len(self.data) > self.maxsize:
            self.data.popitem(last=False)


class BaseRouter:
    name = "BaseRouter"

    def route(self, G: nx.Graph, agents: Dict[int, Agent], task: Task) -> RouteDecision:
        raise NotImplementedError

class ShortestPathRouter(BaseRouter):
    name = "ShortestPath"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        # One single-source Dijkstra gives the shortest effective-cost path
        # to every capable agent at once (standard implementation; the same
        # routes as one search per target, at a fraction of the time).
        weight_fn = effective_edge_weight(agents)
        _, paths = nx.single_source_dijkstra(G, task.source, weight=weight_fn)
        best_path, best_cost = [task.source], float("inf")

        for target in capable_nodes(agents, task.required_capability):
            path = paths.get(target)
            if path is None:
                continue
            cost = path_latency(G, agents, path)
            if cost < best_cost:
                best_cost, best_path = cost, path

        return RouteDecision(path=best_path, explanation="", extra_overhead=0.0)


class CentralizedRouter(BaseRouter):
    name = "Centralized"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        weight_fn = effective_edge_weight(agents)
        _, paths = nx.single_source_dijkstra(G, task.source, weight=weight_fn)
        best_path, best_score = [task.source], float("inf")

        for target in capable_nodes(agents, task.required_capability):
            path = paths.get(target)
            if path is None:
                continue
            latency         = path_latency(G, agents, path)
            load_penalty    = agents[target].load       * 5.0
            rel_bonus       = agents[target].reliability * 3.0
            res_bonus       = agents[target].resource    * 2.0
            score           = latency + load_penalty - rel_bonus - res_bonus
            if score < best_score:
                best_score, best_path = score, path

        return RouteDecision(path=best_path, explanation="", extra_overhead=float(len(G.nodes())))


class DecentralizedGreedyRouter(BaseRouter):
    name = "DecentralizedGreedy"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited = [current], {current}

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current) if n not in visited and not getattr(agents[n], 'failed', False)]
            if not candidates:
                break

            best_n, best_s = None, -float("inf")
            for n in candidates:
                cap_match = 1.0 if required in agents[n].capabilities else 0.0
                score = (
                    4.0 * cap_match
                    + 2.0 * agents[n].reliability
                    - 2.0 * agents[n].load
                    - 0.15 * G[current][n]["latency"]
                )
                if score > best_s:
                    best_s, best_n = score, n

            current = best_n
            path.append(current)
            visited.add(current)

        return RouteDecision(path=path, explanation="", extra_overhead=0.0)


class BiRouterStyleRouter(BaseRouter):
    name = "BiRouterStyle"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited = [current], {current}
        alpha = 0.6

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current) if n not in visited and not getattr(agents[n], 'failed', False)]
            if not candidates:
                break

            best_n, best_s = None, -float("inf")
            for n in candidates:
                imp = 1.0 if required in agents[n].capabilities else 0.0
                if any(required in agents[x].capabilities for x in G.neighbors(n)):
                    imp += 0.5

                gap = agents[n].reliability - agents[n].load - 0.1 * G[current][n]["latency"]
                rep   = agents[n].reliability
                score = rep * (alpha * imp + (1.0 - alpha) * gap)

                if score > best_s:
                    best_s, best_n = score, n

            current = best_n
            path.append(current)
            visited.add(current)

        return RouteDecision(path=path, explanation="", extra_overhead=0.0)


MADM_CRITERIA = [
    ("capability_match", 0.30, True),
    ("progress",         0.25, True),
    ("reliability",      0.15, True),
    ("protocol_match",   0.10, True),
    ("resource",         0.05, True),
    ("load",             0.10, False),
    ("latency",          0.05, False),
]


def _madm_local_progress(G, agents, candidate, required, visited):
    if required in agents[candidate].capabilities:
        return 1.0

    frontier = {candidate}
    seen = {candidate}
    for depth in range(1, 4):
        nxt = set()
        for u in frontier:
            for v in G.neighbors(u):
                if v in seen or getattr(agents[v], "failed", False):
                    continue
                if required in agents[v].capabilities:
                    return 1.0 / (1.0 + depth)
                seen.add(v)
                nxt.add(v)
        frontier = nxt
        if not frontier:
            break
    return 0.0


def _madm_decision_matrix(G, agents, current, required, candidates, visited):
    rows = []
    for n in candidates:
        edge = G[current][n]
        rows.append([
            1.0 if required in agents[n].capabilities else 0.0,
            _madm_local_progress(G, agents, n, required, visited),
            agents[n].reliability,
            1.0 if agents[current].protocol == agents[n].protocol else 0.0,
            agents[n].resource,
            agents[n].load,
            float(edge["latency"]),
        ])
    return np.array(rows, dtype=float)


class SAWRouter(BaseRouter):
    name = "SAW_MADM"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited = [current], {current}

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current)
                          if n not in visited and not getattr(agents[n], "failed", False)]
            if not candidates:
                break

            M = _madm_decision_matrix(G, agents, current, required, candidates, visited)

            norm = np.zeros_like(M)
            for j, (_, _, is_benefit) in enumerate(MADM_CRITERIA):
                col = M[:, j]
                lo, hi = col.min(), col.max()
                if hi - lo < 1e-12:
                    norm[:, j] = 1.0
                elif is_benefit:
                    norm[:, j] = (col - lo) / (hi - lo)
                else:
                    norm[:, j] = (hi - col) / (hi - lo)

            weights = np.array([w for _, w, _ in MADM_CRITERIA])
            scores  = norm @ weights

            best_n = candidates[int(np.argmax(scores))]
            current = best_n
            path.append(current)
            visited.add(current)

        return RouteDecision(path=path, explanation="", extra_overhead=0.0)


class TOPSISRouter(BaseRouter):
    name = "TOPSIS_MADM"

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited = [current], {current}

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current)
                          if n not in visited and not getattr(agents[n], "failed", False)]
            if not candidates:
                break

            M = _madm_decision_matrix(G, agents, current, required, candidates, visited)
            weights = np.array([w for _, w, _ in MADM_CRITERIA])
            denom = np.sqrt((M ** 2).sum(axis=0))
            denom[denom < 1e-12] = 1.0
            R = M / denom
            V = R * weights
            a_pos, a_neg = np.zeros(V.shape[1]), np.zeros(V.shape[1])
            for j, (_, _, is_benefit) in enumerate(MADM_CRITERIA):
                if is_benefit:
                    a_pos[j], a_neg[j] = V[:, j].max(), V[:, j].min()
                else:
                    a_pos[j], a_neg[j] = V[:, j].min(), V[:, j].max()

            d_pos = np.sqrt(((V - a_pos) ** 2).sum(axis=1))
            d_neg = np.sqrt(((V - a_neg) ** 2).sum(axis=1))

            denom_c = d_pos + d_neg
            denom_c[denom_c < 1e-12] = 1.0
            closeness = d_neg / denom_c

            best_n = candidates[int(np.argmax(closeness))]
            current = best_n
            path.append(current)
            visited.add(current)

        return RouteDecision(path=path, explanation="", extra_overhead=0.0)

class HybridXAIRouter(BaseRouter):
    name = "HybridXAI"

    SCORE_WEIGHTS = {
        "cap_match": 3.0, "rec_match": 2.0, "hint": 2.0, "reliability": 1.5,
        "resource": 0.5, "load": -1.5, "proto_match": 1.0,
        "dead_end": -0.5,
        "cost_advantage": 50.0,
    }

    def __init__(self, coordinator: GlobalCoordinator, router_name: str = "HybridXAI_HeuristicCoord",
                 deadline_aware: bool = True, use_global: bool = True,
                 use_capability: bool = True, use_load: bool = True,
                 use_reliability: bool = True, use_protocol: bool = True,
                 use_cost: bool = True, record_trace: bool = False,
                 cost_only: bool = False, active_features=None,
                 decision_rule: str = "cost_first"):
        self.coordinator     = coordinator
        self.decision_rule   = decision_rule
        self.name            = router_name
        self.deadline_aware  = deadline_aware
        self.use_global      = use_global
        self.use_capability  = use_capability
        self.use_load        = use_load
        self.use_reliability = use_reliability
        self.use_protocol    = use_protocol
        self.record_trace    = record_trace
        if not use_cost:
            self.SCORE_WEIGHTS = dict(self.SCORE_WEIGHTS, cost_advantage=0.0)
        self.cost_only = cost_only
        if active_features is not None:
            self.SCORE_WEIGHTS = {f: (w if f in active_features else 0.0)
                                  for f, w in self.SCORE_WEIGHTS.items()}
        self.trace: list     = []
        self.route_cache     = RouteCache(maxsize=ROUTE_CACHE_MAXSIZE)

    def tie_score(self, r) -> float:
        return sum(w * r[f] for f, w in self.SCORE_WEIGHTS.items())

    def _fallback_hop(self, G, agents, current, required, visited):
        """No scored candidate: follow the coordinator, else local Dijkstra."""
        if self.use_global:
            rec = self.coordinator.next_hop[current][required]
            if rec is not None and rec not in visited:
                return rec, "fallback=coordinator_next_hop"
        best_path, best_cost = None, float("inf")
        weight_fn = effective_edge_weight(agents)
        for target in capable_nodes(agents, required):
            try:
                path = nx.shortest_path(G, current, target, weight=weight_fn)
                if len(path) <= 1 or path[1] in visited:
                    continue
                cost = path_latency(G, agents, path)
                if cost < best_cost:
                    best_cost, best_path = cost, path
            except nx.NetworkXNoPath:
                continue
        if best_path:
            return best_path[1], "fallback=dijkstra"
        return None, "fallback=none"

    def route(self, G, agents, task) -> RouteDecision:
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        cache_key = (
            int(task.source), str(required),
            int(getattr(self.coordinator, "state_version", 0)),
            round(float(task.deadline), 3) if self.deadline_aware else None,
        )
        if not self.record_trace:
            cached = self.route_cache.get(cache_key)
            if cached is not None:
                return RouteDecision(path=cached,
                                     explanation="Cached GloXRoute route reused.",
                                     extra_overhead=0.0)

        path, visited = [current], {current}
        explanations  = []
        weight_fn     = effective_edge_weight(agents)
        d0 = self.coordinator.distance[current][required] if self.use_global else float("inf")
        use_budget = self.deadline_aware and self.use_global and not math.isinf(d0)
        budget = float(task.deadline) * d0 if use_budget else float("inf")
        spent  = 0.0

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current)
                          if n not in visited and not getattr(agents[n], "failed", False)]
            if not candidates:
                break

            rec_next  = self.coordinator.next_hop[current][required] if self.use_global else None
            coord_ctx = self.coordinator.explain_guidance(current, required) if self.use_global else "global=off"

            rows = []
            for n in candidates:
                step_cost = weight_fn(current, n, G[current][n])
                if step_cost is None:
                    continue
                dist_val = self.coordinator.distance[n][required] if self.use_global else float("inf")
                if math.isinf(dist_val):
                    if self.use_global:
                        continue
                    remaining, dist_norm = 5.0, 0.5
                else:
                    remaining, dist_norm = dist_val, min(dist_val / 20.0, 1.0)

                cap = 1.0 if required in agents[n].capabilities else 0.0
                onward = sum(1 for nn in G.neighbors(n) if nn not in visited and nn != current)
                r = {
                    "node":        n,
                    "step_cost":   step_cost,
                    "remaining":   remaining,
                    "total_cost":  step_cost + remaining,
                    "dist_norm":   dist_norm,
                    "latency":     G[current][n]["latency"],
                    "cap_match":   cap if self.use_capability else 0.0,
                    "rec_match":   (1.0 if n == rec_next else 0.0) if self.use_global else 0.0,
                    "hint":        self.coordinator.guidance[n][required] if self.use_global else 0.0,
                    "reliability": agents[n].reliability if self.use_reliability else 0.5,
                    "resource":    agents[n].resource,
                    "load":        agents[n].load if self.use_load else 0.0,
                    "proto_match": (1.0 if agents[current].protocol == agents[n].protocol else 0.0)
                                   if self.use_protocol else 0.0,
                    "dead_end":    1.0 if onward == 0 and cap == 0.0 else 0.0,
                }
                rows.append(r)

            if rows:
                best_total = min(r["total_cost"] for r in rows)
                for r in rows:
                    r["cost_advantage"] = (best_total - r["total_cost"]) / max(best_total, 1e-9)
                    r["tie_score"] = self.tie_score(r)

            feasible, w = [], None
            if not rows:
                best_n, reason = self._fallback_hop(G, agents, current, required, visited)
                if best_n is None:
                    break
                expl = f"from={current}->to={best_n}; {reason}; coordinator_context=({coord_ctx})"
            else:
                if use_budget:
                    for r in rows:
                        r["budget_left"] = budget - spent - r["total_cost"]
                    feasible = [r for r in rows if r["budget_left"] >= -1e-9]
                    if not feasible:           # budget already broken: cheapest way out
                        feasible = [min(rows, key=lambda r: r["total_cost"])]
                else:
                    best_total = min(r["total_cost"] for r in rows)
                    bound      = best_total * (1.0 + LATENCY_BOUND_EPSILON)
                    feasible   = [r for r in rows if r["total_cost"] <= bound]
                    if len(feasible) < TIE_BREAK_TOP_K:
                        feasible = sorted(rows, key=lambda r: r["total_cost"])[:TIE_BREAK_TOP_K]

                tied = feasible
                if self.cost_only:
                    w = min(feasible, key=lambda r: r["total_cost"])
                elif self.decision_rule == "cost_first":
                    best_f = min(r["total_cost"] for r in feasible)
                    tied = [r for r in feasible if r["total_cost"] <= best_f * (1.0 + COST_TIE_TOLERANCE) + 1e-12]
                    w = max(tied, key=lambda r: r["tie_score"])
                else:
                    w = max(feasible, key=lambda r: r["tie_score"])
                best_n = w["node"]
                expl = (
                    f"from={current}->to={best_n}; "
                    f"coordinator_context=({coord_ctx}); "
                    + "; ".join(f"{f}={w[f]:.5f}" for f in self.SCORE_WEIGHTS)
                    + f"; tie_score={w['tie_score']:.5f}"
                    + f"; feasible_candidates={len(feasible)}/{len(rows)}"
                    + (f"; cost_tied_candidates={len(tied)}" if self.decision_rule == "cost_first" and not self.cost_only else "")
                    + (f"; deadline_budget_left={w['budget_left']:.3f}" if use_budget else "")
                )

            if self.record_trace:
                self.trace.append({
                    "task_id": task.task_id, "current": current, "chosen": best_n,
                    "rows": rows, "feasible": [r["node"] for r in feasible],
                    "explanation": expl,
                    "current_load": agents[current].load,
                    "use_budget": bool(use_budget and rows),
                    "budget": budget, "spent": spent,
                    "decision_rule": "cost_only" if self.cost_only else self.decision_rule,
                })

            c_step = weight_fn(current, best_n, G[current][best_n])
            spent += float(c_step) if c_step is not None else float("inf")
            current = best_n
            path.append(current)
            visited.add(current)
            explanations.append(expl)

        if path and required in agents[path[-1]].capabilities and not self.record_trace:
            self.route_cache.put(cache_key, path)

        return RouteDecision(path=path, explanation=" | ".join(explanations), extra_overhead=0.1)
class LearnedHybridXAIRouter(BaseRouter):
    """Ablation: learned scoring weights via logistic regression."""
    name = "LearnedHybridXAI"

    def __init__(self, coordinator: GlobalCoordinator, learner):
        from learning import FeatureExtractor
        self.coordinator = coordinator
        self.learner     = learner
        self.extractor   = FeatureExtractor()

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited, explanations = [current], {current}, []

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current) if n not in visited and not getattr(agents[n], 'failed', False)]
            if not candidates:
                break

            best_n, best_s, best_expl = None, -float("inf"), ""
            for n in candidates:
                feats  = self.extractor.extract(G, agents, self.coordinator, current, n, required)
                score  = self.learner.predict_score(feats)
                reason = self.learner.explain(feats)
                if score > best_s:
                    best_s, best_n = score, n
                    best_expl = f"from={current}->to={n}; learned_score={score:.3f}; {reason}"

            current = best_n
            path.append(current)
            visited.add(current)
            explanations.append(best_expl)

        return RouteDecision(path=path, explanation=" | ".join(explanations), extra_overhead=0.1)
class NeuralHybridXAIRouter(BaseRouter):
    """Ablation: neural network scoring. Requires torch."""
    name = "NeuralHybridXAI"

    def __init__(self, coordinator: GlobalCoordinator, learner):
        try:
            from nn_learning import NNFeatureExtractor
            self.extractor = NNFeatureExtractor()
        except ImportError:
            self.extractor = None
        self.coordinator = coordinator
        self.learner     = learner

    def route(self, G, agents, task):
        if self.extractor is None:
            return RouteDecision(path=[task.source], explanation="torch not available")
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited, explanations = [current], {current}, []

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current) if n not in visited and not getattr(agents[n], 'failed', False)]
            if not candidates:
                break

            best_n, best_s, best_expl = None, -float("inf"), ""
            for n in candidates:
                feats  = self.extractor.extract(G=G, agents=agents, coordinator=self.coordinator,
                                                current_node=current, candidate_node=n,
                                                required_capability=required)
                score  = self.learner.predict_score(feats)
                reason = self.learner.explain(feats)
                if score > best_s:
                    best_s, best_n = score, n
                    best_expl = f"from={current}->to={n}; nn_score={score:.3f}; {reason}"

            current = best_n
            path.append(current)
            visited.add(current)
            explanations.append(best_expl)

        return RouteDecision(path=path, explanation=" | ".join(explanations), extra_overhead=0.1)


class GNNHybridXAIRouter(BaseRouter):
    """Ablation: GNN scoring. Requires torch."""
    name = "GNNHybridXAI"

    def __init__(self, coordinator: GlobalCoordinator, learner):
        self.coordinator = coordinator
        self.learner     = learner

    def route(self, G, agents, task):
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)

        current, required = task.source, task.required_capability
        path, visited, explanations = [current], {current}, []

        for _ in range(MAX_HOPS):
            if required in agents[current].capabilities:
                break
            candidates = [n for n in G.neighbors(current) if n not in visited and not getattr(agents[n], 'failed', False)]
            if not candidates:
                break

            best_n, best_s, best_expl = None, -float("inf"), ""
            for n in candidates:
                try:
                    score  = self.learner.predict_score(current, n, required)
                    reason = self.learner.explain(current, n, required)
                except Exception:
                    score, reason = 0.0, "gnn_error"
                if score > best_s:
                    best_s, best_n = score, n
                    best_expl = f"from={current}->to={n}; gnn_score={score:.3f}; {reason}"

            if best_n is None:
                break
            current = best_n
            path.append(current)
            visited.add(current)
            explanations.append(best_expl)

        return RouteDecision(path=path, explanation=" | ".join(explanations), extra_overhead=0.1)