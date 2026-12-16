import networkx as nx

from core.models import RouteDecision
from core.utils import capable_nodes, effective_edge_weight, source_can_solve


class EffectiveCostOracleRouter:
    name = "Ref_EffectiveCostOracle"

    def __init__(self):
        self.control_messages_total = 0.0

    def refresh_state(self):
        pass

    def route(self, G, agents, task) -> RouteDecision:
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)
        if getattr(agents[task.source], "failed", False):
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)
        self.control_messages_total += sum(1 for a in agents.values() if not getattr(a, "failed", False))
        dist, paths = nx.single_source_dijkstra(G, task.source, weight=effective_edge_weight(agents))
        targets = [t for t in capable_nodes(agents, task.required_capability)
                   if t in dist and not getattr(agents[t], "failed", False)]
        if not targets:
            return RouteDecision(path=[task.source], explanation="", extra_overhead=0.0)
        best = min(targets, key=lambda t: dist[t])
        return RouteDecision(path=paths[best], explanation="", extra_overhead=0.0)
