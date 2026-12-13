"""
reference_routers.py - reference points for analysing GloXRoute (Dec 2026).

These are NOT competing baselines. They answer "where does GloXRoute's gain
come from?" and "how close is it to the best achievable route?".

  EffectiveCostOracleRouter
      Per-task Dijkstra on exactly the effective hop cost that defines the
      effective-latency metric and the deadline reference
          w(u,v) = latency + protocol penalty + kappa * max(load_u, load_v),
      with perfect, fresh global state at the moment the task is routed, to
      the live capable agent with the lowest effective cost. It therefore
      minimises EXPECTED effective latency by construction (an upper bound on
      what any router can achieve on that metric). It is not necessarily
      optimal for deadline misses, which are judged on the jittered realised
      latency. It plans the whole path at the source, so the 20-hop limit of
      hop-by-hop routers does not apply (as for ShortestPath).
      Control traffic: fresh state for every task means one state report per
      live agent per routed task, charged as control messages.

  Coordinator-only GloXRoute is HybridXAIRouter(cost_only=True) in
  core/routers.py: same coordinator, refresh, exclusions and deadline filter,
  but the next hop is argmin of w(u,n) + d(n,c) instead of the linear scorer.
"""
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
