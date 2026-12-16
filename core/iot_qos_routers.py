import math
import random
import time
from typing import Dict, List, Optional

import networkx as nx

from core.config import MAX_HOPS, CAPABILITIES
from core.models import RouteDecision, Task
from core.utils import capable_nodes, effective_edge_weight, source_can_solve


def _alive(agents, n) -> bool:
    return not getattr(agents[n], "failed", False)


def _live_targets(agents, cap) -> List[int]:
    return [n for n in capable_nodes(agents, cap) if _alive(agents, n)]
class RPLRouter:
    name = "RPL_MRHOF"
    PARENT_SWITCH_THRESHOLD = 1.5

    def __init__(self):
        self.parent: Dict[str, Dict[int, Optional[int]]] = {}
        self.rank: Dict[str, Dict[int, float]] = {}
        self._stale = set(CAPABILITIES)
        self.control_messages_total = 0.0
        self.train_stats = {}

    def refresh_state(self):
        self._stale = set(CAPABILITIES)

    @staticmethod
    def _etx(agents, u, v) -> float:
        return 1.0 / max(1e-6, agents[u].reliability * agents[v].reliability)

    def _build(self, G, agents, cap):
        roots = _live_targets(agents, cap)
        live = [n for n in G.nodes() if _alive(agents, n)]
        self.control_messages_total += len(live)
        if not roots:
            self.rank[cap], self.parent[cap] = {}, {}
            return

        def w(u, v, d):
            if not (_alive(agents, u) and _alive(agents, v)):
                return None
            return self._etx(agents, u, v)

        rank = nx.multi_source_dijkstra_path_length(G, set(roots), weight=w)
        old = self.parent.get(cap, {})
        parent: Dict[int, Optional[int]] = {}
        for u in rank:
            if u in roots:
                parent[u] = None
                continue
            best, best_val = None, math.inf
            for n in G.neighbors(u):
                if n in rank and _alive(agents, n):
                    val = rank[n] + self._etx(agents, u, n)
                    if val < best_val:
                        best, best_val = n, val
            prev = old.get(u)

            if (prev is not None and prev != best and prev in rank
                    and _alive(agents, prev) and G.has_edge(u, prev)
                    and rank[prev] < rank[u]):
                prev_val = rank[prev] + self._etx(agents, u, prev)
                if prev_val - best_val < self.PARENT_SWITCH_THRESHOLD:
                    best = prev
            parent[u] = best
        self.rank[cap], self.parent[cap] = rank, parent

    def route(self, G, agents, task) -> RouteDecision:
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source])
        cap = task.required_capability
        if cap in self._stale or cap not in self.parent:
            self._build(G, agents, cap)
            self._stale.discard(cap)
        parent = self.parent[cap]
        path, seen, cur = [task.source], {task.source}, task.source
        for _ in range(MAX_HOPS):
            if cap in agents[cur].capabilities:
                break
            nxt = parent.get(cur)
            if nxt is None or nxt in seen:
                break
            path.append(nxt)
            seen.add(nxt)
            cur = nxt
        return RouteDecision(path=path)


class DPQRouter:
    name = "DPQ_MOQL"
    COST_SCALE = 10.0

    def __init__(self, eval_seed: int, warmup_tasks: int = 6000,
                 beta: float = 0.5, alpha: float = 0.9,
                 betas: Optional[List[float]] = None):
        self.eval_seed = eval_seed
        self.warmup_tasks = warmup_tasks
        self.beta = beta
        self.alpha = alpha
        self.B = betas if betas is not None else [round(0.1 * k, 1) for k in range(11)]
        # Q[b][(i, cap)][a]
        self.Q: Dict[float, Dict[tuple, Dict[int, float]]] = {b: {} for b in self.B}
        self.rng = random.Random(50_000 + eval_seed)
        self.train_stats = {}

    def _q(self, b, i, cap, a) -> float:
        return self.Q[b].get((i, cap), {}).get(a, 0.0)

    def _max_next(self, G, agents, b, a, cap, exclude) -> float:
        vals = [self._q(b, a, cap, n) for n in G.neighbors(a)
                if _alive(agents, n) and n not in exclude]
        return max(vals) if vals else 0.0

    def _q_interp(self, i, cap, a) -> float:
        if self.beta in self.Q:
            return self._q(self.beta, i, cap, a)
        lo = max(b for b in self.B if b <= self.beta)
        hi = min(b for b in self.B if b >= self.beta)
        rho = (hi - self.beta) / (hi - lo)
        return rho * self._q(lo, i, cap, a) + (1 - rho) * self._q(hi, i, cap, a)

    def _update(self, G, agents, cap, i, a, cost, delivered, arrived, visited):
        r_cost = -cost / self.COST_SCALE
        r_del = 1.0 if (delivered and arrived) else 0.0
        terminal = arrived or not delivered
        for b in self.B:
            R = (1.0 - b) * r_cost + b * r_del
            nxt = 0.0 if terminal else self._max_next(G, agents, b, a, cap, visited)
            row = self.Q[b].setdefault((i, cap), {})
            q = row.get(a, 0.0)
            row[a] = q + self.alpha * (R + nxt - q)

    def _candidates(self, G, agents, cur, visited):
        return [n for n in G.neighbors(cur) if n not in visited and _alive(agents, n)]

    def _greedy_path(self, G, agents, task) -> List[int]:
        cap = task.required_capability
        cur, path, visited = task.source, [task.source], {task.source}
        for _ in range(MAX_HOPS):
            if cap in agents[cur].capabilities:
                break
            cands = self._candidates(G, agents, cur, visited)
            if not cands:
                break
            nxt = max(cands, key=lambda m: (self._q_interp(cur, cap, m), -m))
            path.append(nxt)
            visited.add(nxt)
            cur = nxt
        return path

    def prepare(self, G, agents):
        from core.metrics import jitter_factor
        t0 = time.perf_counter()
        w = effective_edge_weight(agents)
        rng = random.Random(60_000 + self.eval_seed)
        nodes = [n for n in G.nodes() if _alive(agents, n)]
        served = arrived_ok = 0
        for k in range(self.warmup_tasks):
            src, cap = rng.choice(nodes), rng.choice(CAPABILITIES)
            if cap in agents[src].capabilities:
                continue
            served += 1
            cur, visited = src, {src}
            for hop in range(MAX_HOPS):
                cands = self._candidates(G, agents, cur, visited)
                if not cands:
                    break
                a = self.rng.choice(cands)
                c = w(cur, a, G[cur][a])
                cost = 50.0 if c is None else float(c) * jitter_factor(-1 - k, hop, cur, a)
                delivered = self.rng.random() < agents[a].reliability
                arrived = cap in agents[a].capabilities
                visited.add(a)
                self._update(G, agents, cap, cur, a, cost, delivered, arrived, visited)
                if not delivered or arrived:
                    arrived_ok += int(delivered and arrived)
                    break
                cur = a
        self.train_stats = {"warmup_tasks": served,
                            "warmup_delivery_rate": arrived_ok / max(1, served),
                            "q_tables": len(self.B),
                            "train_time_s": time.perf_counter() - t0}

    def route(self, G, agents, task) -> RouteDecision:
        if source_can_solve(agents, task):
            return RouteDecision(path=[task.source])
        path = self._greedy_path(G, agents, task)
        return RouteDecision(path=path, extra_overhead=float(len(path) - 1))

    def feedback(self, G, agents, task, path):
        """Online DPQ updates from the realised trajectory (ACK feedback)."""
        from core.metrics import jitter_factor
        if len(path) < 2:
            return
        w = effective_edge_weight(agents)
        cap = task.required_capability
        visited = {path[0]}
        for hop, (i, a) in enumerate(zip(path[:-1], path[1:])):
            c = w(i, a, G[i][a])
            cost = 50.0 if c is None else float(c) * jitter_factor(task.task_id, hop, i, a)
            visited.add(a)
            arrived = cap in agents[a].capabilities
            self._update(G, agents, cap, i, a, cost, True, arrived, visited)
