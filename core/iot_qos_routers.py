"""
iot_qos_routers.py — IoT and QoS-aware routing baselines.

  RPLRouter  IETF RPL with the MRHOF objective function and the ETX metric,
             the standard routing protocol for IoT networks.
             Winter et al., RFC 6550 (2012); Gnawali & Levis, RFC 6719 (2012).

  DPQRouter  Distributed multi-objective Q-learning routing (DPQ).
             Vaishnav, Donta & Magnusson, "Dynamic and distributed routing in
             IoT networks based on multi-objective Q-learning",
             IEEE Internet of Things Journal, 2026 (arXiv:2505.00918).

Both use the same agent model, failure handling and hop cost as every other
method, and route a task to ANY live agent that holds the required capability.
"""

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


# ====================================================================== #
#  RPL / MRHOF / ETX                                                      #
# ====================================================================== #

class RPLRouter:
    """
    One DODAG per capability, rooted at every live agent that holds it
    (a grounded multi-root DODAG, equivalent to a virtual root).

    Link metric  ETX(u, v) = 1 / (r_u * r_v): the expected number of
                 transmissions when each agent forwards successfully with
                 probability r (its reliability).
    Rank         Rank(u) = min_n [Rank(n) + ETX(u, n)]  (MRHOF, RFC 6719).
    Parent       each agent keeps a preferred parent and switches only when a
                 candidate is better by PARENT_SWITCH_THRESHOLD
                 (RFC 6719 default 192/128 = 1.5 ETX), giving hysteresis.
    Forwarding   tasks follow preferred parents up to a root.

    DODAGs are rebuilt lazily after each global refresh (the same refresh
    period as GloXRoute's coordinator). Each rebuild costs one DIO message
    per live agent, charged as control traffic (control_messages_total).
    RPL is load- and protocol-unaware by design: its objective function only
    sees link reliability.
    """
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
        self.control_messages_total += len(live)            # one DIO per agent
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
            # hysteresis: keep the previous parent unless the new one is
            # better by more than the switch threshold (and the old parent is
            # still valid and closer to the root, so no loop can form)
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


# ====================================================================== #
#  DPQ: distributed multi-objective Q-learning                           #
# ====================================================================== #

class DPQRouter:
    """
    Faithful adaptation of DPQ to capability routing.

    State    (i, c): the task is at agent i and needs capability c. Any live
             agent holding c is a destination (the paper's sink j).
    Action   a one-hop live neighbour of i (unvisited, as for every router
             in this study).
    Rewards  two objectives, as in the paper:
               r_cost(i, a)    = -w(i, a) / COST_SCALE   (the paper's energy
                                 term; here the effective hop delay, which is
                                 the QoS cost in this setting)
               r_deliver(i, a) = 1 if a holds c and the hop was delivered,
                                 else 0                (the paper's PDR term)
             R_beta = (1 - beta) * r_cost + beta * r_deliver
             (Algorithm 1 convention: beta is the weight on delivery).
    Tables   one Q-table per preference beta in B = {0, 0.1, ..., 1} (the
             paper's "fine_11" grid), all initialised to 0 and all updated
             off-policy from the same transitions.
    Update   Q_b(i,c,a) <- Q_b + alpha (R_b + max_a' Q_b(a,c,a') - Q_b),
             undiscounted, alpha = 0.9 (paper), bootstrap 0 at a destination
             or after a drop.
    Explore  sequential schedule (paper): random actions during warm-up,
             greedy afterwards. During warm-up each hop is dropped with
             probability 1 - r_a (the paper's unknown loss probability).
    Policy   greedy on the interpolated Q for the operating preference
             (greedy interpolation policy, GIP; beta = 0.5 lies on the grid).
    Online   learning continues during evaluation through feedback(), which
             the runner calls outside the timed decision.
    Messages each hop's ACK piggybacks the neighbour's max-Q values, charged
             as one message per hop.
    """
    name = "DPQ_MOQL"
    COST_SCALE = 10.0           # upper bound of link latency (U(1,10))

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

    # ---- Q helpers ---------------------------------------------------- #
    def _q(self, b, i, cap, a) -> float:
        return self.Q[b].get((i, cap), {}).get(a, 0.0)

    def _max_next(self, G, agents, b, a, cap, exclude) -> float:
        vals = [self._q(b, a, cap, n) for n in G.neighbors(a)
                if _alive(agents, n) and n not in exclude]
        return max(vals) if vals else 0.0

    def _q_interp(self, i, cap, a) -> float:
        """Greedy interpolation policy (GIP): linear interpolation between
        the two neighbouring grid preferences (standard convention)."""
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

    # ---- walking ------------------------------------------------------ #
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

    # ---- warm-up (sequential exploration) ----------------------------- #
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
                a = self.rng.choice(cands)                    # pure exploration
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

    # ---- evaluation --------------------------------------------------- #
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
