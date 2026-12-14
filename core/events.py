"""
events.py — bursty network dynamics and state-tracking coordinators
(review round 2, Dec 2026).

BurstyDynamics
    Time-varying agent state with three components, all replayable
    (reset() restores the initial state and re-seeds every random stream):
      * background drift: a weak Ornstein-Uhlenbeck walk of every load;
      * congestion hotspots: an agent and its neighbours jump to a high load
        for a random number of tasks, then relax back (flash crowds);
      * transient failures: an agent fails for a random number of tasks and
        then recovers (churn).
    Events arrive as Poisson processes in "task time" (one step per routed task).

SnapshotCoordinator
    A GlobalCoordinator that plans on its own VIEW of the agents (load,
    failure) instead of reading the live agents. The view is updated in one of
    two ways:
      * mode="fixed":    every `interval` tasks the coordinator polls every
                         live agent (|V| messages) and recomputes;
      * mode="adaptive": every agent pushes a report when its load has moved
                         by more than `delta` since its last report, or when it
                         fails or recovers (1 message each). The coordinator
                         recomputes when the reported change accumulated since
                         its last recomputation reaches `theta`, or at once on a
                         failure/recovery report.
    In both modes each per-capability recomputation is charged |V| messages
    for disseminating the new guidance, as in the main experiments.
"""
from types import SimpleNamespace

import networkx as nx
import numpy as np

from core.coordinator import GlobalCoordinator
from core.utils import capable_nodes, effective_edge_weight


class BurstyDynamics:
    def __init__(self, G, agents, seed, enabled=True,
                 drift_theta=0.10, drift_sigma=0.03,
                 hotspot_rate=0.010, hotspot_len=(50, 200), hotspot_load=(0.85, 1.0),
                 failure_rate=0.005, failure_len=(100, 300)):
        self.G, self.agents, self.seed, self.enabled = G, agents, seed, enabled
        self.drift_theta, self.drift_sigma = drift_theta, drift_sigma
        self.hotspot_rate, self.hotspot_len, self.hotspot_load = hotspot_rate, hotspot_len, hotspot_load
        self.failure_rate, self.failure_len = failure_rate, failure_len
        self.base_load = {n: a.load for n, a in agents.items()}
        self.base_failed = {n: bool(getattr(a, "failed", False)) for n, a in agents.items()}
        self.reset()

    def reset(self):
        for n, a in self.agents.items():
            a.load = self.base_load[n]
            a.failed = self.base_failed[n]
        self.rng = np.random.default_rng(70_000 + self.seed)
        self.hot = {}        # agent -> (remaining tasks, target load)
        self.down = {}       # agent -> remaining tasks
        self.t = 0
        self.events = []     # (t, kind, agent)

    def step(self):
        if not self.enabled:
            return
        self.t += 1
        nodes = list(self.agents)
        # new hotspot: an agent and its neighbourhood become congested
        if self.rng.random() < self.hotspot_rate:
            c = nodes[self.rng.integers(len(nodes))]
            dur = int(self.rng.integers(*self.hotspot_len))
            for n in [c, *self.G.neighbors(c)]:
                self.hot[n] = (dur, float(self.rng.uniform(*self.hotspot_load)))
            self.events.append((self.t, "hotspot", c))
        # new transient failure
        if self.rng.random() < self.failure_rate:
            live = [n for n in nodes if not self.agents[n].failed and not self.base_failed[n]]
            if live:
                n = live[self.rng.integers(len(live))]
                self.down[n] = int(self.rng.integers(*self.failure_len))
                self.agents[n].failed = True
                self.events.append((self.t, "fail", n))
        # recoveries
        for n in list(self.down):
            self.down[n] -= 1
            if self.down[n] <= 0:
                del self.down[n]
                self.agents[n].failed = self.base_failed[n]
                self.events.append((self.t, "recover", n))
        # loads: hotspot target or background mean, plus weak drift
        z = self.rng.normal(0.0, 1.0, len(nodes))
        for n, zz in zip(nodes, z):
            a = self.agents[n]
            if n in self.hot:
                rem, target = self.hot[n]
                self.hot[n] = (rem - 1, target)
                if rem - 1 <= 0:
                    del self.hot[n]
            else:
                target = self.base_load[n]
            theta = 0.5 if n in self.hot else self.drift_theta     # hotspots build up fast
            a.load = float(np.clip(a.load + theta * (target - a.load) + self.drift_sigma * zz, 0.0, 1.0))


class SnapshotCoordinator(GlobalCoordinator):
    def __init__(self, G, agents, mode="fixed", interval=10, delta=0.2, theta=1.0):
        self.mode, self.interval, self.delta, self.theta = mode, interval, delta, theta
        self.view = {n: SimpleNamespace(load=a.load, failed=bool(getattr(a, "failed", False)),
                                        protocol=a.protocol, capabilities=a.capabilities)
                     for n, a in agents.items()}
        super().__init__(G, agents)
        self.reset_counters()

    # ---- bookkeeping ------------------------------------------------- #
    def reset_counters(self):
        self.collection_msgs = 0
        self.recomputations = 0
        self.pending_change = 0.0
        self.pending_event = False
        self.tasks_seen = 0

    def full_poll(self):
        """Poll every live agent and copy its state into the view."""
        for n, a in self.agents.items():
            v = self.view[n]
            v.load, v.failed = a.load, bool(getattr(a, "failed", False))
        self.collection_msgs += sum(1 for v in self.view.values() if not v.failed)

    def recompute(self):
        self.update_guidance()
        self.recomputations += 1
        self.pending_change = 0.0
        self.pending_event = False

    def start(self):
        """Call before a router's pass: fresh view, fresh guidance, zero counters."""
        self.reset_counters()
        self.reset_lifetime_stats()
        for n, a in self.agents.items():
            v = self.view[n]
            v.load, v.failed = a.load, bool(getattr(a, "failed", False))
        self.update_guidance()

    def observe(self):
        """Call once per task, before routing it. Returns True if guidance was recomputed."""
        self.tasks_seen += 1
        if self.mode == "fixed":
            if self.tasks_seen % self.interval == 0:
                self.full_poll()
                self.recompute()
                return True
            return False
        # adaptive: agents push threshold-triggered reports
        for n, a in self.agents.items():
            v = self.view[n]
            f = bool(getattr(a, "failed", False))
            if f != v.failed:
                v.failed = f
                if not f:
                    v.load = a.load
                self.collection_msgs += 1
                self.pending_event = True
            elif not f and abs(a.load - v.load) > self.delta:
                self.pending_change += abs(a.load - v.load)
                v.load = a.load
                self.collection_msgs += 1
        if self.pending_event or self.pending_change >= self.theta:
            self.recompute()
            return True
        return False

    def messages(self):
        """Control messages so far: state collection plus guidance dissemination."""
        return self.collection_msgs + self.lifetime_dijkstra_runs * len(self.G.nodes())

    # ---- planning on the view ---------------------------------------- #
    def _run_dijkstra(self, capability):
        if capability in self._dijkstra_cache:
            return self._dijkstra_cache[capability]
        targets = [n for n in capable_nodes(self.view, capability) if not self.view[n].failed]
        if not targets:
            self._dijkstra_cache[capability] = ({}, {})
            return {}, {}
        self.lifetime_dijkstra_runs += 1
        try:
            distances, paths = nx.multi_source_dijkstra(self.G, sources=set(targets),
                                                        weight=effective_edge_weight(self.view))
        except Exception:
            distances, paths = {}, {}
        self._dijkstra_cache[capability] = (distances, paths)
        return distances, paths

    def _ensure(self, node, capability):
        key = (node, capability)
        if key in self._guidance_cache:
            self._cache_hits += 1
            self.lifetime_hits += 1
            return
        self._cache_misses += 1
        self.lifetime_misses += 1
        distances, paths = self._run_dijkstra(capability)
        if self.view[node].failed or node not in distances:
            self._guidance_cache[key], self._nexthop_cache[key] = 0.0, None
            self._distance_cache[key] = float("inf")
            return
        cost = float(distances[node])
        self._distance_cache[key] = cost
        self._guidance_cache[key] = 1.0 / (1.0 + cost)
        p = list(reversed(paths[node]))
        self._nexthop_cache[key] = p[1] if len(p) > 1 else node
