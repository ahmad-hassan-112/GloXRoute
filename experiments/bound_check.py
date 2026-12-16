#!/usr/bin/env python3
"""
experiments/bound_check.py — empirical check of the staleness bound (Proposition 1,
review round 2, Dec 2026).

Proposition 1. Let w be the true hop cost and w~ the cost on the coordinator's
map, built from loads lambda~ that differ from the true loads by at most eps
per agent: |lambda_v - lambda~_v| <= eps. Then |w - w~| <= kappa*eps per edge.
Let a task reach a provider over the path P = (u_0..u_h), chosen hop by hop as
any neighbour within a factor (1+tau) of min_n [ w(u_i,n) + d~(n) ], where d~
is the map distance. If the map's recommended next hop is unvisited at every
hop, then
    C(P) - d(s) <= (1+tau) * (h + h*) * kappa * eps  +  tau * sum_i d~(u_i),
where d(s) is the true optimum and h* the hop count of an optimal path.
(tau = 0 for coordinator-only; tau = COST_TIE_TOLERANCE for cost-first GloXRoute.)

Premise also needed: the map's set of failed agents equals the true one. The
adaptive coordinator guarantees it (a failure or recovery report triggers an
immediate rebuild); a fixed-interval coordinator does not.

Corollary (adaptive refresh). An agent reports once its load has moved more than
delta from its last report, and the map is rebuilt once the reported change since
the last rebuild reaches theta. So for every agent
    eps_v <= delta + rho_v,  rho_v = |view_v - map_v| <= accumulated report < theta,
and the coordinator KNOWS rho_v, so it can attach the certificate
    eps_cert = delta + max_v rho_v
to each decision at no message cost. A fixed-interval coordinator has no such
certificate without polling.

This script routes every task of the adaptive experiment and checks the bound
per task with (a) the measured eps and (b) the certificate eps_cert.

Usage:
  python -m experiments.bound_check --seeds 42 123 --out_dir outputs/bound_pilot
  python -m experiments.bound_check --out_dir outputs/<run>/bound
"""
import argparse
import logging
import os
import random
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import core.config as cfg
import core.utils as cu
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.metrics import set_jitter_seed
from core.routers import HybridXAIRouter
from core.events import BurstyDynamics, SnapshotCoordinator
from core.utils import capable_nodes, effective_edge_weight, source_can_solve
from experiments import extra as rx
from experiments.adaptive import ADAPTIVE

logging.getLogger().setLevel(logging.WARNING)

FIXED_CHECK = [10, 50]


class RecordingCoordinator(SnapshotCoordinator):
    """SnapshotCoordinator that remembers the loads each capability map was built from."""

    def reset_counters(self):
        super().reset_counters()
        self.map_loads = {}
        self.map_failed = {}

    def update_guidance(self):
        super().update_guidance()
        if hasattr(self, "map_loads"):
            self.map_loads.clear()
            self.map_failed.clear()

    def _run_dijkstra(self, capability):
        if capability not in self._dijkstra_cache:
            self.map_loads[capability] = {n: v.load for n, v in self.view.items()}
            self.map_failed[capability] = {n for n, v in self.view.items() if v.failed}
        return super()._run_dijkstra(capability)


def path_cost(G, agents, path):
    wf = effective_edge_weight(agents)
    return sum(wf(a, b, G[a][b]) for a, b in zip(path[:-1], path[1:]))


def run_seed(seed, kappa):
    rx.set_condition("normal")
    cfg.CONGESTION_LAMBDA = cu.CONGESTION_LAMBDA = kappa
    random.seed(seed); np.random.seed(seed)
    set_jitter_seed(seed)
    G, agents = build_ioa_network(seed=seed, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
    tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=seed, num_agents=cfg.NUM_AGENTS)
    dyn = BurstyDynamics(G, agents, seed=seed)
    tau_g = cfg.COST_TIE_TOLERANCE
    confs = [(f"fixed-{k}", dict(mode="fixed", interval=k), None) for k in FIXED_CHECK]
    confs += [(f"adaptive-{d}-{t}", dict(mode="adaptive", delta=d, theta=t), d) for d, t in ADAPTIVE]
    rows = []
    for cname, ckw, delta in confs:
        for rname, cost_only, tau in [("GloXRoute", False, tau_g), ("Ref_CoordinatorOnly", True, 0.0)]:
            dyn.reset()
            coord = RecordingCoordinator(G, agents, **ckw)
            coord.start()
            router = HybridXAIRouter(coord, router_name=rname, cost_only=cost_only, record_trace=True)
            for task in tasks:
                coord.observe()
                cap = task.required_capability
                if source_can_solve(agents, task) or getattr(agents[task.source], "failed", False):
                    dyn.step(); continue
                router.trace = []
                dec = router.route(G, agents, task)
                path = dec.path
                live = [n for n, a in agents.items() if not getattr(a, "failed", False)]
                reached = len(path) > 1 and cap in agents[path[-1]].capabilities
                # true optimum
                dist, paths = nx.single_source_dijkstra(G, task.source, weight=effective_edge_weight(agents))
                tg = [t for t in capable_nodes(agents, cap) if t in dist and not agents[t].failed]
                if not tg or not reached:
                    rows.append(dict(seed=seed, kappa=kappa, coordinator=cname, router=rname,
                                     task=task.task_id, covered=False, reason="not_reached"))
                    dyn.step(); continue
                best = min(tg, key=lambda t: dist[t])
                d_true, h_star = dist[best], len(paths[best]) - 1
                C = path_cost(G, agents, path)
                h = len(path) - 1
                ml = coord.map_loads.get(cap, {})
                eps = max(abs(agents[n].load - ml[n]) for n in live) if ml else 0.0
                rho = max(abs(coord.view[n].load - ml[n]) for n in live) if ml else 0.0
                # recommended next hop unvisited at every hop?
                cond, sum_dt = True, 0.0
                for i, u in enumerate(path[:-1]):
                    nh = coord.next_hop[u][cap]
                    sum_dt += coord.distance[u][cap]
                    if nh is None or nh in path[:i + 1]:
                        cond = False
                true_failed = {n for n, a in agents.items() if getattr(a, "failed", False)}
                topo_ok = coord.map_failed.get(cap, true_failed) == true_failed
                if not topo_ok:
                    cond = False
                gap = C - d_true

                def bound(e):
                    return (1 + tau) * (h + h_star) * kappa * e + tau * sum_dt
                r = dict(seed=seed, kappa=kappa, coordinator=cname, router=rname, task=task.task_id,
                         covered=cond, reason="" if cond else ("stale_failures" if not topo_ok else "rec_hop_visited"),
                         h=h, h_star=h_star, cost=C, opt=d_true, gap=gap, eps=eps,
                         bound_eps=bound(eps), holds_eps=gap <= bound(eps) + 1e-9)
                if delta is not None:
                    ec = min(1.0, delta + rho)
                    r.update(eps_cert=ec, bound_cert=bound(ec), holds_cert=gap <= bound(ec) + 1e-9,
                             eps_cert_ok=eps <= ec + 1e-12)
                rows.append(r)
                dyn.step()
    return pd.DataFrame(rows)


def summarise(df):
    c = df[df.covered == True]
    g = c.groupby(["kappa", "coordinator", "router"])
    s = g.agg(tasks=("gap", "size"),
              zero_gap=("gap", lambda x: float((x <= 1e-9).mean())),
              mean_gap=("gap", "mean"), max_gap=("gap", "max"),
              mean_eps=("eps", "mean"), max_eps=("eps", "max"),
              mean_bound=("bound_eps", "mean"),
              violations_eps=("holds_eps", lambda x: int((~x.astype(bool)).sum())))
    if "holds_cert" in c:
        a = c.dropna(subset=["holds_cert"]).groupby(["kappa", "coordinator", "router"])
        s = s.join(a.agg(mean_eps_cert=("eps_cert", "mean"),
                         mean_bound_cert=("bound_cert", "mean"),
                         violations_cert=("holds_cert", lambda x: int((~x.astype(bool)).sum())),
                         cert_invalid=("eps_cert_ok", lambda x: int((~x.astype(bool)).sum()))))
    cov = df.groupby(["kappa", "coordinator", "router"]).covered.mean().rename("coverage")
    stale = df.groupby(["kappa", "coordinator", "router"]).reason.apply(
        lambda x: float((x == "stale_failures").mean())).rename("stale_failure_share")
    # bound evaluated on ALL reached tasks (premise not checked), to show what breaks without it
    r = df[df.reason != "not_reached"].groupby(["kappa", "coordinator", "router"]).holds_eps.apply(
        lambda x: int((~x.astype(bool)).sum())).rename("violations_if_premise_ignored")
    return s.join(cov).join(stale).join(r).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    ap.add_argument("--kappa", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--out_dir", default="outputs/bound")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    parts = []
    for kappa in a.kappa:
        for s in a.seeds:
            t0 = time.time()
            parts.append(run_seed(s, kappa))
            print(f"kappa={kappa} seed={s} done in {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(parts)
    df.to_csv(os.path.join(a.out_dir, "bound_check_tasks.csv.gz"), index=False)
    s = summarise(df)
    s.to_csv(os.path.join(a.out_dir, "bound_check_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()