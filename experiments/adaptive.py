#!/usr/bin/env python3
"""
experiments/adaptive.py — review round 2 (Dec 2026):
event-triggered (adaptive) coordinator refresh under bursty dynamics.

Scenario: main PLC topology (200 agents), normal load as the starting state,
then BurstyDynamics (core/events.py): weak load drift, congestion hotspots
(an agent and its neighbours jump to load 0.85-1.0 for 50-200 tasks) and
transient agent failures (100-300 tasks). Every coordinator configuration and
router is replayed on the same event trajectory.

Coordinators (core/events.SnapshotCoordinator) plan on their own view of the
agents. "fixed-k": poll all agents every k tasks. "adaptive-d-t": agents push a
report when their load moved by more than d since their last report, or when they
fail/recover; the coordinator recomputes when the reported change reaches t or at
once on a failure/recovery. Control messages = state collection + |V| per
recomputed capability map (guidance dissemination), as in the main experiments.
The effective-cost oracle reads the true state for every task (|V| live agents
charged per task).

Usage:
  python -m experiments.adaptive --seeds 42 43 --kappa 5 --out_dir outputs/adaptive_pilot
  python -m experiments.adaptive --out_dir outputs/<run>/adaptive        # 20 seeds, kappa 1 and 5
"""
import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import core.config as cfg
import core.utils as cu
import core.network_builder as nb
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.metrics import evaluate_route, set_jitter_seed
from core.routers import HybridXAIRouter
from core.reference_routers import EffectiveCostOracleRouter
from core.events import BurstyDynamics, SnapshotCoordinator
from core.stats_utils import exact_wilcoxon
from experiments import extra as rx

logging.getLogger().setLevel(logging.WARNING)

FIXED = [1, 5, 10, 20, 50, 100]
ADAPTIVE = [(0.2, 1.0), (0.2, 2.0), (0.3, 1.0), (0.3, 2.0), (0.3, 4.0), (0.4, 2.0), (0.4, 4.0), (0.5, 4.0)]


def configs():
    out = []
    for k in FIXED:
        out.append(("GloXRoute", f"fixed-{k}", dict(mode="fixed", interval=k)))
        out.append(("Ref_CoordinatorOnly", f"fixed-{k}", dict(mode="fixed", interval=k)))
    for d, t in ADAPTIVE:
        out.append(("GloXRoute", f"adaptive-{d}-{t}", dict(mode="adaptive", delta=d, theta=t)))
        out.append(("Ref_CoordinatorOnly", f"adaptive-{d}-{t}", dict(mode="adaptive", delta=d, theta=t)))
    out.append(("Ref_EffectiveCostOracle", "oracle", None))
    return out


def make_router(name, coord):
    if name == "GloXRoute":
        return HybridXAIRouter(coord, router_name="GloXRoute")
    if name == "Ref_CoordinatorOnly":
        return HybridXAIRouter(coord, router_name="Ref_CoordinatorOnly", cost_only=True)
    return EffectiveCostOracleRouter()


def run_seed(seed, kappa):
    rx.set_condition("normal")
    cfg.CONGESTION_LAMBDA = cu.CONGESTION_LAMBDA = kappa
    random.seed(seed); np.random.seed(seed)
    set_jitter_seed(seed)
    G, agents = build_ioa_network(seed=seed, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
    tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=seed, num_agents=cfg.NUM_AGENTS)
    dyn = BurstyDynamics(G, agents, seed=seed)
    rows = []
    for rname, cname, ckw in configs():
        dyn.reset()
        coord = SnapshotCoordinator(G, agents, **(ckw or dict(mode="fixed", interval=10)))
        coord.start()
        router = make_router(rname, coord)
        start = len(rows)
        for task in tasks:
            if ckw is not None:
                coord.observe()
            t0 = time.perf_counter()
            dec = router.route(G, agents, task)
            dt = time.perf_counter() - t0
            r = evaluate_route(G=G, agents=agents, task=task, method_name=rname, path=dec.path,
                               extra_overhead=dec.extra_overhead, explanation=None, decision_time=dt)
            rows.append(r)
            dyn.step()
        msgs = coord.messages() if ckw is not None else 0.0
        msgs += float(getattr(router, "control_messages_total", 0.0))
        for r in rows[start:]:
            r["communication_overhead"] += msgs / len(tasks)
            r["method"] = f"{rname}|{cname}"
        if ckw is not None:
            rec = coord.recomputations
        else:
            rec = len(tasks)
        for r in rows[start:]:
            r["recomputations"] = rec
    df = pd.DataFrame(rows)
    out = rx.summarise(df, seed)
    rec = df.groupby("method").recomputations.first()
    out["recomputations"] = out.method.map(rec)
    out[["router", "coordinator"]] = out.method.str.split("|", expand=True)
    out["kappa"] = kappa
    out["events"] = len(dyn.events)
    return out


def paired(all_df):
    rows = []
    for (kappa,), g in all_df.groupby(["kappa"]):
        o = g[g.method == "Ref_EffectiveCostOracle|oracle"].set_index("seed")
        for m, x in g.groupby("method"):
            x = x.set_index("seed").reindex(o.index)
            for met in ["deadline_miss_rate", "avg_effective_latency"]:
                d = (x[met] - o[met]).dropna().to_numpy()
                rows.append(dict(kappa=kappa, method=m, metric=met, n=len(d), mean_diff_vs_oracle=d.mean(),
                                 p_exact=exact_wilcoxon(d) if len(d) else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    ap.add_argument("--kappa", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--out_dir", default="outputs/adaptive")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    allr = []
    for kappa in a.kappa:
        for s in a.seeds:
            t0 = time.time()
            allr.append(run_seed(s, kappa))
            pd.concat(allr).to_csv(os.path.join(a.out_dir, "adaptive_all.csv"), index=False)
            print(f"kappa={kappa} seed={s} done in {time.time() - t0:.0f}s", flush=True)
    all_df = pd.concat(allr)
    mean = all_df.groupby(["kappa", "router", "coordinator"]).mean(numeric_only=True).reset_index()
    mean.to_csv(os.path.join(a.out_dir, "adaptive_mean.csv"), index=False)
    paired(all_df).to_csv(os.path.join(a.out_dir, "adaptive_paired_vs_oracle.csv"), index=False)
    print(mean[["kappa", "router", "coordinator", "deadline_miss_rate", "avg_effective_latency",
                "avg_overhead", "recomputations"]].to_string(index=False))


if __name__ == "__main__":
    main()
