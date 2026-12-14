"""
run_extra_experiments.py - analysis experiments added in December 2026
(review round: "where does the gain come from?", refresh interval, deadlines).

All experiments use the main scenario (power-law cluster, cfg.TOPOLOGY,
cfg.NUM_AGENTS agents), the same seeds, graphs, tasks, jitter and metric code
as the main experiment. Every variant of one seed is replayed on the same
graph, tasks and (if enabled) load trajectory, so comparisons are paired.

  reference  GloXRoute vs the effective-cost oracle, coordinator-only GloXRoute,
             grouped ablations and ShortestPath; conditions normal, congestion,
             failure.                         -> <out>/reference/
  refresh    coordinator refresh interval in {1,5,10,20,50,100} routing
             decisions, for GloXRoute and coordinator-only, with static loads
             and with time-varying loads (core/dynamics.py, DYNAMIC_LOADS).
             With static loads a refresh cannot change any route, only the
             control traffic; the dynamic runs show the freshness trade-off.
                                               -> <out>/refresh/
  deadline   every task gets the same deadline factor in
             {1.05,1.10,1.20,1.40,1.80}; GloXRoute with and without the
             deadline-budget filter, coordinator-only, oracle, ShortestPath;
             normal and congestion.            -> <out>/deadline/

Usage (from the repository root):
  python run_extra_experiments.py reference
  python run_extra_experiments.py refresh
  python run_extra_experiments.py deadline
  python run_extra_experiments.py all            # all three
  options: --seeds 42 43   --out_dir DIR   (default: cfg.OUTPUT_DIR)
Quick test: GLOXROUTE_NSEEDS=1 python run_extra_experiments.py all
"""
import argparse, logging, os, random, time

import numpy as np
import pandas as pd

import core.config as cfg
import core.network_builder as nb
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator
from core.metrics import evaluate_route, set_jitter_seed
from core.routers import HybridXAIRouter, ShortestPathRouter
from core.reference_routers import EffectiveCostOracleRouter
from core.dynamics import LoadDynamics
from core.stats_utils import exact_wilcoxon
from scipy.stats import t as student_t

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("extra")

CONDITIONS = {"normal": (False, 0.0), "congestion": (True, 0.0), "failure": (False, 0.10)}

# Grouped ablation: which scorer terms keep their weights (all others -> 0).
GUIDANCE = {"cost_advantage", "rec_match", "hint"}
GROUPS = {
    "Grp_Guidance":             GUIDANCE,
    "Grp_Guidance+Cap":         GUIDANCE | {"cap_match"},
    "Grp_Guidance+Cap+Load":    GUIDANCE | {"cap_match", "load"},
    "Grp_Guidance+Cap+Rel":     GUIDANCE | {"cap_match", "reliability"},
    "Grp_Guidance+Cap+Proto":   GUIDANCE | {"cap_match", "proto_match"},
}


def set_condition(name: str):
    """network_builder copies these settings at import, so set both modules."""
    congestion, failure = CONDITIONS[name]
    for m in (cfg, nb):
        m.CONGESTION_SCENARIO = congestion
        m.FAILURE_RATE = failure


# --------------------------------------------------------------------- #
#  One seed, a list of router factories                                  #
# --------------------------------------------------------------------- #
def run_seed(seed, factories, refresh=None, dynamic=False, deadline_factor=None):
    refresh = refresh or cfg.COORDINATOR_UPDATE_INTERVAL
    random.seed(seed); np.random.seed(seed)
    set_jitter_seed(seed)
    G, agents = build_ioa_network(seed=seed, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
    tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=seed, num_agents=cfg.NUM_AGENTS)
    if deadline_factor is not None:
        for t in tasks:
            t.deadline = float(deadline_factor)
    coord = GlobalCoordinator(G, agents)
    dyn = LoadDynamics(agents, seed=seed, enabled=dynamic)

    rows = []
    for make in factories:
        router = make(coord)
        dyn.reset()
        coord.update_guidance()
        coord.reset_lifetime_stats()
        if hasattr(router, "refresh_state"):
            router.refresh_state()
        start = len(rows)
        for k, task in enumerate(tasks, start=1):
            if k % refresh == 0:
                coord.update_guidance()
                if hasattr(router, "refresh_state"):
                    router.refresh_state()
            t0 = time.perf_counter()
            dec = router.route(G, agents, task)
            dt = time.perf_counter() - t0
            rows.append(evaluate_route(G=G, agents=agents, task=task, method_name=router.name,
                                       path=dec.path, extra_overhead=dec.extra_overhead,
                                       explanation=dec.explanation or None, decision_time=dt))
            dyn.step()
        # control traffic, charged exactly as in the main experiment
        per_task = 0.0
        if isinstance(router, HybridXAIRouter):
            per_task += coord.overhead_stats()["lifetime_dijkstra_runs"] * len(G.nodes()) / max(1, len(tasks))
        per_task += float(getattr(router, "control_messages_total", 0.0)) / max(1, len(tasks))
        for r in rows[start:]:
            r["communication_overhead"] += per_task
    return summarise(pd.DataFrame(rows), seed)


def summarise(df, seed):
    d = df[~df["source_capable"]].copy()                 # routing tasks only
    lat = ["latency", "effective_latency", "path_stretch"]
    d[lat] = d[lat].astype(float)
    d.loc[~d["success"].astype(bool), lat] = np.nan      # latency over delivered tasks
    d["protocol_crossings"] = d["protocol_mismatch_rate"] * d["hops"]
    g = d.groupby("method").agg(
        success_rate=("success", "mean"),
        deadline_miss_rate=("deadline_miss", "mean"),
        avg_effective_latency=("effective_latency", lambda x: x.replace([np.inf, -np.inf], np.nan).mean()),
        avg_latency=("latency", "mean"),
        avg_path_stretch=("path_stretch", lambda x: x.dropna().mean()),
        avg_hops=("hops", "mean"),
        protocol_mismatch_rate=("protocol_mismatch_rate", "mean"),
        protocol_crossings_per_task=("protocol_crossings", "mean"),
        avg_overhead=("communication_overhead", "mean"),
        avg_decision_time_ms=("decision_time_ms", "mean"),
    ).reset_index()
    # composite routing score, same formula as the main experiment (4:4:4:3:2)
    g["routing_score"] = (0.20 / (1 + g.avg_effective_latency) + 0.20 * (1 - g.deadline_miss_rate)
                          + 0.20 * (1 - g.protocol_mismatch_rate) + 0.15 / (1 + g.avg_hops)
                          + 0.10 / (1 + g.avg_path_stretch)) / 0.85
    g["seed"] = seed
    return g


def paired_vs(all_df, ref, keys, metrics=("deadline_miss_rate", "avg_effective_latency", "routing_score")):
    """Paired differences (method - ref) per group, with exact Wilcoxon p (two-sided)."""
    out = []
    for key, grp in all_df.groupby(keys):
        r = grp[grp.method == ref].set_index("seed")
        for m, x in grp.groupby("method"):
            if m == ref:
                continue
            x = x.set_index("seed").reindex(r.index)
            for met in metrics:
                dlt = x[met] - r[met]
                sc = 100.0 if met.endswith("_rate") else 1.0
                n = len(dlt.dropna())
                half = student_t.ppf(0.975, n - 1) if n > 1 else np.nan
                out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                                method=m, reference=ref, metric=met,
                                mean_diff=dlt.mean() * sc,
                                ci95=half * dlt.std(ddof=1) / np.sqrt(max(n, 1)) * sc if n > 1 else np.nan,
                                method_better_seeds=int((dlt < 0).sum() if met != "routing_score" else (dlt > 0).sum()),
                                p_exact_two_sided=exact_wilcoxon(dlt.dropna().values),
                                n_seeds=n))
    return pd.DataFrame(out)


def _save(df, out, name, keys, ref):
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"{name}_all.csv"), index=False)
    mean = df.groupby(keys + ["method"]).mean(numeric_only=True).drop(columns="seed")
    mean.to_csv(os.path.join(out, f"{name}_mean.csv"))
    pv = paired_vs(df, ref, keys)
    pv.to_csv(os.path.join(out, f"{name}_paired_vs_{ref}.csv"), index=False)
    cols = ["success_rate", "deadline_miss_rate", "avg_effective_latency", "avg_path_stretch",
            "protocol_crossings_per_task", "avg_overhead", "routing_score"]
    logger.info("\n%s (means)\n%s", name, mean[cols].round(4).to_string())
    return mean, pv


# --------------------------------------------------------------------- #
#  Experiments                                                           #
# --------------------------------------------------------------------- #
def exp_reference(seeds, out):
    factories = [
        lambda c: HybridXAIRouter(c, router_name="GloXRoute"),
        lambda c: HybridXAIRouter(c, router_name="Ref_CoordinatorOnly", cost_only=True),
        lambda c: EffectiveCostOracleRouter(),
        lambda c: ShortestPathRouter(),
        # the earlier score-maximising decision rule, kept as a reference
        lambda c: HybridXAIRouter(c, router_name="GloXRoute_ScoreRule", decision_rule="score"),
    ] + [
        # grouped scorer ablation, evaluated under the score-maximising rule, where
        # the scorer terms decide every choice
        (lambda feats, nm: (lambda c: HybridXAIRouter(c, router_name=nm, active_features=feats,
                                                      decision_rule="score")))(f, n)
        for n, f in GROUPS.items()
    ]
    res = []
    for cond in CONDITIONS:
        set_condition(cond)
        for s in seeds:
            logger.info("reference | %s | seed %d", cond, s)
            r = run_seed(s, factories)
            r["condition"] = cond
            res.append(r)
    set_condition("normal")
    return _save(pd.concat(res, ignore_index=True), os.path.join(out, "reference"),
                 "reference", ["condition"], "GloXRoute")


def exp_refresh(seeds, out, intervals=(1, 5, 10, 20, 50, 100)):
    factories = [lambda c: HybridXAIRouter(c, router_name="GloXRoute"),
                 lambda c: HybridXAIRouter(c, router_name="Ref_CoordinatorOnly", cost_only=True)]
    oracle = [lambda c: EffectiveCostOracleRouter()]
    res = []
    set_condition("normal")
    for dynamic in (False, True):
        for s in seeds:
            # the oracle uses fresh state for every task, so it does not depend on the interval
            o = run_seed(s, oracle, dynamic=dynamic)
            o["refresh_interval"], o["loads"] = 0, "dynamic" if dynamic else "static"
            res.append(o)
            for iv in intervals:
                logger.info("refresh | %s loads | interval %d | seed %d",
                            "dynamic" if dynamic else "static", iv, s)
                r = run_seed(s, factories, refresh=iv, dynamic=dynamic)
                r["refresh_interval"], r["loads"] = iv, "dynamic" if dynamic else "static"
                res.append(r)
    df = pd.concat(res, ignore_index=True)
    os.makedirs(os.path.join(out, "refresh"), exist_ok=True)
    df.to_csv(os.path.join(out, "refresh", "refresh_all.csv"), index=False)
    mean = df.groupby(["loads", "refresh_interval", "method"]).mean(numeric_only=True).drop(columns="seed")
    mean.to_csv(os.path.join(out, "refresh", "refresh_mean.csv"))
    logger.info("\nrefresh (means)\n%s", mean[["deadline_miss_rate", "avg_effective_latency",
                                              "avg_overhead", "avg_decision_time_ms"]].round(4).to_string())
    return mean


def exp_deadline(seeds, out, factors=(1.05, 1.10, 1.20, 1.40, 1.80)):
    factories = [
        lambda c: HybridXAIRouter(c, router_name="GloXRoute"),
        lambda c: HybridXAIRouter(c, router_name="GloXRoute_NoDeadlineFilter", deadline_aware=False),
        lambda c: HybridXAIRouter(c, router_name="Ref_CoordinatorOnly", cost_only=True),
        lambda c: EffectiveCostOracleRouter(),
        lambda c: ShortestPathRouter(),
    ]
    res = []
    for cond in ("normal", "congestion"):
        set_condition(cond)
        for f in factors:
            for s in seeds:
                logger.info("deadline | %s | factor %.2f | seed %d", cond, f, s)
                r = run_seed(s, factories, deadline_factor=f)
                r["condition"], r["deadline_factor"] = cond, f
                res.append(r)
    set_condition("normal")
    return _save(pd.concat(res, ignore_index=True), os.path.join(out, "deadline"),
                 "deadline", ["condition", "deadline_factor"], "GloXRoute")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["reference", "refresh", "deadline", "all"])
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    seeds = a.seeds or cfg.SEEDS
    out = a.out_dir or os.path.join(cfg.OUTPUT_DIR, "extra")
    logger.info("Topology %s, %d agents, %d seeds -> %s", cfg.TOPOLOGY, cfg.NUM_AGENTS, len(seeds), out)
    if a.experiment in ("reference", "all"):
        exp_reference(seeds, out)
    if a.experiment in ("refresh", "all"):
        exp_refresh(seeds, out)
    if a.experiment in ("deadline", "all"):
        exp_deadline(seeds, out)
