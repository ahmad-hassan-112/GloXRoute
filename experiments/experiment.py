import os, time, json, logging, random
import numpy as np
import pandas as pd
from core.stats_utils import exact_wilcoxon
import networkx as nx
from typing import Dict, List, Optional
from scipy import stats as scipy_stats
from core.config import TASK_MODE

from core.config import (
    SEED, SEEDS, NUM_TASKS, OUTPUT_DIR, COORDINATOR_UPDATE_INTERVAL,
    TOPOLOGY, NUM_AGENTS,
)
from core.models import Agent, Task
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator, LearnedGlobalCoordinator
from core.routers import (
    ShortestPathRouter,
    CentralizedRouter,
    DecentralizedGreedyRouter,
    BiRouterStyleRouter,
    SAWRouter,
    TOPSISRouter,
    HybridXAIRouter,
)
from core.learned_routers import DRLORSRouter, AgentNetStyleRouter
from core.iot_qos_routers import RPLRouter, DPQRouter
from core.metrics import evaluate_route, set_jitter_seed
from core.dynamics import LoadDynamics

logger = logging.getLogger("experiment")

def _jain_fairness(loads: List[float]) -> float:
    """Jain's fairness index for load distribution on path nodes."""
    if not loads:
        return 1.0
    n = len(loads)
    s  = sum(loads)
    s2 = sum(x**2 for x in loads)
    return (s**2) / (n * s2) if s2 > 0 else 1.0


def _snapshot_network_and_tasks(G: nx.Graph, agents: Dict[int, Agent],
                                tasks: List[Task], run_dir: str) -> None:
    snap_dir = os.path.join(run_dir, "dataset_snapshot")
    os.makedirs(snap_dir, exist_ok=True)
    nx.write_graphml(G, os.path.join(snap_dir, "network.graphml"))
    agent_rows = []
    for node, a in agents.items():
        agent_rows.append({
            "agent_id":     node,
            "capabilities": "|".join(sorted(a.capabilities)),
            "reliability":  a.reliability,
            "load":         a.load,
            "resource":     a.resource,
            "protocol":     a.protocol,
            "failed":       bool(getattr(a, "failed", False)),
        })
    pd.DataFrame(agent_rows).sort_values("agent_id").to_csv(
        os.path.join(snap_dir, "agents.csv"), index=False
    )

    task_rows = [{
        "task_id":             t.task_id,
        "source":               t.source,
        "required_capability":  t.required_capability,
        "priority":             t.priority,
        "deadline_factor":      t.deadline,
    } for t in tasks]
    pd.DataFrame(task_rows).to_csv(
        os.path.join(snap_dir, "tasks.csv"), index=False
    )

    meta = {
        "snapshot_created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_nodes":            G.number_of_nodes(),
        "num_edges":            G.number_of_edges(),
        "num_agents":           len(agents),
        "num_tasks":            len(tasks),
    }
    with open(os.path.join(snap_dir, "snapshot_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Dataset snapshot saved to %s (network.graphml, agents.csv, "
                "tasks.csv, snapshot_meta.json)", snap_dir)


def _coordinator_overhead_per_task(
    G: nx.Graph,
    coordinator: GlobalCoordinator,
    num_tasks: int,
) -> float:
    runs = coordinator.overhead_stats()["lifetime_dijkstra_runs"]
    return runs * len(G.nodes()) / max(1, num_tasks)

class GloXRouteExperiment:

    def __init__(self, seed: int = SEED, topology: str = TOPOLOGY,
                 num_agents: int = NUM_AGENTS, num_tasks: int = NUM_TASKS,
                 run_dir: Optional[str] = None):
        self.seed       = seed
        self.topology   = topology
        self.num_agents = num_agents
        self.num_tasks  = num_tasks

        ts = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = run_dir or os.path.join(OUTPUT_DIR, ts)
        os.makedirs(self.run_dir, exist_ok=True)

        random.seed(seed)
        np.random.seed(seed)
        set_jitter_seed(seed)
        logger.info("Building network (topology=%s, n=%d, seed=%d)",
                    topology, num_agents, seed)
        self.G, self.agents = build_ioa_network(
            seed=seed, topology=topology, num_agents=num_agents
        )

        all_tasks = generate_tasks(num_tasks=num_tasks, seed=seed, num_agents=num_agents)
        self.test_tasks = all_tasks

        from core.network_builder import capability_distribution
        capdist = capability_distribution(self.agents)
        logger.info("Capability distribution (agents holding each): %s", capdist)
        logger.info("Tasks generated: %d (mode=%s)", len(all_tasks), TASK_MODE)
        self.num_tasks = len(all_tasks)
        _snapshot_network_and_tasks(self.G, self.agents, self.test_tasks, self.run_dir)
        self.dynamics = LoadDynamics(self.agents, seed=seed)
        t0 = time.perf_counter()
        self.coordinator = GlobalCoordinator(self.G, self.agents)
        self.coord_build_time = time.perf_counter() - t0
        self.coord_overhead_per_task = 0.0
        self.routers = [
            ShortestPathRouter(),
            CentralizedRouter(),
            DecentralizedGreedyRouter(),
            BiRouterStyleRouter(),
            SAWRouter(),
            TOPSISRouter(),
            DRLORSRouter(topology=topology, num_agents=num_agents, eval_seed=seed),
            AgentNetStyleRouter(eval_seed=seed),
            RPLRouter(),
            DPQRouter(eval_seed=seed),
            HybridXAIRouter(self.coordinator, router_name="HybridXAI_HeuristicCoord"),
        ]
        self.training_cost: Dict[str, dict] = {}

    def run(self) -> pd.DataFrame:
        all_rows = []

        for router in self.routers:
            logger.info("  Running %s ...", router.name)
            update_counter = 0
            router_start = len(all_rows)
            self.dynamics.reset()
            self.coordinator.update_guidance()
            self.coordinator.reset_lifetime_stats()
            if hasattr(router, "refresh_state"):
                router.refresh_state()

            if hasattr(router, "prepare"):
                router.prepare(self.G, self.agents)
                self.training_cost[router.name] = dict(router.train_stats)
                logger.info("    %s preparation: %s", router.name, router.train_stats)

            if "HybridXAI" in router.name:
                router_rows_start = len(all_rows)

            for task in self.test_tasks:
                update_counter += 1
                if update_counter % COORDINATOR_UPDATE_INTERVAL == 0:
                    self.coordinator.update_guidance()
                    if hasattr(router, "refresh_state"):
                        router.refresh_state()

                t0   = time.perf_counter()
                dec  = router.route(self.G, self.agents, task)
                dt   = time.perf_counter() - t0
                if hasattr(router, "feedback"):
                    router.feedback(self.G, self.agents, task, dec.path)

                extra = dec.extra_overhead

                row = evaluate_route(
                    G            = self.G,
                    agents       = self.agents,
                    task         = task,
                    method_name  = router.name,
                    path         = dec.path,
                    extra_overhead = extra,
                    explanation  = dec.explanation or None,
                    decision_time = dt,
                )
                all_rows.append(row)

                self.dynamics.step()

            if "HybridXAI" in router.name:
                measured = _coordinator_overhead_per_task(
                    self.G, self.coordinator, len(self.test_tasks)
                )
                logger.info("    Measured coordinator overhead: %.3f msgs/task", measured)
                for r in all_rows[router_rows_start:]:
                    r["communication_overhead"] += measured

            ctrl = float(getattr(router, "control_messages_total", 0.0))
            if ctrl > 0:
                per_task = ctrl / max(1, len(self.test_tasks))
                logger.info("    %s control overhead: %.3f msgs/task", router.name, per_task)
                for r in all_rows[router_start:]:
                    r["communication_overhead"] += per_task

        df = pd.DataFrame(all_rows)
        csv_path = os.path.join(self.run_dir, "all_results.csv")
        df.to_csv(csv_path, index=False)
        logger.info("Raw results saved to %s", csv_path)

        with open(os.path.join(self.run_dir, "training_cost.json"), "w") as f:
            json.dump(self.training_cost, f, indent=2, default=float)

        summary = self._summarise(df)
        summary["train_time_s"] = [
            float(self.training_cost.get(m, {}).get("train_time_s", 0.0))
            for m in summary.index
        ]
        sum_path = os.path.join(self.run_dir, "summary.csv")
        summary.to_csv(sum_path)
        logger.info("Summary:\n%s", summary.to_string())
        return summary
    def _summarise(self, df: pd.DataFrame) -> pd.DataFrame:
        routing_df = df[~df["source_capable"]].copy()
        _lat_cols = [c for c in ("latency", "realised_latency", "effective_latency", "path_stretch")
                     if c in routing_df.columns]
        routing_df[_lat_cols] = routing_df[_lat_cols].astype(float)
        routing_df.loc[~routing_df["success"].astype(bool), _lat_cols] = np.nan

        agg = routing_df.groupby("method").agg(
            success_rate          = ("success", "mean"),
            avg_latency           = ("latency", "mean"),
            median_latency        = ("latency", "median"),
            p95_latency           = ("latency", lambda x: np.nanpercentile(x, 95) if x.notna().any() else np.nan),
            avg_realised_latency  = ("realised_latency", "mean"),
        avg_effective_latency = ("effective_latency",
                                     lambda x: x.replace([np.inf,-np.inf], np.nan).dropna().mean()),
            p95_effective_latency = ("effective_latency",
                                     lambda x: np.percentile(
                                         x.replace([np.inf,-np.inf], np.nan).dropna(), 95)
                                     if len(x.replace([np.inf,-np.inf], np.nan).dropna()) else np.nan),
            infeasible_rate       = ("effective_latency",
                                     lambda x: float(np.isinf(x).mean())),
            latency_std           = ("latency", "std"),
            avg_hops              = ("hops", "mean"),
            avg_overhead          = ("communication_overhead", "mean"),
            avg_path_stretch      = ("path_stretch", lambda x: x.dropna().mean()),
            loop_rate             = ("loop_detected", "mean"),
            avg_load_on_path      = ("avg_load_on_path", "mean"),
            max_load_on_path      = ("max_load_on_path", "mean"),
            protocol_mismatch_rate= ("protocol_mismatch_rate", "mean"),
            avg_decision_time_ms  = ("decision_time_ms", "mean"),
            p95_decision_time_ms  = ("decision_time_ms", lambda x: np.percentile(x, 95)),
            deadline_miss_rate    = ("deadline_miss", "mean"),
        ).reset_index()
        ok = routing_df[routing_df["success"].astype(bool)]
        agg = agg.merge(ok.groupby("method")["protocol_mismatch_rate"].mean()
                        .rename("protocol_mismatch_rate_success").reset_index(),
                        on="method", how="left")
        _rc = routing_df.assign(protocol_crossings=routing_df["protocol_mismatch_rate"] * routing_df["hops"])
        agg = agg.merge(_rc.groupby("method")["protocol_crossings"].mean()
                        .rename("protocol_crossings_per_task").reset_index(), on="method", how="left")
        xai = df.groupby("method").agg(
            explanation_rate   = ("explanation_available", "mean"),
            avg_explanation_len = ("explanation_length", "mean"),
        ).reset_index()
        agg = agg.merge(xai, on="method")
        src = df.groupby("method").agg(
            source_capable_rate = ("source_capable", "mean"),
        ).reset_index()
        agg = agg.merge(src, on="method")
        def jain(x):
            loads = list(x.dropna())
            return _jain_fairness(loads)

        jf = routing_df.groupby("method").agg(
            load_jain_fairness = ("avg_load_on_path", jain),
        ).reset_index()
        agg = agg.merge(jf, on="method")
        agg["eff_latency_score"] = 1.0 / (1.0 + agg["avg_effective_latency"])
        agg["overhead_score"]    = 1.0 / (1.0 + agg["avg_overhead"])
        agg["hop_score"]         = 1.0 / (1.0 + agg["avg_hops"])
        agg["deadline_score"]    = 1.0 - agg["deadline_miss_rate"]
        agg["protocol_score"]    = 1.0 - agg["protocol_mismatch_rate"]
        agg["stretch_score"]     = 1.0 / (1.0 + agg["avg_path_stretch"])
        agg["routing_score"] = (
            0.20 * agg["eff_latency_score"]
            + 0.20 * agg["deadline_score"]
            + 0.20 * agg["protocol_score"]
            + 0.15 * agg["hop_score"]
            + 0.10 * agg["stretch_score"]
        ) / 0.85
        agg["explainability_score"] = agg["explanation_rate"]

        return agg.set_index("method")

def run_multiseed(
    seeds: List[int] = SEEDS,
    topology: str = TOPOLOGY,
    num_agents: int = NUM_AGENTS,
    num_tasks: int = NUM_TASKS,
    out_dir: str = OUTPUT_DIR,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    per_seed: List[pd.DataFrame] = []

    for seed in seeds:
        logger.info("=== SEED %d ===", seed)
        seed_dir = os.path.join(out_dir, f"seed_{seed}")
        exp = GloXRouteExperiment(
            seed=seed, topology=topology,
            num_agents=num_agents, num_tasks=num_tasks,
            run_dir=seed_dir,
        )
        summary = exp.run()
        summary["seed"] = seed
        per_seed.append(summary.reset_index())

    combined = pd.concat(per_seed, ignore_index=True)
    combined.to_csv(os.path.join(out_dir, "multiseed_all.csv"), index=False)

    numeric_cols = combined.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "seed"]

    agg_mean = combined.groupby("method")[numeric_cols].mean()
    agg_std  = combined.groupby("method")[numeric_cols].std()

    def _wilcoxon_greater(method_vals, sp_vals):
        if len(method_vals) < 5:
            return np.nan
        try:
            return exact_wilcoxon(method_vals, sp_vals, alternative="greater")
        except Exception:
            return np.nan

    def _wilcoxon_less(method_vals, sp_vals):
        if len(method_vals) < 5:
            return np.nan
        try:
            return exact_wilcoxon(method_vals, sp_vals, alternative="less")
        except Exception:
            return np.nan

    sp = combined[combined["method"] == "ShortestPath"]
    sp_routing  = sp["routing_score"].values
    sp_deadline = sp["deadline_miss_rate"].values
    sp_proto    = sp["protocol_mismatch_rate"].values

    wilcoxon_routing, wilcoxon_deadline, wilcoxon_proto = {}, {}, {}
    for method in combined["method"].unique():
        if method == "ShortestPath":
            wilcoxon_routing[method] = wilcoxon_deadline[method] = wilcoxon_proto[method] = np.nan
            continue
        m = combined[combined["method"] == method]
        wilcoxon_routing[method]  = _wilcoxon_greater(m["routing_score"].values, sp_routing)
        wilcoxon_deadline[method] = _wilcoxon_less(m["deadline_miss_rate"].values, sp_deadline)
        wilcoxon_proto[method]    = _wilcoxon_less(m["protocol_mismatch_rate"].values, sp_proto)

    agg_mean["wilcoxon_p_vs_sp"]           = pd.Series(wilcoxon_routing)
    agg_mean["wilcoxon_deadline_p_vs_sp"]  = pd.Series(wilcoxon_deadline)
    agg_mean["wilcoxon_protocol_p_vs_sp"]  = pd.Series(wilcoxon_proto)
    sp_mean = agg_mean.loc["ShortestPath", "routing_score"] if "ShortestPath" in agg_mean.index else np.nan
    sp_std  = agg_std.loc["ShortestPath", "routing_score"]  if "ShortestPath" in agg_std.index  else np.nan

    def cohens_d(m_mean, m_std):
        pooled = np.sqrt((m_std**2 + sp_std**2) / 2)
        return (m_mean - sp_mean) / pooled if pooled > 0 else 0.0

    agg_mean["cohens_d_routing_vs_sp"] = agg_mean["routing_score"].apply(
        lambda m: cohens_d(m, agg_std.loc[agg_mean[agg_mean["routing_score"]==m].index[0], "routing_score"])
        if not np.isnan(m) else np.nan
    )

    agg_mean.to_csv(os.path.join(out_dir, "multiseed_mean.csv"))
    agg_std.to_csv(os.path.join(out_dir, "multiseed_std.csv"))

    logger.info("\n=== MULTI-SEED MEAN ===\n%s", agg_mean[
        ["success_rate","avg_latency","avg_effective_latency",
         "routing_score","explainability_score","wilcoxon_p_vs_sp"]
    ].to_string())

    return agg_mean