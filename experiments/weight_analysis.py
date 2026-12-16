"""
experiments/weight_analysis.py — how much do GloXRoute's scoring weights matter?

Two analyses of the glass-box scorer weights (core.routers.HybridXAIRouter.
SCORE_WEIGHTS), both on the main scenario topology (cfg.TOPOLOGY):

(1) Effective influence. A raw weight is not an importance: the features have
    different ranges (indicators are 0/1, cost_advantage only spans a few
    hundredths), so the weight of 50 on cost_advantage does not mean it is 50
    times more important than proto_match. For every decision with at least
    two feasible candidates we measure each feature's spread (max - min over
    the feasible candidates). The effective influence of a feature is
    |weight| x mean spread, i.e. how many score points it typically moves
    between competing candidates. Dividing a feature by a FIXED constant c
    and multiplying its weight by c leaves every decision unchanged, so the
    table also reports the equivalent normalised weight (weight x c, with c =
    the feature's mean spread).

(2) Sensitivity. GloXRoute is rerun with
      * each weight multiplied by 0.5 and by 2, one at a time, and
      * N random settings in which every weight is multiplied by an
        independent factor drawn uniformly from [0.5, 1.5] (+/-50%),
    on the same graphs, tasks and load dynamics as the default weights.
    For every setting we report the fraction of tasks whose route is
    unchanged and the paired change in deadline miss rate and effective
    latency against the default weights (mean and 95% CI over seeds).

Usage (from the repository root):
    python -m experiments.weight_analysis          # 20 seeds, 20 random draws
    python -m experiments.weight_analysis --seeds 3 --draws 3   # quick test

Outputs (default: <run folder>/weight_analysis/):
    weights_influence.csv             effective influence per feature
    weights_sensitivity_raw.csv       one row per (setting, seed)
    weights_sensitivity_summary.csv   one row per setting
"""
import argparse, logging, os, random, time
import numpy as np
import pandas as pd

import core.config as cfg
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator
from core.metrics import evaluate_route, set_jitter_seed
from core.routers import HybridXAIRouter
from core.dynamics import LoadDynamics

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger("weights")

DEFAULT_W = dict(HybridXAIRouter.SCORE_WEIGHTS)
FEATURES = list(DEFAULT_W)


def _settings(n_draws: int, seed: int = 2027):
    """(name, kind, weights) for every weight setting to evaluate."""
    out = [("default", "default", dict(DEFAULT_W))]
    for f in FEATURES:
        for k in (0.5, 2.0):
            w = dict(DEFAULT_W); w[f] = DEFAULT_W[f] * k
            out.append((f"{f}_x{k:g}", "one_at_a_time", w))
    rng = np.random.default_rng(seed)
    for i in range(n_draws):
        w = {f: DEFAULT_W[f] * float(rng.uniform(0.5, 1.5)) for f in FEATURES}
        out.append((f"random_{i:02d}", "random_pm50", w))
    return out


def _make_router(coord, name, weights, record_trace=False):
    r = HybridXAIRouter(coord, router_name=name, record_trace=record_trace)
    r.SCORE_WEIGHTS = dict(weights)          # instance override; class default untouched
    return r


def _run_seed(seed, settings, topology, num_agents, num_tasks):
    random.seed(seed); np.random.seed(seed); set_jitter_seed(seed)
    G, agents = build_ioa_network(seed=seed, topology=topology, num_agents=num_agents)
    tasks = generate_tasks(num_tasks=num_tasks, seed=seed, num_agents=num_agents)
    coord = GlobalCoordinator(G, agents)
    dynamics = LoadDynamics(agents, seed=seed)

    def run(router):
        dynamics.reset(); coord.update_guidance()
        paths, rows = [], []
        for i, task in enumerate(tasks, start=1):
            if i % cfg.COORDINATOR_UPDATE_INTERVAL == 0:
                coord.update_guidance()
            dec = router.route(G, agents, task)
            paths.append(tuple(dec.path))
            rows.append(evaluate_route(G=G, agents=agents, task=task, method_name=router.name,
                                       path=dec.path, extra_overhead=dec.extra_overhead,
                                       explanation=None, decision_time=0.0))
            dynamics.step()
        return paths, pd.DataFrame(rows)

    # --- (1) influence: trace of the default router ----------------------- #
    tr = _make_router(coord, "trace", DEFAULT_W, record_trace=True)
    run(tr)
    spreads = []
    for h in tr.trace:
        feas = [r for r in h["rows"] if r["node"] in set(h["feasible"])]
        if len(feas) >= 2:
            spreads.append({f: max(r[f] for r in feas) - min(r[f] for r in feas) for f in FEATURES})

    # --- (2) sensitivity --------------------------------------------------- #
    base_paths, out = None, []
    for name, kind, w in settings:
        paths, df = run(_make_router(coord, name, w))
        if name == "default":
            base_paths = paths
        routing = df[~df["source_capable"]]
        same = np.mean([a == b for a, b in zip(paths, base_paths)]) if base_paths else 1.0
        out.append(dict(setting=name, kind=kind, seed=seed,
                        route_unchanged=float(same),
                        deadline_miss_rate=float(routing["deadline_miss"].mean()),
                        avg_effective_latency=float(routing.loc[routing["success"].astype(bool), "effective_latency"]
                                                    .replace([np.inf, -np.inf], np.nan).mean()),   # delivered tasks
                        success_rate=float(routing["success"].mean()),
                        **{f"w_{f}": w[f] for f in FEATURES}))
    return pd.DataFrame(spreads), pd.DataFrame(out)


def _ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=len(cfg.SEEDS), help="number of evaluation seeds (default: all of cfg.SEEDS)")
    p.add_argument("--draws", type=int, default=20, help="random +/-50%% weight settings")
    p.add_argument("--topology", default=cfg.TOPOLOGY)
    p.add_argument("--out_dir", default=os.path.join(cfg.OUTPUT_DIR, "weight_analysis"))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cfg.TOPOLOGY = a.topology

    settings = _settings(a.draws)
    seeds = cfg.SEEDS[:a.seeds]
    logger.info("Weight analysis: %d settings x %d seeds on %s (n=%d)",
                len(settings), len(seeds), a.topology, cfg.NUM_AGENTS)
    all_spreads, all_rows = [], []
    for s in seeds:
        t0 = time.time()
        sp, rows = _run_seed(s, settings, a.topology, cfg.NUM_AGENTS, cfg.NUM_TASKS)
        all_spreads.append(sp); all_rows.append(rows)
        logger.info("  seed %d done in %.0f s", s, time.time() - t0)

    # (1) influence table
    sp = pd.concat(all_spreads, ignore_index=True)
    infl = pd.DataFrame({"feature": FEATURES,
                         "weight": [DEFAULT_W[f] for f in FEATURES],
                         "mean_spread": [sp[f].mean() for f in FEATURES]})
    infl["effective_influence"] = infl["weight"].abs() * infl["mean_spread"]
    infl["share_of_influence"] = infl["effective_influence"] / infl["effective_influence"].sum()
    infl["normalised_weight"] = infl["weight"] * infl["mean_spread"]   # same decisions
    infl["contested_decisions"] = len(sp)
    infl = infl.sort_values("effective_influence", ascending=False)
    infl.to_csv(os.path.join(a.out_dir, "weights_influence.csv"), index=False)

    # (2) sensitivity
    raw = pd.concat(all_rows, ignore_index=True)
    raw.to_csv(os.path.join(a.out_dir, "weights_sensitivity_raw.csv"), index=False)
    base = raw[raw.setting == "default"].set_index("seed")
    rows = []
    for name, g in raw.groupby("setting", sort=False):
        g = g.set_index("seed")
        d_dl = g["deadline_miss_rate"] - base.loc[g.index, "deadline_miss_rate"]
        d_el = g["avg_effective_latency"] - base.loc[g.index, "avg_effective_latency"]
        rows.append(dict(setting=name, kind=g["kind"].iloc[0], n_seeds=len(g),
                         route_unchanged=g["route_unchanged"].mean(),
                         deadline_miss_rate=g["deadline_miss_rate"].mean(),
                         d_deadline_miss=d_dl.mean(), d_deadline_miss_ci95=_ci95(d_dl),
                         avg_effective_latency=g["avg_effective_latency"].mean(),
                         d_effective_latency_ms=d_el.mean(), d_effective_latency_ci95=_ci95(d_el)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(a.out_dir, "weights_sensitivity_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nEffective influence of each weight:")
    print(infl.round(4).to_string(index=False))
    print("\nSensitivity (paired vs default weights):")
    print(summ.round(4).to_string(index=False))
    print("\nSaved to", a.out_dir)


if __name__ == "__main__":
    main()
