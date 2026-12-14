"""
xai_eval.py — evaluate GloXRoute's explanations on the ROUTER'S OWN decisions.

The router (core.routers.HybridXAIRouter) runs with record_trace=True, so
every hop's full candidate table, the feasible set and the chosen neighbour
are recorded exactly as the router saw them. Nothing is re-implemented here.

  1. Fidelity: does the emitted explanation reproduce the decision?
       (a) the feature values printed in the explanation, multiplied by the
           published weights, give the printed tie_score, and
       (b) the chosen neighbour has the highest tie_score in the feasible set.
     A decision passes only if both hold.
  2. Counterfactual robustness: for decisions with a feasible runner-up, the
     smallest increase of the winner's advertised load that changes the
     router's choice. The decision is replayed EXACTLY with the new load:
     the load term, the winner's hop cost w(u,n) = latency + protocol penalty
     + kappa*max(load_u, load_n), every candidate's cost advantage (the
     cheapest total may change) and the deadline-budget feasibility are all
     recomputed. Loads stay in [0, 1], so a decision that does not flip even
     at load 1 is reported as not flippable (delta = inf).
     (Before Dec 2026 this was a score-only approximation, gap / |w_load|,
     which ignored the hop cost and cost-advantage terms.)
  3. Feature contribution stability: weight x value of every winning
     candidate, per feature (mean and SD over all decisions).

Outputs (unchanged file names): xai_summary.csv, counterfactuals.csv,
feature_consistency.csv, plus xai_decisions.csv (one row per decision).
"""
import argparse, logging, os, random, re
import numpy as np
import pandas as pd

from core.config import SEED, NUM_AGENTS, NUM_TASKS, OUTPUT_DIR, TOPOLOGY, COORDINATOR_UPDATE_INTERVAL
from core.config import CONGESTION_LAMBDA, LATENCY_BOUND_EPSILON, TIE_BREAK_TOP_K, COST_TIE_TOLERANCE
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator
from core.routers import HybridXAIRouter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("xai_eval")

W = HybridXAIRouter.SCORE_WEIGHTS
# explanations print 5 decimals: worst-case rounding error of the recomputed score
REPRO_TOL = 0.5e-5 * (sum(abs(w) for w in W.values()) + 1) + 1e-9


def _parse_explanation(expl: str) -> dict:
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?\d+\.\d+)", expl)}


def collect_trace(G, agents, coordinator, tasks):
    router = HybridXAIRouter(coordinator, router_name="GloXRoute", record_trace=True)
    for i, task in enumerate(tasks):
        if i % COORDINATOR_UPDATE_INTERVAL == 0:
            coordinator.update_guidance()
        router.route(G, agents, task)
    # keep scored decisions (fallback hops have no candidate table)
    return [h for h in router.trace if h["rows"]]


def _select(feas, rule):
    """The decision rule applied to the feasible candidates (mirrors HybridXAIRouter)."""
    if rule == "cost_only":
        return min(feas, key=lambda r: r["total_cost"])["node"]
    if rule == "cost_first":
        best = min(r["total_cost"] for r in feas)
        tied = [r for r in feas if r["total_cost"] <= best * (1.0 + COST_TIE_TOLERANCE) + 1e-12]
        return max(tied, key=lambda r: r["tie_score"])["node"]
    return max(feas, key=lambda r: r["tie_score"])["node"]


def evaluate_fidelity(trace):
    ok_repro = ok_argmax = both = 0
    rows = []
    for h in trace:
        vals = _parse_explanation(h["explanation"])
        recomputed = sum(W[f] * vals[f] for f in W)
        repro = abs(recomputed - vals["tie_score"]) <= REPRO_TOL
        feas = [r for r in h["rows"] if r["node"] in h["feasible"]]
        argmax = h["chosen"] == _select(feas, h.get("decision_rule", "score"))
        ok_repro += repro; ok_argmax += argmax; both += (repro and argmax)
        rows.append({"task_id": h["task_id"], "current": h["current"], "chosen": h["chosen"],
                     "n_candidates": len(h["rows"]), "n_feasible": len(feas),
                     "explanation_reproduces_score": repro, "chosen_is_argmax": argmax})
    n = max(1, len(trace))
    logger.info("Fidelity: %.4f (explanation reproduces score %.4f, argmax %.4f) over %d decisions",
                both / n, ok_repro / n, ok_argmax / n, len(trace))
    return {"fidelity": both / n, "score_reproduction": ok_repro / n,
            "argmax_consistency": ok_argmax / n, "decisions_checked": len(trace)}, pd.DataFrame(rows)


def _replay(h, winner, new_load):
    """Re-run one recorded decision with the winner's load set to new_load and
    return the node the router would choose. Mirrors HybridXAIRouter.route."""
    cur_load = h["current_load"]
    rows = []
    for r in h["rows"]:
        load = new_load if r["node"] == winner else r["load"]
        # protocol penalty recovered from the recorded hop cost
        proto = r["step_cost"] - r["latency"] - CONGESTION_LAMBDA * max(cur_load, r["load"])
        step = r["latency"] + proto + CONGESTION_LAMBDA * max(cur_load, load)
        rows.append(dict(r, load=load, step_cost=step, total_cost=step + r["remaining"]))
    best_total = min(r["total_cost"] for r in rows)
    for r in rows:
        r["cost_advantage"] = (best_total - r["total_cost"]) / max(best_total, 1e-9)
        r["tie_score"] = sum(W[f] * r[f] for f in W)
    if h["use_budget"]:
        feas = [r for r in rows if h["budget"] - h["spent"] - r["total_cost"] >= -1e-9]
        if not feas:
            feas = [min(rows, key=lambda r: r["total_cost"])]
    else:
        bound = best_total * (1.0 + LATENCY_BOUND_EPSILON)
        feas = [r for r in rows if r["total_cost"] <= bound]
        if len(feas) < TIE_BREAK_TOP_K:
            feas = sorted(rows, key=lambda r: r["total_cost"])[:TIE_BREAK_TOP_K]
    return _select(feas, h.get("decision_rule", "score"))


def evaluate_counterfactuals(trace, iters: int = 40):
    """Exact counterfactual: smallest load increase on the winner that flips
    the decision (bisection on [0, 1 - load]). Also reports the old score-only
    approximation (naive_delta) for comparison."""
    recs, replay_mismatch = [], 0
    for h in trace:
        feas = sorted([r for r in h["rows"] if r["node"] in h["feasible"]],
                      key=lambda r: -r["tie_score"])
        if len(feas) < 2:
            continue
        win = next(r for r in h["rows"] if r["node"] == h["chosen"])
        w0 = win["load"]
        if _replay(h, h["chosen"], w0) != h["chosen"]:
            replay_mismatch += 1            # replay must reproduce the real decision
            continue
        gap = feas[0]["tie_score"] - feas[1]["tie_score"]
        delta, new_choice = float("inf"), None
        if _replay(h, h["chosen"], 1.0) != h["chosen"]:
            lo, hi = w0, 1.0
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if _replay(h, h["chosen"], mid) == h["chosen"]:
                    lo = mid
                else:
                    hi = mid
            delta, new_choice = hi - w0, _replay(h, h["chosen"], hi)
        recs.append({"task_id": h["task_id"], "current": h["current"],
                     "winner": h["chosen"], "runner_up": feas[1]["node"],
                     "winner_load": w0, "score_gap": gap,
                     "delta_load_to_flip": delta, "flippable": not np.isinf(delta),
                     "new_choice": new_choice,
                     "naive_delta": gap / abs(W["load"])})
    df = pd.DataFrame(recs)
    if replay_mismatch:
        logger.warning("Counterfactual replay did not reproduce %d decisions (excluded)", replay_mismatch)
    if not df.empty:
        logger.info("Counterfactuals (%d contested decisions): flippable within load range %.3f; "
                    "median delta among flippable %.3f", len(df), df.flippable.mean(),
                    df.loc[df.flippable, "delta_load_to_flip"].median() if df.flippable.any() else float("nan"))
    df.attrs["replay_mismatch"] = replay_mismatch
    return df


def counterfactual_summary(cf_df):
    """Summary fields shared by xai_eval and run_xai_comparison."""
    if cf_df.empty:
        return {}
    f = cf_df[cf_df.flippable]
    return {
        "decisions_with_runner_up": len(cf_df),
        "share_flippable_within_load_range": float(cf_df.flippable.mean()),
        "share_flippable_delta_le_0.25": float((cf_df.delta_load_to_flip <= 0.25).mean()),
        "share_flippable_delta_le_0.1": float((cf_df.delta_load_to_flip <= 0.10).mean()),
        "counterfactual_median_delta_flippable": float(f.delta_load_to_flip.median()) if len(f) else float("nan"),
        "counterfactual_mean_delta_flippable": float(f.delta_load_to_flip.mean()) if len(f) else float("nan"),
        "naive_median_delta_old_method": float(cf_df.naive_delta.median()),
        "replay_mismatch": int(cf_df.attrs.get("replay_mismatch", 0)),
    }


def evaluate_feature_consistency(trace):
    contrib = {f: [] for f in W}
    for h in trace:
        win = next(r for r in h["rows"] if r["node"] == h["chosen"])
        for f in W:
            contrib[f].append(W[f] * win[f])
    df = pd.DataFrame([{"feature": f, "weight": W[f],
                        "mean_contribution": float(np.mean(v)) if v else 0.0,
                        "std_contribution": float(np.std(v)) if v else 0.0,
                        "n_decisions": len(v)} for f, v in contrib.items()])
    return df.sort_values("mean_contribution", ascending=False)


def run_xai_eval(seed: int = SEED, num_tasks: int = NUM_TASKS, topology: str = TOPOLOGY,
                 num_agents: int = NUM_AGENTS, out_dir: str = None):
    out_dir = out_dir or os.path.join(OUTPUT_DIR, "xai_eval")
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed); np.random.seed(seed)

    G, agents = build_ioa_network(seed=seed, topology=topology, num_agents=num_agents)
    tasks     = generate_tasks(num_tasks=num_tasks, seed=seed, num_agents=num_agents)
    coord     = GlobalCoordinator(G, agents)

    trace = collect_trace(G, agents, coord, tasks)
    fid, dec_df = evaluate_fidelity(trace)
    cf_df = evaluate_counterfactuals(trace)
    fc_df = evaluate_feature_consistency(trace)

    dec_df.to_csv(os.path.join(out_dir, "xai_decisions.csv"), index=False)
    cf_df.to_csv(os.path.join(out_dir, "counterfactuals.csv"), index=False)
    fc_df.to_csv(os.path.join(out_dir, "feature_consistency.csv"), index=False)

    summary = {
        **fid,
        **counterfactual_summary(cf_df),
        "top_feature":                 fc_df.iloc[0]["feature"],
        "top_feature_mean_contrib":    fc_df.iloc[0]["mean_contribution"],
    }
    pd.Series(summary).to_csv(os.path.join(out_dir, "xai_summary.csv"))
    logger.info("\nXAI Summary:\n%s\n\nFeature contributions:\n%s",
                pd.Series(summary).to_string(), fc_df.to_string(index=False))
    return summary, cf_df, fc_df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",       type=int, default=SEED)
    p.add_argument("--num_tasks",  type=int, default=NUM_TASKS)
    p.add_argument("--topology",   default=TOPOLOGY)
    p.add_argument("--num_agents", type=int, default=NUM_AGENTS)
    p.add_argument("--out_dir",    default=None)
    a = p.parse_args()
    run_xai_eval(seed=a.seed, num_tasks=a.num_tasks, topology=a.topology,
                 num_agents=a.num_agents, out_dir=a.out_dir)
