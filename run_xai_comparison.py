"""
run_xai_comparison.py
=====================
(1) Larger interpretability audit of GloXRoute, and
(2) comparison of GloXRoute's intrinsic explanations with SHAP and LIME
    applied to the real DRL-OR-S policy.

Everything uses the repository code unchanged:
  * GloXRoute decisions come from core.routers.HybridXAIRouter(record_trace=True)
    and are audited with the functions in experiments/xai_eval.py, now over all
    20 evaluation seeds instead of one (larger sample).
  * DRL-OR-S is core.learned_routers.DRLORSRouter, trained exactly as in the
    main experiment (transfer mode, held-out graphs). Its decisions are logged by
    replaying its greedy routing loop with the same feature function and policy;
    every logged path is checked against DRLORSRouter.route().
  * SHAP (KernelExplainer) and LIME (LimeTabularExplainer, regression mode)
    explain the policy's per-candidate score, i.e. the quantity DRL-OR-S takes
    the argmax over.

Metrics (computed on contested decisions: >= 2 candidates)
  decision fidelity : does the explanation reproduce the decision? The
                      explanation-reconstructed scores of the chosen candidate
                      and the runner-up are compared; fidelity = fraction of
                      decisions where the chosen candidate still wins.
  score error       : |reconstructed score - true score| of the chosen candidate,
                      relative to the true score gap to the runner-up.
  stability         : the same decision explained twice with different random
                      seeds; Jaccard similarity of the top-3 features and Spearman
                      correlation of the attributions.
  time              : wall-clock time to produce one explanation.

Run from the repository root (needs: pip install shap lime):
    python run_xai_comparison.py                       # full run
    python run_xai_comparison.py --quick               # small test run

Outputs (default: <run folder>/xai_comparison/, where the run folder is the Makefile's
timestamped outputs/<date> folder, or a new timestamped folder for direct runs):
    gloxroute_audit_summary.csv            larger GloXRoute audit (all seeds)
    gloxroute_feature_consistency.csv
    gloxroute_counterfactuals.csv
    xai_comparison_summary.csv             GloXRoute vs SHAP vs LIME
    xai_comparison_per_decision.csv
"""
import argparse, contextlib, io, math, os, random, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import core.config as cfg
cfg.FAILURE_RATE = 0.0
cfg.CONGESTION_SCENARIO = False
# topology: the main scenario (cfg.TOPOLOGY, power-law cluster)

from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.coordinator import GlobalCoordinator
from core.routers import HybridXAIRouter
from core.learned_routers import DRLORSRouter, _drl_features, _candidates
from core.utils import source_can_solve
from experiments import xai_eval
import logging

warnings.filterwarnings("ignore")
logging.getLogger("shap").setLevel(logging.WARNING)      # shap logs every phi vector at INFO

DRL_FEATURES = ["delivers_here", "progress_ratio", "hop_cost", "reachable", "load",
                "reliability", "resource", "proto_match", "onward_options",
                "nbr_load", "nbr_capable", "priority"]
W = HybridXAIRouter.SCORE_WEIGHTS
GLOX_FEATURES = list(W)


# ===================================================================== #
#  Part 1: GloXRoute audit over many seeds                              #
# ===================================================================== #
def gloxroute_audit(seeds, out_dir):
    traces, fid_rows, cf_all = [], [], []
    for s in seeds:
        random.seed(s); np.random.seed(s)
        G, agents = build_ioa_network(seed=s, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
        tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=s, num_agents=cfg.NUM_AGENTS)
        coord = GlobalCoordinator(G, agents)
        tr = xai_eval.collect_trace(G, agents, coord, tasks)
        for h in tr:
            h["seed"] = s
        fid, _ = xai_eval.evaluate_fidelity(tr)
        cf = xai_eval.evaluate_counterfactuals(tr)
        cf["seed"] = s
        fid_rows.append(dict(seed=s, **fid))
        cf_all.append(cf)
        traces.extend(tr)
        print(f"  GloXRoute audit seed {s}: {len(tr)} decisions, fidelity {fid['fidelity']:.4f}")
    fid_df = pd.DataFrame(fid_rows)
    cf_df = pd.concat(cf_all, ignore_index=True)
    fc_df = xai_eval.evaluate_feature_consistency(traces)
    n = int(fid_df.decisions_checked.sum())
    summary = {
        "seeds": len(seeds),
        "decisions_checked": n,
        "fidelity": float((fid_df.fidelity * fid_df.decisions_checked).sum() / n),
        "score_reproduction": float((fid_df.score_reproduction * fid_df.decisions_checked).sum() / n),
        "argmax_consistency": float((fid_df.argmax_consistency * fid_df.decisions_checked).sum() / n),
        "decisions_with_runner_up": len(cf_df),
        "counterfactual_median_delta": cf_df.delta_load_to_flip.median(),
        "counterfactual_mean_delta": cf_df.delta_load_to_flip.mean(),
        "share_flippable_delta_le_1": float((cf_df.delta_load_to_flip <= 1.0).mean()),
        "share_flippable_delta_le_0.25": float((cf_df.delta_load_to_flip <= 0.25).mean()),
    }
    pd.Series(summary).to_csv(os.path.join(out_dir, "gloxroute_audit_summary.csv"))
    fc_df.to_csv(os.path.join(out_dir, "gloxroute_feature_consistency.csv"), index=False)
    cf_df.to_csv(os.path.join(out_dir, "gloxroute_counterfactuals.csv"), index=False)
    fid_df.to_csv(os.path.join(out_dir, "gloxroute_audit_per_seed.csv"), index=False)
    return summary, traces


def gloxroute_intrinsic_metrics(traces, n_max, rng):
    """Same metrics as for SHAP/LIME, on GloXRoute's own contested decisions."""
    contested = [h for h in traces if len([r for r in h["rows"] if r["node"] in h["feasible"]]) >= 2]
    idx = rng.choice(len(contested), size=min(n_max, len(contested)), replace=False)
    fid, err, times = [], [], []
    for i in idx:
        h = contested[i]
        feas = sorted([r for r in h["rows"] if r["node"] in h["feasible"]], key=lambda r: -r["tie_score"])
        win, ru = feas[0], feas[1]
        t0 = time.perf_counter()
        contrib = {f: W[f] * win[f] for f in GLOX_FEATURES}      # the explanation
        times.append((time.perf_counter() - t0) * 1000)
        rec_win = sum(contrib.values())
        rec_ru = sum(W[f] * ru[f] for f in GLOX_FEATURES)
        fid.append(rec_win >= rec_ru)
        gap = max(win["tie_score"] - ru["tie_score"], 1e-9)
        err.append(abs(rec_win - win["tie_score"]) / gap)
    return dict(method="GloXRoute (intrinsic)", decisions=len(idx),
                decision_fidelity=float(np.mean(fid)), median_rel_score_error=float(np.median(err)),
                stability_jaccard_top3=1.0, stability_spearman=1.0,     # deterministic by construction
                time_ms_per_explanation=float(np.mean(times)))


# ===================================================================== #
#  Part 2: DRL-OR-S decisions                                            #
# ===================================================================== #
def drl_decisions(seeds):
    """Replay DRL-OR-S's greedy loop and log every contested decision."""
    logs = []
    for s in seeds:
        random.seed(s); np.random.seed(s)
        G, agents = build_ioa_network(seed=s, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
        tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=s, num_agents=cfg.NUM_AGENTS)
        router = DRLORSRouter(topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS, eval_seed=s)
        router.prepare(G, agents)
        router._G, router._dist = G, {}
        n_checked = 0
        for task in tasks:
            if source_can_solve(agents, task):
                continue
            req = task.required_capability
            dist = router._table(G, agents, req)
            current, path, visited = task.source, [task.source], {task.source}
            for hop in range(cfg.MAX_HOPS):
                if req in agents[current].capabilities:
                    break
                cands = _candidates(G, agents, current, visited)
                if not cands:
                    break
                X = np.stack([_drl_features(G, agents, dist, current, n, req, visited,
                                            float(task.priority), hop) for n in cands])
                z, _ = router.net.logits(X)
                a = int(np.argmax(z))
                if len(cands) >= 2:
                    ru = int(np.argsort(-z)[1])
                    logs.append(dict(seed=s, task_id=task.task_id, X=X, chosen=a, runner_up=ru))
                current = cands[a]; path.append(current); visited.add(current)
            # consistency check against the router itself
            ref = router.route(G, agents, task).path
            assert ref == path, f"replay differs from DRLORSRouter.route() (seed {s}, task {task.task_id})"
            n_checked += 1
        print(f"  DRL-OR-S seed {s}: {n_checked} routes replayed and checked, "
              f"{sum(1 for l in logs if l['seed'] == s)} contested decisions")
        policy = router.net
    return logs, policy


def topk(vals, k=3):
    return set(np.argsort(-np.abs(vals))[:k])


def explain_shap(f, background, x, seed, nsamples):
    import shap
    np.random.seed(seed)
    ex = shap.KernelExplainer(f, background, seed=seed) if "seed" in shap.KernelExplainer.__init__.__code__.co_varnames \
        else shap.KernelExplainer(f, background)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        phi = ex.shap_values(x.reshape(1, -1), nsamples=nsamples, silent=True)
    dt = (time.perf_counter() - t0) * 1000
    phi = np.asarray(phi).reshape(-1)
    return phi, float(ex.expected_value), dt


def explain_lime(f, train, x, seed, num_samples):
    import lime.lime_tabular as lt
    ex = lt.LimeTabularExplainer(train, feature_names=DRL_FEATURES, mode="regression",
                                 discretize_continuous=False, random_state=seed)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        e = ex.explain_instance(x, f, num_features=len(DRL_FEATURES), num_samples=num_samples)
    dt = (time.perf_counter() - t0) * 1000
    key = 1 if 1 in e.as_map() else 0      # regression explanations are stored under label 1
    w = np.zeros(len(DRL_FEATURES))
    for i, v in e.as_map()[key]:
        w[i] = v
    b = e.intercept[key] if isinstance(e.intercept, dict) else e.intercept
    # sanity check: our reconstruction must equal LIME's own local prediction
    lp = float(np.ravel(e.local_pred)[0])
    assert abs((b + float(((x - ex.scaler.mean_) / ex.scaler.scale_) @ w)) - lp) < 1e-6, "LIME reconstruction mismatch"
    return w, float(b), ex, dt


def lime_predict(ex, w, intercept, x):
    """Apply LIME's local linear surrogate to a point, in the scaled feature
    space LIME fits it in: (x - mean) / scale."""
    xs = (x - ex.scaler.mean_) / ex.scaler.scale_
    return intercept + float(xs @ w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(cfg.OUTPUT_DIR, "xai_comparison"),
                   help="default: <run folder>/xai_comparison; the Makefile sets the run folder")
    p.add_argument("--audit_seeds", type=int, default=20, help="seeds for the GloXRoute audit")
    p.add_argument("--drl_seeds", type=int, default=5, help="seeds used to collect DRL-OR-S decisions")
    p.add_argument("--n_decisions", type=int, default=300, help="contested decisions explained per method")
    p.add_argument("--n_stability", type=int, default=100, help="decisions explained twice for stability")
    p.add_argument("--shap_nsamples", type=int, default=500)
    p.add_argument("--lime_samples", type=int, default=1000)
    p.add_argument("--quick", action="store_true", help="small test run")
    a = p.parse_args()
    if a.quick:
        a.audit_seeds, a.drl_seeds, a.n_decisions, a.n_stability = 2, 1, 30, 10
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    print("Part 1: GloXRoute audit")
    audit, traces = gloxroute_audit(cfg.SEEDS[:a.audit_seeds], a.out_dir)
    print(pd.Series(audit).to_string())

    print("\nPart 2: DRL-OR-S decisions")
    logs, net = drl_decisions(cfg.SEEDS[:a.drl_seeds])
    f = lambda X: net.logits(np.atleast_2d(X))[0]
    allX = np.vstack([l["X"] for l in logs])
    background = allX[rng.choice(len(allX), size=min(100, len(allX)), replace=False)]
    sel = rng.choice(len(logs), size=min(a.n_decisions, len(logs)), replace=False)

    rows = []
    for k, i in enumerate(sel):
        L = logs[i]
        xw, xr = L["X"][L["chosen"]], L["X"][L["runner_up"]]
        zw, zr = float(f(xw)[0]), float(f(xr)[0])
        gap = max(zw - zr, 1e-9)
        # SHAP: explain winner and runner-up, reconstruct both scores
        pw, base, t_s = explain_shap(f, background, xw, seed=1, nsamples=a.shap_nsamples)
        pr, _, _ = explain_shap(f, background, xr, seed=1, nsamples=a.shap_nsamples)
        sw, sr = base + pw.sum(), base + pr.sum()
        # LIME: local surrogate around the winner, applied to winner and runner-up
        lw, b, ex, t_l = explain_lime(f, allX, xw, seed=1, num_samples=a.lime_samples)
        lw_pred, lr_pred = lime_predict(ex, lw, b, xw), lime_predict(ex, lw, b, xr)
        row = dict(seed=L["seed"], task_id=L["task_id"], true_winner=zw, true_runner_up=zr,
                   shap_fid=sw >= sr, shap_err=abs(sw - zw) / gap, shap_ms=t_s,
                   lime_fid=lw_pred >= lr_pred, lime_err=abs(lw_pred - zw) / gap, lime_ms=t_l)
        if k < a.n_stability:
            pw2, _, _ = explain_shap(f, background, xw, seed=2, nsamples=a.shap_nsamples)
            lw2, _, _, _ = explain_lime(f, allX, xw, seed=2, num_samples=a.lime_samples)
            jac = lambda u, v: len(topk(u) & topk(v)) / len(topk(u) | topk(v))
            row.update(shap_jac=jac(pw, pw2), shap_rho=spearmanr(np.abs(pw), np.abs(pw2)).correlation,
                       lime_jac=jac(lw, lw2), lime_rho=spearmanr(np.abs(lw), np.abs(lw2)).correlation)
        rows.append(row)
        if (k + 1) % 50 == 0:
            print(f"  explained {k + 1}/{len(sel)} DRL-OR-S decisions")
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out_dir, "xai_comparison_per_decision.csv"), index=False)

    summ = [gloxroute_intrinsic_metrics(traces, a.n_decisions, rng)]
    for m, name in [("shap", "SHAP on DRL-OR-S"), ("lime", "LIME on DRL-OR-S")]:
        summ.append(dict(method=name, decisions=len(per),
                         decision_fidelity=float(per[f"{m}_fid"].mean()),
                         median_rel_score_error=float(per[f"{m}_err"].median()),
                         stability_jaccard_top3=float(per[f"{m}_jac"].mean()),
                         stability_spearman=float(per[f"{m}_rho"].mean()),
                         time_ms_per_explanation=float(per[f"{m}_ms"].mean())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out_dir, "xai_comparison_summary.csv"), index=False)
    print("\n", summ.round(4).to_string(index=False))
    print("\nSaved to", a.out_dir)


if __name__ == "__main__":
    main()