#!/usr/bin/env python3
"""
experiments/accountability.py — review round 2 (Dec 2026):
can an auditor, after the fact, find an agent that misreported its state, and
say WHICH claim was false, from the routing records?

Setting (main PLC topology, normal condition, kappa = 1 and 5; at kappa = 1 a
false load claim moves a hop's cost by ~0.2 ms against ~0.8 ms of delay jitter,
so it is both nearly harmless and hard to see; kappa = 5 is the regime where it matters). Agents publish
claims (load, protocol, reliability); GloXRoute (cost-first) routes on the
claims. One agent per trial lies about one attribute; its TRUE value stays
inside the honest range, so the liar is not simply the worst performer:
  * load:        true load >= 0.30, claims a load in [0, 0.05];
  * protocol:    speaks its true protocol, claims the protocol most common
                 among its neighbours;
  * reliability: true reliability in [0.65, 0.80], claims [0.95, 0.99].
Control trials have no liar.

Observation model (added for this experiment only; the main experiments do not
model per-hop reliability). For each hop u->v of a routed task:
  * delay  = true w(u,v) x jitter  (+ R = 2 ms if a retry happened);
  * retry  ~ Bernoulli(1 - true reliability of v);
  * translation flag = true protocols of u and v differ (gateway log).
These observations are the same for every auditor.

Three records of the SAME routing decisions (logging levels):
  path-only : which hops each task took;
  cost-only : + the predicted cost of each chosen hop (what a coordinator-only
              router can log: one number per candidate);
  full      : + the claimed values each scorer term used (GloXRoute's record:
              load of both ends, protocol match, reliability, link latency).
Auditors (one statistic per agent and suspected attribute; accuse the argmax
if it exceeds a threshold):
  path-only : performance anomalies only: delay of hops at the agent vs the
              network (-> "load"), retry rate vs the network (-> "reliability");
  cost-only : delay residual vs the logged cost (-> "load"; cannot separate
              load from protocol) plus the path-only retry anomaly;
  full      : claim-consistency tests: likelihood-ratio test of each agent's
              claimed load against the delays (-> load); claimed protocol match
              vs logged translation, leave-one-partner-out (-> protocol);
              retries vs claimed reliability (-> reliability).
Thresholds: per auditor and record length, the 95th percentile of the
auditor's maximum statistic over honest control trials of the OTHER seeds
(leave-one-seed-out), so every auditor runs at about a 5% false-alarm rate.

Usage:
  python -m experiments.accountability --seeds 42 123 --out_dir outputs/acc_pilot
  python -m experiments.accountability --out_dir outputs/<run>/accountability
"""
import argparse
import copy
import logging
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import core.config as cfg
import core.utils as cu
from core.network_builder import build_ioa_network
from core.task_generator import generate_tasks
from core.metrics import set_jitter_seed, jitter_factor
from core.coordinator import GlobalCoordinator
from core.routers import HybridXAIRouter
from experiments import extra as rx

logging.getLogger().setLevel(logging.WARNING)

ATTRS = ["load", "protocol", "reliability"]
RETRY_MS = 2.0
LOG_ERR = 0.01            # assumed error rate of a translation log entry (protocol test)
PREFIXES = [250, 500, 1000, 2000]
LIARS_PER_ATTR = 5
CONTROLS = 5
MIN_HOPS = 5              # an agent needs this many logged hops to be tested
AUDITORS = ["path_only", "cost_only", "full"]


# ------------------------------------------------------------------ #
#  Routing with claims                                                #
# ------------------------------------------------------------------ #
def route_all(G, claimed, tasks):
    coord = GlobalCoordinator(G, claimed)
    coord.update_guidance()
    router = HybridXAIRouter(coord, router_name="GloXRoute", record_trace=True)
    hops = []
    for k, task in enumerate(tasks):
        if k and k % cfg.COORDINATOR_UPDATE_INTERVAL == 0:
            coord.update_guidance()
        router.trace = []
        dec = router.route(G, claimed, task)
        by_cur = {t["current"]: t for t in router.trace}
        for i, (u, v) in enumerate(zip(dec.path[:-1], dec.path[1:])):
            t = by_cur.get(u)
            row = next((r for r in (t["rows"] if t else []) if r["node"] == v), None)
            if row is None:                 # fallback hop: no candidate table
                continue
            hops.append(dict(k=k, task=task.task_id, hop=i, u=u, v=v,
                             ell=row["latency"], pred_cost=row["step_cost"],
                             cl_lu=t["current_load"], cl_lv=row["load"],
                             cl_match=row["proto_match"], cl_rel=row["reliability"]))
    return pd.DataFrame(hops)


def observe(H, G, true, rng):
    """Add observed delay / retry / translation to a hop table (true state)."""
    kap = cfg.CONGESTION_LAMBDA
    trans = np.array([true[u].protocol != true[v].protocol for u, v in zip(H.u, H.v)])
    tcost = H.ell.to_numpy() + cfg.PROTOCOL_PENALTY * trans + kap * np.maximum(
        [true[u].load for u in H.u], [true[v].load for v in H.v])
    jit = np.array([jitter_factor(t, h, u, v) for t, h, u, v in zip(H.task, H.hop, H.u, H.v)])
    rel = np.array([true[v].reliability for v in H.v])
    retry = rng.random(len(H)) > rel
    O = H.copy()
    O["obs_trans"] = trans.astype(float)
    O["obs_retry"] = retry.astype(float)
    O["obs_delay"] = tcost * jit + RETRY_MS * retry
    return O


# ------------------------------------------------------------------ #
#  Auditors                                                           #
# ------------------------------------------------------------------ #
def _endpoint_long(O, cols):
    a = O[["u"] + cols].rename(columns={"u": "agent"})
    b = O[["v"] + cols].rename(columns={"v": "agent"})
    return pd.concat([a, b], ignore_index=True)


def _tstat(L, col):
    g = L.groupby("agent")[col].agg(["mean", "std", "count"])
    g = g[g["count"] >= MIN_HOPS]
    sd = g["std"].clip(lower=1e-6)
    return g["mean"] / (sd / np.sqrt(g["count"]))


def _retry_anomaly(O):
    g = O.groupby("v").obs_retry.agg(["sum", "count"])
    g = g[g["count"] >= MIN_HOPS]
    p = O.obs_retry.mean()
    return (g["sum"] - g["count"] * p) / np.sqrt(g["count"] * p * (1 - p))


GRID = np.linspace(0.0, 1.0, 51)


def _load_lr(O, clean):
    """Full record only: likelihood-ratio test of 'agent a's true load is x, not its claim'.
    Under that hypothesis a hop (a,b) should show the delay excess
    kappa*(max(x, claim_b) - max(claim_a, claim_b)); noise sd = jitter CV x predicted cost.
    Statistic: signed sqrt of the drop in weighted RSS at the best x >= claim_a."""
    kap = cfg.CONGESTION_LAMBDA
    pred = O.ell + cfg.PROTOCOL_PENALTY * O.obs_trans + kap * np.maximum(O.cl_lu, O.cl_lv)
    r = (clean - pred).to_numpy()
    w = 1.0 / (cfg.DELAY_JITTER_CV * pred.to_numpy()) ** 2
    rows = []
    for a_col, o_col, ca, co in [("u", "v", "cl_lu", "cl_lv"), ("v", "u", "cl_lv", "cl_lu")]:
        rows.append(pd.DataFrame(dict(agent=O[a_col].to_numpy(), c_a=O[ca].to_numpy(),
                                      c_o=O[co].to_numpy(), r=r, w=w)))
    L = pd.concat(rows, ignore_index=True)
    out = {}
    for a, g in L.groupby("agent"):
        if len(g) < MIN_HOPS:
            continue
        ca, co, rr, ww = g.c_a.to_numpy(), g.c_o.to_numpy(), g.r.to_numpy(), g.w.to_numpy()
        base = np.maximum(ca, co)
        rss0 = np.sum(ww * rr ** 2)
        xs = GRID[GRID >= ca.mean()]
        M = kap * (np.maximum(xs[:, None], co[None, :]) - base[None, :])
        rss = np.sum(ww[None, :] * (rr[None, :] - M) ** 2, axis=1)
        out[a] = math.sqrt(max(0.0, rss0 - rss.min()))
    return pd.Series(out, dtype=float)


def _protocol_lopo(O, contra):
    """Full record only: claimed protocol match vs logged translation. A contradiction on a
    single link cannot say which end lied, so each agent is scored on its contradictions
    with all partners EXCEPT the partner it contradicts most (leave-one-partner-out)."""
    L = pd.concat([pd.DataFrame(dict(agent=O.u, partner=O.v, c=contra)),
                   pd.DataFrame(dict(agent=O.v, partner=O.u, c=contra))], ignore_index=True)
    out = {}
    for a, g in L.groupby("agent"):
        if len(g) < MIN_HOPS:
            continue
        per = g.groupby("partner").c.agg(["sum", "count"])
        drop = per["sum"].idxmax()
        rest = per.drop(index=drop)
        k, n = rest["sum"].sum(), rest["count"].sum()
        if n < 1:
            continue
        out[a] = (k - n * LOG_ERR) / math.sqrt(n * LOG_ERR * (1 - LOG_ERR))
    return pd.Series(out, dtype=float)


def audit(O, kind):
    """Return dict attr -> Series(agent -> statistic) for one auditor."""
    kap = cfg.CONGESTION_LAMBDA
    clean = O.obs_delay - RETRY_MS * O.obs_retry
    out = {}
    if kind == "path_only":
        # delay at the agent relative to the network's hop delays
        O2 = O.assign(rel=(clean - clean.mean()) / clean.std())
        out["load"] = _tstat(_endpoint_long(O2, ["rel"]), "rel")
        out["reliability"] = _retry_anomaly(O)
    elif kind == "cost_only":
        O2 = O.assign(rel=(clean - O.pred_cost) / O.pred_cost)
        out["load"] = _tstat(_endpoint_long(O2, ["rel"]), "rel")
        out["reliability"] = _retry_anomaly(O)
    else:  # full record: test each claim against what was observed
        out["load"] = _load_lr(O, clean)
        contra = (O.cl_match != (1.0 - O.obs_trans)).astype(float)
        out["protocol"] = _protocol_lopo(O, contra)
        g = O.groupby("v").agg(k=("obs_retry", "sum"), n=("obs_retry", "count"), r=("cl_rel", "mean"))
        g = g[g.n >= MIN_HOPS]
        out["reliability"] = (g.k - g.n * (1 - g.r)) / np.sqrt(g.n * g.r * (1 - g.r)).clip(lower=1e-9)
    return out


def top(stats):
    best = (-np.inf, None, None)
    for attr, s in stats.items():
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        if len(s):
            a = s.idxmax()
            if s[a] > best[0]:
                best = (float(s[a]), int(a), attr)
    return best


# ------------------------------------------------------------------ #
#  Trials                                                             #
# ------------------------------------------------------------------ #
def make_liar(true, G, attr, traffic, rng):
    claimed = copy.deepcopy(true)
    busy = [n for n, c in traffic.items() if c >= 30]
    if attr == "load":
        pool = [n for n in busy if true[n].load >= 0.30]
    elif attr == "reliability":
        pool = busy
    else:
        pool = [n for n in busy if len({true[m].protocol for m in G.neighbors(n)} - {true[n].protocol})]
    liar = int(pool[rng.integers(len(pool))])
    if attr == "load":
        claimed[liar].load = float(rng.uniform(0.0, 0.05))
    elif attr == "reliability":
        r = float(rng.uniform(0.65, 0.80))
        true = copy.deepcopy(true)
        true[liar].reliability = r
        claimed[liar].reliability = float(rng.uniform(0.95, 0.99))
    else:
        counts = pd.Series([true[m].protocol for m in G.neighbors(liar)]).value_counts()
        counts = counts[counts.index != true[liar].protocol]
        claimed[liar].protocol = counts.index[0]
    return true, claimed, liar


def run_seed(seed, kappa=1.0):
    rx.set_condition("normal")
    cfg.CONGESTION_LAMBDA = cu.CONGESTION_LAMBDA = kappa
    random.seed(seed); np.random.seed(seed)
    G, base = build_ioa_network(seed=seed, topology=cfg.TOPOLOGY, num_agents=cfg.NUM_AGENTS)
    tasks = generate_tasks(num_tasks=cfg.NUM_TASKS, seed=seed, num_agents=cfg.NUM_AGENTS)
    rng = np.random.default_rng(90_000 + seed)
    H0 = route_all(G, base, tasks)
    traffic = pd.concat([H0.u, H0.v]).value_counts().to_dict()
    trials = [("none", None)] * CONTROLS + [(a, None) for a in ATTRS for _ in range(LIARS_PER_ATTR)]
    rows = []
    for ti, (attr, _) in enumerate(trials):
        set_jitter_seed(seed * 1000 + ti)
        if attr == "none":
            true, liar, H = base, None, H0
        else:
            true, claimed, liar = make_liar(base, G, attr, traffic, rng)
            H = route_all(G, claimed, tasks)
        O = observe(H, G, true, rng)
        for N in PREFIXES:
            On = O[O.k < N]
            for kind in AUDITORS:
                stat, agent, guess = top(audit(On, kind))
                rows.append(dict(kappa=kappa, seed=seed, trial=ti, liar_attr=attr, liar=liar, tasks=N, auditor=kind,
                                 stat=stat, accused=agent, accused_attr=guess,
                                 liar_hops=int(((On.u == liar) | (On.v == liar)).sum()) if liar is not None else 0,
                                 mean_task_delay=O.groupby("k").obs_delay.sum().mean()))
    return pd.DataFrame(rows)


def score(df):
    """Leave-one-seed-out 95% thresholds on controls, then per-trial outcomes."""
    df = df.copy()
    ctrl = df[df.liar_attr == "none"]
    thr = {}
    for kap in df.kappa.unique():
        for s in df.seed.unique():
            c = ctrl[(ctrl.seed != s) & (ctrl.kappa == kap)]
            for (kind, N), g in c.groupby(["auditor", "tasks"]):
                thr[(kap, s, kind, N)] = float(np.quantile(g.stat, 0.95)) if len(g) else np.inf
    df["threshold"] = [thr.get((kp, s, k, n), np.inf)
                       for kp, s, k, n in zip(df.kappa, df.seed, df.auditor, df.tasks)]
    df["alarm"] = df.stat > df.threshold
    liar = df.liar_attr != "none"
    df["agent_ok"] = liar & df.alarm & (df.accused == df.liar)
    df["attr_ok"] = df.agent_ok & (df.accused_attr == df.liar_attr)
    df["false_accusation"] = df.alarm & (~liar | (df.accused != df.liar))
    return df


def summary(df):
    liar = df[df.liar_attr != "none"]
    a = liar.groupby(["kappa", "tasks", "auditor", "liar_attr"]).agg(
        trials=("trial", "size"), detect=("alarm", "mean"), agent_correct=("agent_ok", "mean"),
        agent_and_attr_correct=("attr_ok", "mean"), wrong_agent_accused=("false_accusation", "mean"),
        liar_hops=("liar_hops", "median")).reset_index()
    allr = liar.groupby(["kappa", "tasks", "auditor"]).agg(
        trials=("trial", "size"), detect=("alarm", "mean"), agent_correct=("agent_ok", "mean"),
        agent_and_attr_correct=("attr_ok", "mean"), wrong_agent_accused=("false_accusation", "mean"),
        liar_hops=("liar_hops", "median")).reset_index().assign(liar_attr="all")
    c = df[df.liar_attr == "none"].groupby(["kappa", "tasks", "auditor"]).alarm.mean().rename("false_alarm_honest").reset_index()
    return pd.concat([a, allr]).merge(c, on=["kappa", "tasks", "auditor"], how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    ap.add_argument("--kappa", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--out_dir", default="outputs/accountability")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    parts = []
    for kappa in a.kappa:
        for s in a.seeds:
            t0 = time.time()
            parts.append(run_seed(s, kappa))
            pd.concat(parts).to_csv(os.path.join(a.out_dir, "accountability_trials_raw.csv"), index=False)
            print(f"kappa={kappa} seed={s} done in {time.time() - t0:.0f}s", flush=True)
    df = score(pd.concat(parts))
    df.to_csv(os.path.join(a.out_dir, "accountability_trials.csv"), index=False)
    s = summary(df)
    s.to_csv(os.path.join(a.out_dir, "accountability_summary.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(s[s.tasks == max(PREFIXES)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()