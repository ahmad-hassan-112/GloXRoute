#!/usr/bin/env python3
"""
figures/make_figures_tables.py
==============================
Regenerates every data figure of the GloXRoute paper and writes all result
tables, from the paper_data/ folder produced by scripts/gather_paper_csvs.sh.

Usage
-----
    python -m figures.make_figures_tables               # ./paper_data -> ./figs
    python -m figures.make_figures_tables --data paper_data --out figs

Experimental design behind the figures
--------------------------------------
* Main scenario: power-law cluster (PLC, Holme-Kim, p = 0.30), 200 agents,
  mean degree 6, under normal load, congestion and 10% node failure.
* Generalisation: BA, WS, ER, SBM and tree with the same size and degree.
* Sweeps on PLC (normal): mean degree 10 and 14, and 400 agents.
* Scalability on PLC from 200 to 6,400 agents.

Figures (PDF + PNG)
-------------------
    fig1_architecture.pdf        -- architecture diagram (NOT generated here)
    fig2_topologies              -- main scenario topology + generalisation topologies
    fig3_capability              -- Zipf capability assignment (200 agents)
    fig4_routing_score           -- composite score, all methods, main scenario
    fig5_eff_latency             -- effective latency (ms), all methods, main scenario
    fig6_deadline_protocol       -- deadline miss, protocol mismatch, protocol crossings
    fig7_scalability             -- decision time + effective latency vs. network size
    fig8_ablation                -- ablation as paired differences from the full model (95% CI)
    fig9_xai                     -- GloXRoute feature attribution
    fig10_effect_sizes           -- Cohen's d and seed wins vs. every baseline, every configuration
    fig11_failure                -- normal vs. 10% node failure (main scenario)
    fig12_tradeoff               -- deadline miss vs. control overhead / decision time
    fig13_xai_comparison         -- GloXRoute vs. SHAP/LIME on DRL-OR-S (if available)
    fig14_generalization         -- every method on every topology family
    fig15_degree_size            -- mean-degree sweep and network size (main scenario)
    fig16_weights                -- effective influence and sensitivity of the scorer weights
    fig17_reference              -- GloXRoute vs coordinator-only, effective-cost oracle, ShortestPath
    fig18_grouped_ablation       -- paired difference from GloXRoute: oracle, coordinator-only, grouped ablations
    fig19_refresh                -- coordinator refresh interval: overhead vs route quality (static/dynamic loads)
    fig20_deadline               -- deadline miss rate at fixed deadline factors (with/without deadline filter)
    fig21_adaptive               -- messages vs extra deadline misses: fixed vs adaptive refresh (kappa 1, 5)
    fig22_accountability         -- misreporting agent + false claim identified, by record type and lie type
    fig23_accountability_evidence-- identification vs length of the audited record
  Tables (review round 2): figs/review2_tables_output.txt (+ review_adaptive_paired.csv,
    review_bound_table.csv, review_accountability_table.csv)

Tables
------
    <out>/tables_output.txt      (every quantity is printed with its unit)
    <out>/review_tables_output.txt   review-round tables (reference, refresh, deadline)
    <out>/review_*_summary.csv, review_*_paired.csv   the same numbers as CSV

Units
-----
    latency / effective latency / decision time : ms (latencies over DELIVERED tasks)
    deadline miss, success, protocol mismatch   : %  (tables) / fraction (CSV);
                                                  an undelivered task counts as a deadline miss
    control overhead                            : messages per task
    protocol crossings                          : mismatched hops per task
    composite routing score                     : dimensionless, 0-1

All composite scores use the paper formula (weights 4:4:4:3:2 over effective
latency, deadline, protocol, hops and stretch; overhead excluded).
Optional inputs are skipped with a warning when their CSVs are missing.
"""

import argparse, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from core.stats_utils import exact_wilcoxon   # exact p-values with ties (Dec 2026)

# ════════════════════════════════════════════════════════════════════════════
# Style and constants
# ════════════════════════════════════════════════════════════════════════════
COLORS = {
    "GloXRoute": "#1F4E79", "DRL-OR-S": "#00897B", "AgentNet": "#AD1457",
    "BiRouter": "#E65100", "ShortestPath": "#C00000", "Centralized": "#808080",
    "SAW": "#2E7D32", "TOPSIS": "#6A0DAD", "Greedy": "#4A4A4A",
    "RPL": "#8D6E63", "DPQ": "#F9A825",
}
METHOD_ORDER = ["GloXRoute", "DRL-OR-S", "AgentNet", "BiRouter", "ShortestPath",
                "Centralized", "SAW", "TOPSIS", "Greedy", "RPL", "DPQ"]
METHOD_MAP = {
    "HybridXAI_HeuristicCoord": "GloXRoute", "DRLOR_S": "DRL-OR-S",
    "AgentNetStyle": "AgentNet", "BiRouterStyle": "BiRouter",
    "SAW_MADM": "SAW", "TOPSIS_MADM": "TOPSIS", "DecentralizedGreedy": "Greedy",
    "Centralized": "Centralized", "ShortestPath": "ShortestPath",
    "RPL_MRHOF": "RPL", "DPQ_MOQL": "DPQ",
}
MAIN = "PLC"                                         # main scenario topology
TOPO_ORDER = ["PLC", "BA", "WS", "ER", "SBM", "Tree"]
TOPO_FILE = {"PLC": "plc", "BA": "ba", "WS": "ws", "ER": "er", "SBM": "sbm", "Tree": "tree"}
COND_ORDER = ["normal", "congestion", "failure"]
SWEEPS = [("d=6, n=200", "plc_normal"), ("d=10, n=200", "plc_d10_normal"),
          ("d=14, n=200", "plc_d14_normal"), ("d=6, n=400", "plc_n400_normal")]

ABL_ORDER = ["GloXRoute_Full", "Ablation_NoGlobal", "Ablation_NoCostTerm",
             "Ablation_NoDeadlineBudget", "Ablation_NoCapability", "Ablation_NoLoad",
             "Ablation_NoProtocol", "Ablation_NoReliability"]
ABL_LABEL = {"GloXRoute_Full": "Full", "Ablation_NoGlobal": "− global\ncoord.",
             "Ablation_NoCostTerm": "− cost\nterm", "Ablation_NoDeadlineBudget": "− deadline\nbudget",
             "Ablation_NoCapability": "− capab.", "Ablation_NoLoad": "− load",
             "Ablation_NoProtocol": "− protocol", "Ablation_NoReliability": "− reliab."}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════
def composite(df):
    """Paper composite score (overhead excluded, weights 4:4:4:3:2)."""
    return (4 / (1 + df.avg_effective_latency) + 4 * (1 - df.deadline_miss_rate)
            + 4 * (1 - df.protocol_mismatch_rate) + 3 / (1 + df.avg_hops)
            + 2 / (1 + df.avg_path_stretch)) / 17


def holm(pvals):
    pvals = np.array(pvals, dtype=float)
    m = len(pvals); idx = np.argsort(pvals); adj = np.zeros(m); prev = 0
    for rank, i in enumerate(idx):
        a = max(min(1.0, (m - rank) * pvals[i]), prev); adj[i] = a; prev = a
    return adj


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def save(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(Path(out_dir) / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


def _read_multiseed(path, topology, condition):
    df = pd.read_csv(path)
    df["method"] = df["method"].map(METHOD_MAP).fillna(df["method"])
    df["topology"], df["condition"] = topology, condition
    df["routing_score"] = composite(df)
    return df


def load_main(data_dir):
    """Load every topology x condition result file that exists."""
    frames = []
    for t in TOPO_ORDER:
        for c in COND_ORDER:
            path = Path(data_dir) / f"{TOPO_FILE[t]}_{c}_multiseed_all.csv"
            if path.exists():
                frames.append(_read_multiseed(path, t, c))
            else:
                print(f"  WARNING: missing {path.name}")
    if not frames:
        sys.exit("ERROR: no main-matrix CSVs found")
    df = pd.concat(frames, ignore_index=True)
    if MAIN not in set(df.topology):
        sys.exit(f"ERROR: no {MAIN} (main scenario) results found")
    return df


def load_sweeps(data_dir):
    frames = []
    for label, stem in SWEEPS:
        path = Path(data_dir) / f"{stem}_multiseed_all.csv"
        if path.exists():
            d = _read_multiseed(path, MAIN, "normal"); d["setting"] = label
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


def load_ablation(data_dir, fname):
    path = Path(data_dir) / fname
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d["routing_score"] = composite(d)          # always the paper formula
    return d


def configs_in(df):
    present = set(zip(df.topology, df.condition))
    return [(t, c) for t in TOPO_ORDER for c in COND_ORDER if (t, c) in present]


def methods_in(df):
    return [m for m in METHOD_ORDER if m in set(df.method)]


def main_df(all_df):
    return all_df[all_df.topology == MAIN]


# ════════════════════════════════════════════════════════════════════════════
# Figure 2 – main scenario topology (plc) + five generalisation topologies
# ════════════════════════════════════════════════════════════════════════════
def fig2_topologies(out_dir):
    try:
        import networkx as nx
    except ImportError:
        print("  skipping fig2 — networkx not installed"); return

    n, d, seed = 100, 6, 42          # same size and mean degree for every family (display size)

    def largest_cc(G):
        return G.subgraph(max(nx.connected_components(G), key=len)).copy()

    def random_tree(n, seed):
        if hasattr(nx, "random_labeled_tree"):          # networkx >= 3.4
            return nx.random_labeled_tree(n, seed=seed)
        return nx.random_tree(n, seed=seed)

    sizes = [13, 13, 13, 13, 12, 12, 12, 12]           # 8 blocks, 100 agents
    p_in, p_out = 0.40, 0.012
    probs = [[p_in if i == j else p_out for j in range(8)] for i in range(8)]

    graphs = [
        ("Power-law cluster (main scenario)", "Holme–Kim, $m=3$, $p=0.30$",
         nx.powerlaw_cluster_graph(n, d // 2, 0.30, seed=seed)),
        ("Barabási–Albert", "$m=3$",
         nx.barabasi_albert_graph(n, d // 2, seed=seed)),
        ("Watts–Strogatz", "$k=6$, $\\beta=0.3$",
         nx.connected_watts_strogatz_graph(n, d, 0.3, seed=seed)),
        ("Erdős–Rényi", "$p=0.06$",
         nx.erdos_renyi_graph(n, 0.06, seed=seed)),
        ("Stochastic block model", "8 blocks",
         nx.stochastic_block_model(sizes, probs, seed=seed)),
        ("Tree", "random labelled tree",
         random_tree(n, seed)),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13, 13),
                             gridspec_kw={"height_ratios": [3, 1.2, 3, 1.2]})
    cmap = plt.cm.viridis
    for i, (name, params, G) in enumerate(graphs):
        G = largest_cc(G)
        row, col = (i // 3) * 2, i % 3
        deg = dict(G.degree()); k = np.mean(list(deg.values()))
        C = nx.average_clustering(G)

        ax = axes[row, col]
        if name.startswith("Tree") or name.startswith("Stochastic"):
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G, seed=seed)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=0.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[20 + deg[v] * 8 for v in G],
                               node_color=[cmap(deg[v] / max(deg.values())) for v in G])
        main = i == 0
        ax.set_title(f"({chr(97 + i)}) {name}\n{params}\n"
                     f"$|E|={G.number_of_edges()}$, $\\bar{{k}}={k:.2f}$, $C={C:.2f}$",
                     fontsize=10.5, fontweight="bold" if main else "normal",
                     color="#C00000" if main else "black")
        ax.axis("off")
        if main:                                        # frame the main scenario panel
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                                       edgecolor="#C00000", lw=2, clip_on=False))

        axh = axes[row + 1, col]
        axh.hist(list(deg.values()), bins=15, color="#C00000" if main else "#1F4E79",
                 edgecolor="white", linewidth=0.4)
        axh.set_yscale("log"); axh.set_xlabel("degree")
        axh.set_ylabel("count" if col == 0 else "")
        axh.axvline(k, color="red", lw=1, ls="--", alpha=0.7)

    fig.tight_layout(pad=1.5)
    save(fig, out_dir, "fig2_topologies")


# ════════════════════════════════════════════════════════════════════════════
# Figure 3 – capability distribution (computed with the simulator's own quota)
# ════════════════════════════════════════════════════════════════════════════
def fig3_capability(out_dir, num_agents=200):
    try:
        from core.network_builder import _capability_quota
        quota = _capability_quota(num_agents)
        caps, counts = list(quota), [quota[c] for c in quota]
    except Exception as e:                               # run outside the repo
        print(f"  fig3: could not import the simulator ({e}); skipped"); return
    order = np.argsort(counts)[::-1]
    caps = [caps[i] for i in order]; counts = [counts[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(caps, counts, color=["#C00000"] + ["#1F4E79"] * (len(caps) - 1),
                  edgecolor="white", zorder=3)
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, str(n),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("agents providing the capability")
    ax.set_title(f"Zipf capability assignment ($\\alpha=1.5$), {num_agents} agents", fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.15)
    fig.tight_layout()
    save(fig, out_dir, "fig3_capability")


# ════════════════════════════════════════════════════════════════════════════
# Figures 4 & 5 – composite score and effective latency, main scenario
# ════════════════════════════════════════════════════════════════════════════
def _grouped(df, configs, metric, ylabel, name, out_dir, zoom):
    methods = methods_in(df)
    means = df.groupby(["topology", "condition", "method"])[metric].mean()
    sds = df.groupby(["topology", "condition", "method"])[metric].std()
    x = np.arange(len(configs)); width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(configs) + 4), 5))
    vals_all = []
    for j, m in enumerate(methods):
        v = [means.get((t, c, m), np.nan) for t, c in configs]
        e = [sds.get((t, c, m), np.nan) for t, c in configs]
        vals_all += [z for z in v if not np.isnan(z)]
        ax.bar(x + j * width - 0.4 + width / 2, v, width=width * 0.9, color=COLORS[m],
               yerr=e, capsize=1.5, error_kw=dict(lw=0.6), label=m, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{t}\n{c}" for t, c in configs], fontsize=10)
    ax.set_xlim(-0.5, len(configs) - 0.5)
    if zoom and vals_all:
        lo, hi = min(vals_all), max(vals_all); pad = (hi - lo) * 0.15 or hi * 0.1
        ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.set_ylabel(ylabel)
    ax.legend(ncol=min(6, len(methods)), fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    save(fig, out_dir, name)


def fig4_routing_score(all_df, out_dir):
    d = main_df(all_df)
    _grouped(d, configs_in(d), "routing_score", "composite routing score (0–1)",
             "fig4_routing_score", out_dir, zoom=True)


def fig5_eff_latency(all_df, out_dir):
    d = main_df(all_df)
    _grouped(d, configs_in(d), "avg_effective_latency", "effective latency (ms)",
             "fig5_eff_latency", out_dir, zoom=False)


# ════════════════════════════════════════════════════════════════════════════
# Figure 6 – deadline miss, protocol mismatch, protocol crossings (main scenario)
# ════════════════════════════════════════════════════════════════════════════
def fig6_deadline_protocol(all_df, out_dir):
    d = main_df(all_df)
    order = methods_in(d)
    panels = [("deadline_miss_rate", "% of tasks", "(a) Deadline miss rate", 100),
              ("protocol_mismatch_rate", "% of hops", "(b) Protocol mismatch per hop", 100)]
    if "protocol_crossings_per_task" in d.columns:
        panels.append(("protocol_crossings_per_task", "mismatched hops per task",
                       "(c) Protocol crossings per task", 1))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5))
    for ax, (metric, ylabel, title, scale) in zip(np.atleast_1d(axes), panels):
        v = d.groupby("method")[metric].mean()[order] * scale
        bars = ax.bar(range(len(order)), v.values, color=[COLORS[m] for m in order],
                      edgecolor="white", zorder=3)
        for b, val in zip(bars, v.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.1f}" if scale == 100 else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold"); ax.set_ylim(0, v.max() * 1.15)
    fig.tight_layout()
    save(fig, out_dir, "fig6_deadline_protocol")


# ════════════════════════════════════════════════════════════════════════════
# Figure 7 – scalability
# ════════════════════════════════════════════════════════════════════════════
def fig7_scalability(data_dir, out_dir):
    p = Path(data_dir) / "scalability_summary.csv"
    if not p.exists():
        print("  WARNING: scalability_summary.csv not found"); return
    sc = pd.read_csv(p); sc["method"] = sc["method"].map(METHOD_MAP).fillna(sc["method"])
    methods = [m for m in ["GloXRoute", "ShortestPath", "Greedy"] if m in set(sc.method)]
    marker = {"GloXRoute": "o", "ShortestPath": "s", "Greedy": "^"}
    agents = sorted(sc.num_agents.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for m in methods:
        s = sc[sc.method == m].set_index("num_agents")
        ax.errorbar(agents, s.avg_decision_ms_mean.reindex(agents), yerr=s.decision_time_ci95.reindex(agents),
                    label=m, color=COLORS[m], marker=marker[m], lw=2, ms=7, capsize=4)
    if {"GloXRoute", "ShortestPath"} <= set(methods):
        g = sc[(sc.method == "GloXRoute") & (sc.num_agents == max(agents))].avg_decision_ms_mean.values[0]
        s_ = sc[(sc.method == "ShortestPath") & (sc.num_agents == max(agents))].avg_decision_ms_mean.values[0]
        ax.annotate(f"{s_ / g:.1f}× at {max(agents):,} agents", xy=(max(agents), g),
                    xytext=(0.35, 0.85), textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#C00000", lw=1.5),
                    color="#C00000", fontsize=11, fontweight="bold")
    for a_ in axes:
        a_.set_xscale("log"); a_.set_xticks(agents); a_.set_xticks([], minor=True)
        a_.xaxis.set_major_formatter(mticker.FixedFormatter([f"{a:,}" for a in agents]))
        a_.set_xlabel("number of agents")
    ax.set_yscale("log"); ax.set_ylabel("decision time per task (ms)")
    ax.set_title("(a) Per-decision computation time", fontweight="bold"); ax.legend()
    ax = axes[1]
    for m in methods:
        s = sc[sc.method == m].set_index("num_agents")
        y = s.avg_eff_latency_mean.reindex(agents)
        n_rows = s["n_tasks"].reindex(agents) if "n_tasks" in s else None
        ax.plot(agents, y, color=COLORS[m], marker=marker[m], lw=2, ms=7, label=m,
                ls="--" if m == "Greedy" else "-")
    ax.set_ylabel("effective latency (ms)")
    ax.set_title("(b) Routing quality vs. scale", fontweight="bold"); ax.legend(fontsize=10)
    fig.tight_layout(pad=2.0)
    save(fig, out_dir, "fig7_scalability")


# ════════════════════════════════════════════════════════════════════════════
# Figure 8 – ablation as paired differences from the full model (95% CI)
# ════════════════════════════════════════════════════════════════════════════
ABL_PANELS = [("deadline_miss_rate", "Δ deadline miss (pp)", 100),
              ("avg_effective_latency", "Δ effective latency (ms)", 1),
              ("success_rate", "Δ success rate (pp)", 100),
              ("protocol_crossings_per_task", "Δ protocol crossings per task", 1)]


def _paired_diffs(d, metric, scale):
    """Per-variant paired difference (variant - full) over seeds: mean, 95% CI."""
    full = d[d.method == "GloXRoute_Full"].set_index("seed")[metric]
    out = {}
    for v in [x for x in ABL_ORDER if x in set(d.method) and x != "GloXRoute_Full"]:
        s = d[d.method == v].set_index("seed")[metric]
        diff = (s - full.reindex(s.index)) * scale
        out[v] = (diff.mean(), ci95(diff.values))
    return out


def fig8_ablation(data_dir, out_dir):
    rows = [(load_ablation(data_dir, "ablation_all.csv"), f"{MAIN}, normal"),
            (load_ablation(data_dir, "ablation_failure_all.csv"), f"{MAIN}, 10% failure")]
    rows = [(d, lab) for d, lab in rows if d is not None]
    if not rows:
        print("  WARNING: no ablation CSVs found"); return
    panels = [p for p in ABL_PANELS if all(p[0] in d.columns for d, _ in rows)]
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(4.2 * len(panels), 3.8 * len(rows)),
                             squeeze=False)
    for r, (d, lab) in enumerate(rows):
        for c, (metric, title, scale) in enumerate(panels):
            ax = axes[r][c]
            pdiff = _paired_diffs(d, metric, scale)
            names = list(pdiff)
            means = [pdiff[v][0] for v in names]; errs = [pdiff[v][1] for v in names]
            cols = ["#C00000" if abs(m) > e and m != 0 else "#6B8BA4" for m, e in zip(means, errs)]
            ax.barh(range(len(names)), means, xerr=errs, color=cols, capsize=3,
                    edgecolor="black", linewidth=0.4, zorder=3)
            ax.axvline(0, color="0.2", lw=0.8)
            # linear axis; every value is printed, so effects far smaller than
            # the coordinator's remain readable as numbers
            lo = min([m - e for m, e in zip(means, errs)] + [0])
            hi = max([m + e for m, e in zip(means, errs)] + [0])
            span = (hi - lo) or 1.0
            ax.set_xlim(lo - 0.08 * span, hi + 0.75 * span)
            for y, (m, e) in enumerate(zip(means, errs)):
                ax.text(hi + 0.05 * span, y, f"{m:+.2f} [±{e:.2f}]", va="center", fontsize=7.5,
                        color="#C00000" if (abs(m) > e and m != 0) else "0.25")
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels([ABL_LABEL[v].replace("\n", " ") for v in names] if c == 0 else [], fontsize=9)
            ax.invert_yaxis()
            ax.set_title(f"{title}\n({lab})", fontsize=10, fontweight="bold")
    fig.text(0.5, -0.01, "Bars: mean paired difference (variant − full model) over seeds; "
             "whiskers: 95% CI. Red: CI excludes 0.", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, out_dir, "fig8_ablation")


# ════════════════════════════════════════════════════════════════════════════
# Figure 9 – feature attribution (prefers the 20-seed audit)
# ════════════════════════════════════════════════════════════════════════════
def fig9_xai(data_dir, out_dir):
    for fname in ["gloxroute_feature_consistency.csv", "feature_consistency.csv"]:
        p = Path(data_dir) / fname
        if p.exists():
            break
    else:
        print("  WARNING: no feature-consistency CSV found"); return
    fc = pd.read_csv(p).sort_values("mean_contribution")
    n = int(fc["n_decisions"].iloc[0])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(fc.feature, fc.mean_contribution, xerr=fc.std_contribution, capsize=4, zorder=3,
            color=["#C00000" if v < 0 else "#1F4E79" for v in fc.mean_contribution], edgecolor="white")
    ax.axvline(0, color="0.3", lw=1.0)
    ax.set_xlabel("mean weighted contribution to the score of the chosen neighbour (score points)")
    ax.set_title(f"Feature attribution ({n:,} decisions)", fontweight="bold")
    fig.tight_layout()
    save(fig, out_dir, "fig9_xai")
    print(f"    (source: {fname})")


# ════════════════════════════════════════════════════════════════════════════
# Figure 10 – effect sizes vs. every baseline, every configuration
# ════════════════════════════════════════════════════════════════════════════
def fig10_effect_sizes(all_df, out_dir):
    configs = configs_in(all_df)
    base = [m for m in methods_in(all_df) if m != "GloXRoute"]
    nseeds = all_df.seed.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(max(13, 0.75 * len(configs) * 2 + 3), 0.45 * len(base) + 2))
    for ax, (metric, title) in zip(axes, [("deadline_miss_rate", "(a) Deadline miss rate"),
                                          ("avg_effective_latency", "(b) Effective latency")]):
        M = np.full((len(base), len(configs)), np.nan); W = np.zeros_like(M, dtype=int)
        for j, (t, c) in enumerate(configs):
            s = all_df[(all_df.topology == t) & (all_df.condition == c)]
            g = s[s.method == "GloXRoute"].set_index("seed")[metric]
            for i, b in enumerate(base):
                bb = s[s.method == b].set_index("seed")[metric]
                diff = (bb - g.reindex(bb.index)).dropna().values          # >0: GloXRoute better
                if len(diff) > 1 and diff.std(ddof=1) > 0:
                    M[i, j] = diff.mean() / diff.std(ddof=1)
                W[i, j] = int((diff > 0).sum())
        im = ax.imshow(np.clip(M, -10, 10), cmap="RdBu", vmin=-10, vmax=10, aspect="auto")
        for i in range(len(base)):
            for j in range(len(configs)):
                ax.text(j, i, f"{M[i, j]:.1f}\n{W[i, j]}/{nseeds}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 6 else "black")
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([f"{t}-{c[:4]}" for t, c in configs], rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(base))); ax.set_yticklabels(base, fontsize=9)
        ax.grid(False); ax.set_title(title, fontweight="bold")
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Cohen's d in favour of GloXRoute (clipped at ±10)")
    save(fig, out_dir, "fig10_effect_sizes")


# ════════════════════════════════════════════════════════════════════════════
# Figure 11 – normal vs. node failure (main scenario)
# ════════════════════════════════════════════════════════════════════════════
def fig11_failure(all_df, out_dir):
    d = main_df(all_df)
    if not {"normal", "failure"} <= set(d.condition):
        print("  WARNING: fig11 needs normal and failure results"); return
    order = methods_in(d)
    P = d.groupby(["condition", "method"])[["avg_path_stretch", "avg_effective_latency"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(order)); w = 0.38
    for ax, (m, lab) in zip(axes, [("avg_path_stretch", "(a) Path stretch (ratio)"),
                                   ("avg_effective_latency", "(b) Effective latency (ms)")]):
        n = [P.loc[("normal", k), m] for k in order]
        f = [P.loc[("failure", k), m] for k in order]
        ax.bar(x - w / 2, n, w, color=[COLORS[k] for k in order], alpha=0.45,
               edgecolor="black", linewidth=0.5, label="normal")
        ax.bar(x + w / 2, f, w, color=[COLORS[k] for k in order], edgecolor="black",
               linewidth=0.5, hatch="//", label="10% node failure")
        for i, (a, b) in enumerate(zip(n, f)):
            ax.text(i + w / 2, b, f"{(b / a - 1) * 100:+.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=9)
        ax.set_title(lab, fontweight="bold"); ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, out_dir, "fig11_failure")


# ════════════════════════════════════════════════════════════════════════════
# Figure 12 – quality vs. cost trade-off (main scenario)
# ════════════════════════════════════════════════════════════════════════════
def _pareto_front(points):
    front = [k for k, (x, y) in points.items()
             if not any(x2 <= x and y2 <= y and (x2 < x or y2 < y)
                        for k2, (x2, y2) in points.items() if k2 != k)]
    return sorted(front, key=lambda k: points[k][0])


def fig12_tradeoff(all_df, out_dir):
    d = main_df(all_df)
    order = methods_in(d)
    Q = d.groupby("method")[["deadline_miss_rate", "avg_overhead", "avg_decision_time_ms"]].mean()
    Q["deadline_miss_rate"] *= 100
    ymax = Q.deadline_miss_rate.max() * 1.1
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (m, lab, xl) in zip(axes, [
            ("avg_overhead", "(a) Quality vs. control overhead", "control messages per task (log)"),
            ("avg_decision_time_ms", "(b) Quality vs. per-decision cost", "decision time per task, ms (log)")]):
        pts = {k: (Q.loc[k, m], Q.loc[k, "deadline_miss_rate"]) for k in order}
        gx, gy = pts["GloXRoute"]; xmax = max(x for x, _ in pts.values()) * 3
        ax.fill_between([gx, xmax], gy, ymax, color="#1F4E79", alpha=0.07, zorder=0)
        ax.text(xmax / 1.15, ymax * 0.98, "dominated by\nGloXRoute", ha="right", va="top",
                fontsize=9, color="#1F4E79", style="italic")
        front = _pareto_front(pts)
        ax.step([pts[k][0] for k in front], [pts[k][1] for k in front], where="post",
                color="black", lw=1.2, ls="--", zorder=1, label="Pareto front")
        for k in order:
            star = k == "GloXRoute"
            ax.scatter(*pts[k], s=280 if star else 110, color=COLORS[k], edgecolor="black",
                       zorder=3, marker="*" if star else "o")
            ax.annotate(k, pts[k], xytext=(6, 5), textcoords="offset points",
                        fontsize=9, fontweight="bold" if star else "normal")
        ax.set_xscale("log"); ax.set_xlim(right=xmax); ax.set_ylim(0, ymax)
        ax.set_xlabel(xl); ax.set_ylabel(f"deadline miss rate (%, {MAIN}, pooled)")
        ax.set_title(lab, fontweight="bold"); ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    save(fig, out_dir, "fig12_tradeoff")


# ════════════════════════════════════════════════════════════════════════════
# Figure 13 – GloXRoute vs. SHAP/LIME (optional)
# ════════════════════════════════════════════════════════════════════════════
def fig13_xai_comparison(data_dir, out_dir):
    p = Path(data_dir) / "xai_comparison_summary.csv"
    if not p.exists():
        print("  WARNING: xai_comparison_summary.csv not found — fig13 skipped"); return
    s = pd.read_csv(p)
    labels = [m.replace(" on ", "\non ").replace(" (", "\n(") for m in s.method]
    cols = ["#1F4E79", "#00897B", "#E65100"][:len(s)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, (m, title, log) in zip(axes, [
            ("decision_fidelity", "(a) Decision fidelity (fraction)", False),
            ("stability_spearman", "(b) Stability (Spearman ρ)", False),
            ("time_ms_per_explanation", "(c) Time per explanation (ms, log)", True)]):
        bars = ax.bar(range(len(s)), s[m], color=cols, edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, s[m]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3g}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(s))); ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontweight="bold")
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.12)
    fig.tight_layout()
    save(fig, out_dir, "fig13_xai_comparison")


# ════════════════════════════════════════════════════════════════════════════
# Figure 14 – generalisation: every method on every topology family
# ════════════════════════════════════════════════════════════════════════════
def fig14_generalization(all_df, out_dir):
    topos = [t for t in TOPO_ORDER if t in set(all_df.topology)]
    if len(topos) < 2:
        print("  WARNING: fig14 needs at least two topology families"); return
    order = methods_in(all_df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(order) + 2.2))
    for ax, (metric, title, scale, fmt) in zip(axes, [
            ("deadline_miss_rate", "(a) Deadline miss rate (%)", 100, "{:.1f}"),
            ("avg_effective_latency", "(b) Effective latency (ms)", 1, "{:.1f}")]):
        M = (all_df.groupby(["method", "topology"])[metric].mean().unstack()
             .reindex(index=order, columns=topos) * scale)
        R = M.rank(axis=0, method="min")                  # rank within each family (1 = best)
        im = ax.imshow(R.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=len(order))
        for i in range(len(order)):
            for j in range(len(topos)):
                v = M.values[i, j]
                ax.text(j, i, fmt.format(v) + (f"\n#{int(R.values[i, j])}" if not np.isnan(v) else ""),
                        ha="center", va="center", fontsize=7.5,
                        fontweight="bold" if order[i] == "GloXRoute" else "normal")
        ax.set_xticks(range(len(topos)))
        ax.set_xticklabels([t + (" (main)" if t == MAIN else "") for t in topos], fontsize=9)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9)
        ax.grid(False); ax.set_title(title + ", pooled over conditions", fontweight="bold", fontsize=10)
    axes[1].set_yticklabels([])
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02); cb.set_label("rank within topology (1 = best)")
    save(fig, out_dir, "fig14_generalization")


# ════════════════════════════════════════════════════════════════════════════
# Figure 15 – mean-degree sweep and network size (main scenario, normal)
# ════════════════════════════════════════════════════════════════════════════
def fig15_degree_size(sweep_df, out_dir):
    if sweep_df is None or sweep_df.setting.nunique() < 2:
        print("  WARNING: fig15 needs the degree/size sweep CSVs"); return
    settings = [lab for lab, _ in SWEEPS if lab in set(sweep_df.setting)]
    order = methods_in(sweep_df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, (metric, ylabel, scale) in zip(axes, [("deadline_miss_rate", "deadline miss rate (%)", 100),
                                                  ("avg_effective_latency", "effective latency (ms)", 1)]):
        x = np.arange(len(settings)); w = 0.8 / len(order)
        for j, m in enumerate(order):
            g = sweep_df[sweep_df.method == m].groupby("setting")[metric]
            mu = g.mean().reindex(settings) * scale
            err = g.apply(lambda s: ci95(s.values)).reindex(settings) * scale
            ax.bar(x + j * w - 0.4 + w / 2, mu, w * 0.9, yerr=err, capsize=1.5,
                   error_kw=dict(lw=0.6), color=COLORS[m], label=m, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([s.replace(", ", "\n") for s in settings])
        ax.set_ylabel(ylabel)
    axes[0].set_title("(a) Deadline miss rate", fontweight="bold")
    axes[1].set_title("(b) Effective latency", fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=min(11, len(l)), fontsize=8, loc="lower center", frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, out_dir, "fig15_degree_size")


# ════════════════════════════════════════════════════════════════════════════
# Figure 16 – scorer weights: effective influence and sensitivity
# ════════════════════════════════════════════════════════════════════════════
def fig16_weights(data_dir, out_dir):
    pi = Path(data_dir) / "weights_influence.csv"
    ps = Path(data_dir) / "weights_sensitivity_summary.csv"
    if not (pi.exists() and ps.exists()):
        print("  WARNING: weight-analysis CSVs not found — fig16 skipped"); return
    infl = pd.read_csv(pi).sort_values("effective_influence")
    sens = pd.read_csv(ps)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.barh(infl.feature, infl.effective_influence, color="#1F4E79", zorder=3)
    for y, (_, r) in enumerate(infl.iterrows()):
        ax.text(r.effective_influence, y, f"  w={r.weight:+g}, {100 * r.share_of_influence:.1f}%",
                va="center", fontsize=8)
    ax.set_xlabel("effective influence = |weight| × mean spread between candidates (score points)")
    ax.set_title(f"(a) Effective influence ({int(infl.contested_decisions.iloc[0]):,} contested decisions)",
                 fontweight="bold", fontsize=10)
    ax.set_xlim(0, infl.effective_influence.max() * 1.45)
    ax = axes[1]
    s = sens[sens.kind != "default"]
    for kind, mk, col, lab in [("one_at_a_time", "o", "#1F4E79", "one weight ×0.5 or ×2"),
                               ("random_pm50", "^", "#E65100", "all weights ±50% (random)")]:
        k = s[s.kind == kind]
        ax.errorbar(100 * k.route_unchanged, 100 * k.d_deadline_miss, yerr=100 * k.d_deadline_miss_ci95,
                    fmt=mk, color=col, ms=6, capsize=2, lw=0.8, label=lab)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel("routes unchanged vs. default weights (%)")
    ax.set_ylabel("Δ deadline miss vs. default (pp, 95% CI)")
    ax.set_title("(b) Sensitivity of the results to the weights", fontweight="bold", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, out_dir, "fig16_weights")


# ════════════════════════════════════════════════════════════════════════════
# Review round (Dec 2026): oracle, coordinator-only, grouped ablation,
# coordinator refresh interval, fixed deadlines  (experiments/extra.py)
# Everything is computed from the per-seed *_all.csv files, so the means,
# confidence intervals and p-values below never depend on the *_mean.csv files.
# ════════════════════════════════════════════════════════════════════════════
REVIEW_LABEL = {
    "GloXRoute": "GloXRoute",
    "Ref_CoordinatorOnly": "Coordinator-only",
    "Ref_EffectiveCostOracle": "Oracle (effective cost)",
    "ShortestPath": "ShortestPath",
    "GloXRoute_NoDeadlineFilter": "GloXRoute, no deadline filter",
    "Grp_Guidance": "Guidance terms only",
    "Grp_Guidance+Cap": "Guidance + capability",
    "Grp_Guidance+Cap+Load": "Guidance + capability + load",
    "Grp_Guidance+Cap+Rel": "Guidance + capability + reliability",
    "Grp_Guidance+Cap+Proto": "Guidance + capability + protocol",
}
REVIEW_COLORS = {
    "GloXRoute": "#1F4E79", "Ref_CoordinatorOnly": "#00897B",
    "Ref_EffectiveCostOracle": "#000000", "ShortestPath": "#C00000",
    "GloXRoute_NoDeadlineFilter": "#E65100",
}
REF_MAIN = ["GloXRoute", "Ref_CoordinatorOnly", "Ref_EffectiveCostOracle", "ShortestPath"]
REF_DIFF = ["Ref_CoordinatorOnly", "Ref_EffectiveCostOracle", "Grp_Guidance", "Grp_Guidance+Cap",
            "Grp_Guidance+Cap+Load", "Grp_Guidance+Cap+Rel", "Grp_Guidance+Cap+Proto", "ShortestPath"]
DL_METHODS = ["GloXRoute", "GloXRoute_NoDeadlineFilter", "Ref_CoordinatorOnly",
              "Ref_EffectiveCostOracle", "ShortestPath"]
REVIEW_METRICS = ["deadline_miss_rate", "avg_effective_latency", "avg_path_stretch",
                  "protocol_crossings_per_task", "avg_overhead", "routing_score"]


def load_review(data_dir, name):
    """Per-seed rows of one review experiment, or None if the CSV is missing."""
    path = Path(data_dir) / f"{name}_all.csv"
    if not path.exists():
        print(f"  WARNING: {path.name} not found — review-round {name} figure/table skipped")
        return None
    d = pd.read_csv(path)
    d["routing_score"] = composite(d)          # always the paper formula
    return d


def _mean_ci(df, keys, metric):
    g = df.groupby(keys)[metric]
    return g.mean(), g.apply(lambda x: ci95(x.values)), g.size()


def review_paired(df, keys, ref="GloXRoute", metrics=("deadline_miss_rate", "avg_effective_latency",
                                                       "routing_score", "avg_overhead")):
    """Paired differences (method − ref) per group: mean, t-based 95% CI, exact two-sided Wilcoxon p."""
    rows = []
    for key, grp in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        r = grp[grp.method == ref].set_index("seed")
        if r.empty:
            continue
        for m, x in grp.groupby("method"):
            if m == ref:
                continue
            x = x.set_index("seed").reindex(r.index)
            for met in metrics:
                dlt = (x[met] - r[met]).dropna().values
                n = len(dlt)
                try:
                    pv = exact_wilcoxon(dlt) if n > 0 else np.nan
                except ValueError:
                    pv = np.nan
                rows.append(dict(zip(keys, key), method=m, metric=met, n_seeds=n,
                                 mean_diff=dlt.mean() if n else np.nan,
                                 ci95=ci95(dlt), p_exact_two_sided=pv,
                                 seeds_method_lower=int((dlt < 0).sum()),
                                 seeds_method_higher=int((dlt > 0).sum())))
    return pd.DataFrame(rows)


def fig17_reference(ref_df, out_dir):
    """GloXRoute vs coordinator-only, the effective-cost oracle and ShortestPath (main scenario).
    Bars are means over seeds. No error bars: the spread between seeds (different graphs) is much
    larger than the differences between methods on the same graph; paired 95% CIs are in fig18."""
    if ref_df is None:
        return
    conds = [c for c in COND_ORDER if c in set(ref_df.condition)]
    meths = [m for m in REF_MAIN if m in set(ref_df.method)]
    panels = [("deadline_miss_rate", "deadline miss rate (%)", 100, "(a) Deadline miss rate"),
              ("avg_effective_latency", "effective latency (ms)", 1, "(b) Effective latency, delivered tasks"),
              ("avg_overhead", "control overhead (msgs/task)", 1, "(c) Control overhead")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(conds)); w = 0.8 / len(meths)
    for ax, (met, ylab, sc, title) in zip(axes, panels):
        mu, ci, _ = _mean_ci(ref_df, ["condition", "method"], met)
        for j, m in enumerate(meths):
            v = [sc * mu.get((c, m), np.nan) for c in conds]
            e = [sc * ci.get((c, m), np.nan) for c in conds]
            ax.bar(x + j * w - 0.4 + w / 2, v, width=w * 0.9,
                   color=REVIEW_COLORS[m], label=REVIEW_LABEL[m], zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(conds)
        ax.set_ylabel(ylab); ax.set_title(title, fontweight="bold", fontsize=10)
        if met == "avg_effective_latency":
            vals = [sc * mu.get((c, m), np.nan) for c in conds for m in meths]
            lo, hi = np.nanmin(vals), np.nanmax(vals); pad = (hi - lo) * 0.3 or 0.5
            ax.set_ylim(max(0, lo - pad), hi + pad)
    axes[1].legend(ncol=len(meths), fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, out_dir, "fig17_reference")


def fig18_grouped_ablation(ref_df, out_dir):
    """Paired difference from full GloXRoute (95% CI): coordinator-only, oracle, grouped ablations."""
    if ref_df is None:
        return
    pv = review_paired(ref_df, ["condition"])
    conds = [c for c in COND_ORDER if c in set(ref_df.condition)]
    meths = [m for m in REF_DIFF if m in set(pv.method)]
    panels = [("deadline_miss_rate", "Δ deadline miss vs. GloXRoute (pp)", 100),
              ("avg_effective_latency", "Δ effective latency vs. GloXRoute (ms)", 1)]
    cond_col = {"normal": "#1F4E79", "congestion": "#E65100", "failure": "#808080"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    y = np.arange(len(meths)); h = 0.8 / len(conds)
    for ax, (met, xlab, sc) in zip(axes, panels):
        for k, c in enumerate(conds):
            s = pv[(pv.metric == met) & (pv.condition == c)].set_index("method")
            v = [sc * s.mean_diff.get(m, np.nan) for m in meths]
            e = [sc * s.ci95.get(m, np.nan) for m in meths]
            ax.barh(y + k * h - 0.4 + h / 2, v, height=h * 0.9, xerr=e, capsize=2,
                    color=cond_col.get(c, "0.5"), label=c, zorder=3, error_kw=dict(lw=0.7))
        ax.axvline(0, color="0.2", lw=0.9)
        ax.set_xlabel(xlab)
    axes[0].set_yticks(y); axes[0].set_yticklabels([REVIEW_LABEL[m] for m in meths])
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=9, title="condition")
    axes[0].set_title("(a) Deadline miss rate", fontweight="bold", fontsize=10)
    axes[1].set_title("(b) Effective latency, delivered tasks", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, out_dir, "fig18_grouped_ablation")


def fig19_refresh(rf_df, out_dir):
    """Coordinator refresh interval: control overhead (a) and the price of stale coordinator state,
    as paired differences from the effective-cost oracle on the same seed and load trajectory (b, c)."""
    if rf_df is None:
        return
    orc = rf_df[rf_df.method == "Ref_EffectiveCostOracle"].set_index(["loads", "seed"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [(axes[0], "avg_overhead", 1, False, "control overhead (msgs/task)", "(a) Control overhead"),
              (axes[1], "avg_effective_latency", 1, True, "Δ effective latency vs. oracle (ms, 95% CI)",
               "(b) Effective latency, difference from oracle"),
              (axes[2], "deadline_miss_rate", 100, True, "Δ deadline miss vs. oracle (pp, 95% CI)",
               "(c) Deadline miss rate, difference from oracle")]
    for ax, met, sc, diff, ylab, title in panels:
        for loads, ls in [("static", "-"), ("dynamic", "--")]:
            for m, mk in [("GloXRoute", "o"), ("Ref_CoordinatorOnly", "s")]:
                d = rf_df[(rf_df.loads == loads) & (rf_df.method == m) & (rf_df.refresh_interval > 0)]
                if d.empty:
                    continue
                pts, v, e = [], [], []
                for iv, g in d.groupby("refresh_interval"):
                    vals = g.set_index("seed")[met]
                    if diff:
                        ref = orc[met].xs(loads, level="loads").reindex(vals.index)
                        vals = vals - ref
                    vals = vals.dropna().values
                    pts.append(iv); v.append(sc * vals.mean()); e.append(sc * ci95(vals))
                ax.errorbar(pts, v, yerr=e, fmt=mk + ls, color=REVIEW_COLORS[m], ms=5, capsize=2, lw=1.2,
                            label=f"{REVIEW_LABEL[m]}, {loads} loads")
            if not diff and loads in orc.index.get_level_values(0):
                ax.axhline(sc * orc[met].xs(loads, level="loads").mean(), color="black", ls=ls, lw=0.9,
                           label=f"Oracle (fresh state every task), {loads} loads")
        if diff:
            ax.axhline(0, color="black", lw=0.9)
        ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 20, 50, 100])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("coordinator refresh interval (routing decisions)")
        ax.set_ylabel(ylab); ax.set_title(title, fontweight="bold", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, out_dir, "fig19_refresh")


def fig20_deadline(dl_df, out_dir):
    """Deadline miss rate when every task gets the same deadline factor."""
    if dl_df is None:
        return
    conds = [c for c in ["normal", "congestion"] if c in set(dl_df.condition)]
    meths = [m for m in DL_METHODS if m in set(dl_df.method)]
    marks = {"GloXRoute": "o", "GloXRoute_NoDeadlineFilter": "x", "Ref_CoordinatorOnly": "s",
             "Ref_EffectiveCostOracle": "^", "ShortestPath": "D"}
    styles = {"GloXRoute_NoDeadlineFilter": "--", "Ref_EffectiveCostOracle": ":"}
    fig, axes = plt.subplots(1, len(conds), figsize=(6.5 * len(conds), 4.8), sharey=True, squeeze=False)
    mu, ci, _ = _mean_ci(dl_df, ["condition", "deadline_factor", "method"], "deadline_miss_rate")
    # The four cost-based routers overlap almost exactly (< 0.1 pp apart): shift them
    # sideways a little and use hollow markers of different sizes so each stays visible.
    dodge = {"GloXRoute": -0.012, "GloXRoute_NoDeadlineFilter": -0.004,
             "Ref_CoordinatorOnly": 0.004, "Ref_EffectiveCostOracle": 0.012, "ShortestPath": 0.0}
    msize = {"GloXRoute": 7, "GloXRoute_NoDeadlineFilter": 6, "Ref_CoordinatorOnly": 6,
             "Ref_EffectiveCostOracle": 5, "ShortestPath": 5}
    for ax, c in zip(axes[0], conds):
        for m in meths:
            fs = sorted(f for (cc, f, mm) in mu.index if cc == c and mm == m)
            hollow = m != "ShortestPath"
            ax.errorbar([f + dodge.get(m, 0.0) for f in fs], [100 * mu[(c, f, m)] for f in fs],
                        yerr=[100 * ci[(c, f, m)] for f in fs],
                        fmt=marks[m] + styles.get(m, "-"), color=REVIEW_COLORS[m], ms=msize.get(m, 5),
                        mfc="white" if hollow else REVIEW_COLORS[m], mew=1.3, capsize=2,
                        lw=1.2, label=REVIEW_LABEL[m])
        ax.text(0.98, 0.55, "GloXRoute, GloXRoute without the deadline\nfilter, coordinator-only and the oracle\n"
                "overlap (< 0.1 pp apart); shifted\nslightly sideways to stay visible",
                transform=ax.transAxes, ha="right", va="center", fontsize=8, color="#444444", style="italic")
        ax.set_xlabel("deadline factor δ (same for every task)")
        ax.set_title(f"({'ab'[conds.index(c)]}) {c}", fontweight="bold", fontsize=10)
    axes[0][0].set_ylabel("deadline miss rate (%)")
    axes[0][-1].legend(fontsize=9)
    fig.tight_layout()
    save(fig, out_dir, "fig20_deadline")


def print_review_tables(ref_df, rf_df, dl_df, out_dir):
    """Text tables with units, plus tidy CSVs for building the LaTeX tables."""
    if ref_df is None and rf_df is None and dl_df is None:
        return
    lines = []
    def p(s=""): lines.append(s)
    out_dir = Path(out_dir)

    def fmt(met, m, c):
        _, _, sc, nd = UNITS[met]
        return f"{sc * m:.{nd}f} ± {sc * c:.{nd}f}"

    def summary(df, keys, methods):
        rows = []
        for key, g in df.groupby(keys + ["method"]):
            if g.method.iloc[0] not in methods:
                continue
            row = dict(zip(keys + ["method"], key))
            row["label"] = REVIEW_LABEL.get(row["method"], row["method"])
            row["n_seeds"] = g.seed.nunique()
            for met in REVIEW_METRICS:
                row[met] = g[met].mean(); row[met + "_ci95"] = ci95(g[met].values)
            rows.append(row)
        return pd.DataFrame(rows)

    p("Review-round experiments (main scenario: PLC, 200 agents). Mean ± 95% CI (t distribution) over seeds.")
    p("Paired tests: method − GloXRoute per seed, exact two-sided Wilcoxon signed-rank (ties handled exactly).")
    p()

    if ref_df is not None:
        meths = [m for m in REF_MAIN + REF_DIFF if m in set(ref_df.method)]
        meths = ["GloXRoute"] + [m for m in dict.fromkeys(meths) if m != "GloXRoute"]
        sm = summary(ref_df, ["condition"], meths)
        sm.to_csv(out_dir / "review_reference_summary.csv", index=False)
        pv = review_paired(ref_df, ["condition"])
        pv.to_csv(out_dir / "review_reference_paired.csv", index=False)
        for c in [c for c in COND_ORDER if c in set(sm.condition)]:
            p("=" * 78); p(f"TABLE: REFERENCE COMPARISON — {c} ({ref_df.seed.nunique()} seeds)"); p("=" * 78)
            p(f"  {'method':38s} {'deadline miss (%)':>18s} {'eff. latency (ms)':>18s} "
              f"{'overhead (msgs/task)':>21s} {'composite (0-1)':>17s}")
            s = sm[sm.condition == c].set_index("method")
            for m in meths:
                if m not in s.index:
                    continue
                r = s.loc[m]
                p(f"  {REVIEW_LABEL[m]:38s} {fmt('deadline_miss_rate', r.deadline_miss_rate, r.deadline_miss_rate_ci95):>18s} "
                  f"{fmt('avg_effective_latency', r.avg_effective_latency, r.avg_effective_latency_ci95):>18s} "
                  f"{fmt('avg_overhead', r.avg_overhead, r.avg_overhead_ci95):>21s} "
                  f"{fmt('routing_score', r.routing_score, r.routing_score_ci95):>17s}")
            p()
            p(f"  Paired vs GloXRoute ({c}): Δ = method − GloXRoute, 95% CI, exact p, seeds method lower/higher")
            q = pv[pv.condition == c]
            for m in meths[1:]:
                for met, sc, unit in [("deadline_miss_rate", 100, "pp"), ("avg_effective_latency", 1, "ms")]:
                    r = q[(q.method == m) & (q.metric == met)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    p(f"    {REVIEW_LABEL[m]:38s} Δ {UNITS[met][0].split(',')[0]:18s} "
                      f"{sc * r.mean_diff:+8.3f} {unit} (±{sc * r.ci95:.3f})  p={r.p_exact_two_sided:.3g}  "
                      f"lower/higher {r.seeds_method_lower}/{r.seeds_method_higher}")
            p()

    if rf_df is not None:
        rows = []
        for (loads, iv, m), g in rf_df.groupby(["loads", "refresh_interval", "method"]):
            rows.append(dict(loads=loads, refresh_interval=iv, method=m, label=REVIEW_LABEL.get(m, m),
                             n_seeds=g.seed.nunique(),
                             **{k: g[k].mean() for k in REVIEW_METRICS},
                             **{k + "_ci95": ci95(g[k].values) for k in REVIEW_METRICS}))
        rs = pd.DataFrame(rows)
        rs.to_csv(out_dir / "review_refresh_summary.csv", index=False)
        for loads in ["static", "dynamic"]:
            s = rs[rs.loads == loads]
            if s.empty:
                continue
            p("=" * 78); p(f"TABLE: COORDINATOR REFRESH INTERVAL — {loads} loads ({rf_df.seed.nunique()} seeds; "
                           "interval 0 = oracle, fresh state every task)"); p("=" * 78)
            p(f"  {'method':26s} {'interval':>8s} {'overhead (msgs/task)':>21s} {'eff. latency (ms)':>18s} "
              f"{'deadline miss (%)':>18s}")
            for _, r in s.sort_values(["method", "refresh_interval"]).iterrows():
                p(f"  {r.label:26s} {int(r.refresh_interval):8d} "
                  f"{fmt('avg_overhead', r.avg_overhead, r.avg_overhead_ci95):>21s} "
                  f"{fmt('avg_effective_latency', r.avg_effective_latency, r.avg_effective_latency_ci95):>18s} "
                  f"{fmt('deadline_miss_rate', r.deadline_miss_rate, r.deadline_miss_rate_ci95):>18s}")
            p()

    if dl_df is not None:
        meths = [m for m in DL_METHODS if m in set(dl_df.method)]
        sm = summary(dl_df, ["condition", "deadline_factor"], meths)
        sm.to_csv(out_dir / "review_deadline_summary.csv", index=False)
        pv = review_paired(dl_df, ["condition", "deadline_factor"])
        pv.to_csv(out_dir / "review_deadline_paired.csv", index=False)
        for c in [c for c in ["normal", "congestion"] if c in set(sm.condition)]:
            p("=" * 78); p(f"TABLE: FIXED DEADLINE FACTOR — {c}; deadline miss rate (%) ({dl_df.seed.nunique()} seeds)")
            p("=" * 78)
            s = sm[sm.condition == c]
            fs = sorted(s.deadline_factor.unique())
            p(f"  {'method':32s}" + "".join(f"{'δ=' + format(f, '.2f'):>16s}" for f in fs))
            for m in meths:
                t = s[s.method == m].set_index("deadline_factor")
                p(f"  {REVIEW_LABEL[m]:32s}" + "".join(
                    f"{fmt('deadline_miss_rate', t.deadline_miss_rate[f], t.deadline_miss_rate_ci95[f]):>16s}"
                    if f in t.index else f"{'':>16s}" for f in fs))
            q = pv[(pv.condition == c) & (pv.metric == "deadline_miss_rate")
                   & (pv.method == "GloXRoute_NoDeadlineFilter")]
            if not q.empty:
                p("\n  Deadline filter effect (no filter − GloXRoute), deadline miss in pp:")
                for _, r in q.sort_values("deadline_factor").iterrows():
                    p(f"    δ={r.deadline_factor:.2f}: {100 * r.mean_diff:+.3f} pp (±{100 * r.ci95:.3f})  "
                      f"p={r.p_exact_two_sided:.3g}  seeds lower/higher {r.seeds_method_lower}/{r.seeds_method_higher}")
            p()

    out = "\n".join(lines)
    (out_dir / "review_tables_output.txt").write_text(out)
    print(out)
    print(f"\n  Review tables written to {out_dir / 'review_tables_output.txt'} "
          "(+ review_*_summary.csv / review_*_paired.csv)")


# ════════════════════════════════════════════════════════════════════════════
# Review round 2 (Dec 2026): adaptive refresh, staleness bound, accountability
# ════════════════════════════════════════════════════════════════════════════
ORACLE_AD = "Ref_EffectiveCostOracle|oracle"
AUD_ORDER = ["full", "cost_only", "path_only"]
AUD_LABEL = {"full": "Full record (GloXRoute)", "cost_only": "Cost-only record (coordinator-only)",
             "path_only": "Path-only record"}
AUD_COLORS = {"full": "#1F4E79", "cost_only": "#00897B", "path_only": "#9E9E9E"}
LIE_ORDER = ["load", "protocol", "reliability", "all"]
LIE_LABEL = {"load": "Load", "protocol": "Protocol", "reliability": "Reliability", "all": "All lies"}


def _read_opt(data_dir, fname, what):
    path = Path(data_dir) / fname
    if not path.exists():
        print(f"  WARNING: {fname} not found — {what} skipped")
        return None
    return pd.read_csv(path)


def load_novelty(data_dir):
    ad = _read_opt(data_dir, "adaptive_all.csv", "adaptive-refresh figure/table")
    bd = _read_opt(data_dir, "bound_check_summary.csv", "staleness-bound table")
    ac = _read_opt(data_dir, "accountability_trials.csv", "accountability figures/table")
    return ad, bd, ac


def _adaptive_paired(ad):
    """Per kappa x method: msgs/task and paired differences from the oracle (same seed, same events)."""
    rows = []
    for kap, g in ad.groupby("kappa"):
        o = g[g.method == ORACLE_AD].set_index("seed")
        for m, x in g.groupby("method"):
            x = x.set_index("seed").reindex(o.index)
            dm = 100 * (x.deadline_miss_rate - o.deadline_miss_rate).dropna().values
            dl = (x.avg_effective_latency - o.avg_effective_latency).dropna().values
            router, coord = m.split("|")
            kind = "oracle" if coord == "oracle" else coord.split("-")[0]
            rows.append(dict(kappa=kap, method=m, router=router, coordinator=coord, kind=kind,
                             msgs=x.avg_overhead.mean(), d_miss_pp=dm.mean(), d_miss_ci=ci95(dm),
                             p_miss=exact_wilcoxon(dm) if m != ORACLE_AD else np.nan,
                             d_lat_ms=dl.mean(), d_lat_ci=ci95(dl), n=len(dm)))
    return pd.DataFrame(rows)


def fig21_adaptive(ad, out_dir):
    """Messages vs. extra deadline misses (paired difference from the oracle), fixed vs. adaptive refresh."""
    if ad is None:
        return
    P = _adaptive_paired(ad)
    kaps = sorted(P.kappa.unique())
    fig, axes = plt.subplots(1, len(kaps), figsize=(6.6 * len(kaps), 4.8), squeeze=False)
    for ax, kap in zip(axes[0], kaps):
        d = P[P.kappa == kap]
        for router, alpha, ls in [("GloXRoute", 1.0, "-"), ("Ref_CoordinatorOnly", 0.45, ":")]:
            for kind, mk, lab in [("fixed", "o", "fixed interval"), ("adaptive", "s", "adaptive (event-triggered)")]:
                x = d[(d.router == router) & (d.kind == kind)].sort_values("msgs")
                if x.empty:
                    continue
                col = "#C00000" if kind == "fixed" else REVIEW_COLORS["GloXRoute"]
                ax.errorbar(x.msgs, x.d_miss_pp, yerr=x.d_miss_ci, fmt=mk + ls, color=col, alpha=alpha,
                            ms=5, capsize=2, lw=1.1, label=f"{REVIEW_LABEL[router]}, {lab}")
                if router == "GloXRoute" and kind == "fixed":
                    for _, r in x.iterrows():
                        ax.annotate(r.coordinator.replace("fixed-", "k="), (r.msgs, r.d_miss_pp),
                                    textcoords="offset points", xytext=(4, 5), fontsize=7.5, color=col)
        o = d[d.method == ORACLE_AD]
        if not o.empty:
            ax.plot(o.msgs, [0], marker="*", ms=13, color="black", ls="none",
                    label="Oracle (fresh state every task)")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([20, 30, 50, 100, 200, 400])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("control messages per routed task (log scale)")
        ax.set_ylabel("Δ deadline miss vs. oracle (pp, 95% CI)")
        ax.set_title(f"κ = {kap:g}" + (" (mild congestion)" if kap <= 1 else " (strong congestion)"),
                     fontweight="bold", fontsize=10)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, out_dir, "fig21_adaptive")


def _wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z, ph = 1.96, k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def _acc_rates(ac, tasks=None):
    """Per kappa x tasks x auditor x lie type: correct agent+attribute, wrong accusation, detection."""
    liar = ac[ac.liar_attr != "none"]
    if tasks is not None:
        liar = liar[liar.tasks == tasks]
    rows = []
    for keys, g in list(liar.groupby(["kappa", "tasks", "auditor", "liar_attr"])) + \
            [((k, t, a, "all"), g) for (k, t, a), g in liar.groupby(["kappa", "tasks", "auditor"])]:
        n = len(g); k = int(g.attr_ok.sum())
        lo, hi = _wilson(k, n)
        rows.append(dict(kappa=keys[0], tasks=keys[1], auditor=keys[2], lie=keys[3], trials=n,
                         correct=k / n, lo=lo, hi=hi,
                         agent_only=g.agent_ok.mean(), detect=g.alarm.mean(),
                         wrong=g.false_accusation.mean(), liar_hops=g.liar_hops.median()))
    R = pd.DataFrame(rows)
    ctrl = ac[ac.liar_attr == "none"].groupby(["kappa", "tasks", "auditor"]).alarm.agg(["mean", "size"])
    ctrl.columns = ["false_alarm", "controls"]
    return R.merge(ctrl.reset_index(), on=["kappa", "tasks", "auditor"], how="left")


def fig22_accountability(ac, out_dir):
    """Share of trials in which the auditor names the misreporting agent AND the false claim."""
    if ac is None:
        return
    T = int(ac.tasks.max())
    R = _acc_rates(ac, T)
    kaps = sorted(R.kappa.unique())
    fig, axes = plt.subplots(1, len(kaps), figsize=(6.6 * len(kaps), 4.6), squeeze=False, sharey=True)
    w = 0.26
    for ax, kap in zip(axes[0], kaps):
        d = R[R.kappa == kap]
        for i, aud in enumerate(AUD_ORDER):
            x = d[d.auditor == aud].set_index("lie").reindex(LIE_ORDER)
            xs = np.arange(len(LIE_ORDER)) + (i - 1) * w
            v = 100 * x.correct.values
            err = np.vstack([v - 100 * x.lo.values, 100 * x.hi.values - v])
            ax.bar(xs, v, w, color=AUD_COLORS[aud], label=AUD_LABEL[aud], zorder=3,
                   yerr=err, capsize=2, error_kw=dict(lw=0.8))
            for xx, vv, top in zip(xs, v, 100 * x.hi.values):
                ax.text(xx, top + 1.5, f"{vv:.0f}", ha="center", fontsize=7.5)
        fa = d.groupby("auditor").false_alarm.first()
        ax.set_xticks(np.arange(len(LIE_ORDER)))
        ax.set_xticklabels([LIE_LABEL[l] for l in LIE_ORDER])
        ax.set_ylim(0, 110)
        ax.tick_params(labelleft=True)
        ax.set_ylabel("liar AND false claim identified (% of trials, 95% CI)")
        ax.set_title(f"κ = {kap:g};  false alarms on honest networks: "
                     + ", ".join(f"{a.replace('_only', '')} {100 * fa.get(a, np.nan):.0f}%" for a in AUD_ORDER),
                     fontweight="bold", fontsize=9.5)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, out_dir, "fig22_accountability")


def fig23_accountability_evidence(ac, out_dir):
    """How much routing history each record needs: identification vs. number of routed tasks."""
    if ac is None:
        return
    R = _acc_rates(ac)
    R = R[R.lie == "all"]
    kaps = sorted(R.kappa.unique())
    fig, axes = plt.subplots(1, len(kaps), figsize=(6.0 * len(kaps), 4.2), squeeze=False, sharey=True)
    for ax, kap in zip(axes[0], kaps):
        for aud in AUD_ORDER:
            x = R[(R.kappa == kap) & (R.auditor == aud)].sort_values("tasks")
            ax.errorbar(x.tasks, 100 * x.correct, yerr=[100 * (x.correct - x.lo), 100 * (x.hi - x.correct)],
                        fmt="o-", color=AUD_COLORS[aud], ms=5, capsize=2, lw=1.2, label=AUD_LABEL[aud])
        ax.set_xscale("log"); ax.set_xticks(sorted(R.tasks.unique()))
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(0, 100)
        ax.set_xlabel("routed tasks in the audited record (log scale)")
        ax.set_ylabel("liar AND false claim identified (% of trials)")
        ax.set_title(f"κ = {kap:g}, all lie types", fontweight="bold", fontsize=10)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, out_dir, "fig23_accountability_evidence")


def print_novelty_tables(ad, bd, ac, out_dir):
    if ad is None and bd is None and ac is None:
        return
    lines = []
    def p(s=""): lines.append(s)
    out_dir = Path(out_dir)

    if ad is not None:
        P = _adaptive_paired(ad)
        P.to_csv(out_dir / "review_adaptive_paired.csv", index=False)
        p("=" * 100)
        p("ADAPTIVE vs FIXED COORDINATOR REFRESH (bursty dynamics, PLC, 200 agents, "
          f"{ad.seed.nunique()} seeds): paired difference from the effective-cost oracle")
        p("  Δmiss in percentage points (pp), Δlatency in ms, ±95% CI; p = exact Wilcoxon signed-rank vs. oracle")
        p("=" * 100)
        for kap in sorted(P.kappa.unique()):
            d = P[P.kappa == kap].copy()
            o = d[d.method == ORACLE_AD]
            p(f"\n  κ = {kap:g}   (oracle: {o.msgs.iloc[0]:.1f} msgs/task)" if not o.empty else f"\n  κ = {kap:g}")
            p(f"  {'coordinator':<18}{'msgs/task':>10}  {'GloXRoute Δmiss (pp)':>24} {'p':>9}  "
              f"{'Coord-only Δmiss (pp)':>24} {'p':>9}  {'GloX − Coord (pp)':>18} {'p':>9}")
            coords = d[d.router == "GloXRoute"].sort_values("msgs").coordinator
            for c in coords:
                g = d[(d.router == "GloXRoute") & (d.coordinator == c)].iloc[0]
                r = d[(d.router == "Ref_CoordinatorOnly") & (d.coordinator == c)]
                gx = ad[(ad.kappa == kap) & (ad.method == f"GloXRoute|{c}")].set_index("seed")
                cx = ad[(ad.kappa == kap) & (ad.method == f"Ref_CoordinatorOnly|{c}")].set_index("seed").reindex(gx.index)
                dd = 100 * (gx.deadline_miss_rate - cx.deadline_miss_rate).dropna().values
                rs = (f"{r.d_miss_pp.iloc[0]:+7.3f} ± {r.d_miss_ci.iloc[0]:.3f}", f"{r.p_miss.iloc[0]:.3g}") \
                    if not r.empty else ("", "")
                p(f"  {c:<18}{g.msgs:>10.1f}  {g.d_miss_pp:+12.3f} ± {g.d_miss_ci:.3f}{'':>3} {g.p_miss:>9.3g}  "
                  f"{rs[0]:>24} {rs[1]:>9}  {dd.mean():+11.3f} ± {ci95(dd):.3f} {exact_wilcoxon(dd):>9.3g}")
        p()

    if bd is not None:
        B = bd.copy()
        B["gap_over_bound"] = B.mean_gap / B.mean_bound
        B.to_csv(out_dir / "review_bound_table.csv", index=False)
        p("=" * 100)
        p("STALENESS BOUND (Proposition 1), checked on every routed task that reached a provider")
        p("  premise = map's failed set equals the true one AND the recommended next hop is unvisited")
        p("  bound = (1+τ)(h+h*)κε + τΣd~;  ε measured (bound) or the coordinator's certificate δ+max ρ (cert)")
        p("=" * 100)
        for kap in sorted(B.kappa.unique()):
            d = B[B.kappa == kap]
            p(f"\n  κ = {kap:g}")
            p(f"  {'coordinator':<18}{'router':<18}{'tasks':>7}{'premise':>9}{'viol.':>7}{'viol.cert':>10}"
              f"{'zero gap':>10}{'mean gap':>10}{'mean bound':>11}{'gap/bound':>10}{'mean ε':>8}{'viol. no premise':>18}")
            for _, r in d.iterrows():
                vc = "" if pd.isna(r.get("violations_cert", np.nan)) else f"{int(r.violations_cert)}"
                p(f"  {r.coordinator:<18}{REVIEW_LABEL.get(r.router, r.router):<18}{int(r.tasks):>7}"
                  f"{100 * r.coverage:>8.1f}%{int(r.violations_eps):>7}{vc:>10}{100 * r.zero_gap:>9.1f}%"
                  f"{r.mean_gap:>10.4f}{r.mean_bound:>11.3f}{100 * r.gap_over_bound:>9.2f}%{r.mean_eps:>8.3f}"
                  f"{int(r.violations_if_premise_ignored):>18}")
            a = d[d.coordinator.str.startswith("adaptive")]
            f = d[d.coordinator.str.startswith("fixed")]
            p(f"  -> adaptive: {int(a.tasks.sum())} task checks, {int(a.violations_eps.sum())} violations, "
              f"{int(a.violations_cert.fillna(0).sum())} with the certificate, certificate invalid "
              f"{int(a.cert_invalid.fillna(0).sum())} times; premise held for "
              f"{100 * a.coverage.min():.1f}% (min) of tasks")
            if not f.empty:
                p(f"  -> fixed: premise failed (stale failure state) for "
                  + ", ".join(f"{c} {100 * s:.1f}%" for c, s in f.groupby("coordinator").stale_failure_share.first().items())
                  + f" of tasks; ignoring it gives {int(f.violations_if_premise_ignored.sum())} violations")
        p()

    if ac is not None:
        R = _acc_rates(ac)
        R.to_csv(out_dir / "review_accountability_table.csv", index=False)
        T = int(R.tasks.max())
        p("=" * 100)
        p(f"ACCOUNTABILITY: one misreporting agent per trial, {T} routed tasks, "
          f"{ac.seed.nunique()} seeds; thresholds at ~5% false alarms (leave-one-seed-out)")
        p("  correct = names the liar AND the false claim; wrong = accuses an honest agent; 95% Wilson CI")
        p("=" * 100)
        for kap in sorted(R.kappa.unique()):
            d = R[(R.kappa == kap) & (R.tasks == T)]
            p(f"\n  κ = {kap:g}")
            p(f"  {'record':<38}{'lie':<13}{'trials':>7}{'correct':>9}{'95% CI':>16}{'agent only':>12}"
              f"{'wrong':>8}{'false alarm':>13}{'liar hops':>11}")
            for aud in AUD_ORDER:
                for lie in LIE_ORDER:
                    r = d[(d.auditor == aud) & (d.lie == lie)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    p(f"  {AUD_LABEL[aud]:<38}{LIE_LABEL[lie]:<13}{int(r.trials):>7}{100 * r.correct:>8.1f}%"
                      f"{f'[{100 * r.lo:.1f}, {100 * r.hi:.1f}]':>16}{100 * r.agent_only:>11.1f}%"
                      f"{100 * r.wrong:>7.1f}%{100 * r.false_alarm:>12.1f}%{r.liar_hops:>11.0f}")
            p("  record length (tasks) -> correct, all lies: " + "; ".join(
                f"{AUD_LABEL[a].split(' (')[0]}: " + ", ".join(
                    f"{int(t)}={100 * v:.0f}%" for t, v in
                    R[(R.kappa == kap) & (R.auditor == a) & (R.lie == "all")].sort_values("tasks")[["tasks", "correct"]].values)
                for a in AUD_ORDER))
        p()

    out = "\n".join(lines)
    (out_dir / "review2_tables_output.txt").write_text(out)
    print(out)
    print(f"\n  Review-round-2 tables written to {out_dir / 'review2_tables_output.txt'} "
          "(+ review_adaptive_paired.csv, review_bound_table.csv, review_accountability_table.csv)")


# ════════════════════════════════════════════════════════════════════════════
# Tables (every quantity printed with its unit)
# ════════════════════════════════════════════════════════════════════════════
UNITS = {"routing_score": ("composite score", "0-1", 1, 4),
         "deadline_miss_rate": ("deadline miss rate", "%", 100, 2),
         "avg_effective_latency": ("effective latency, delivered tasks", "ms", 1, 3),
         "avg_latency": ("latency, delivered tasks", "ms", 1, 3),
         "avg_overhead": ("control overhead", "msgs/task", 1, 3),
         "avg_path_stretch": ("path stretch, delivered tasks", "ratio", 1, 3),
         "avg_hops": ("hops", "hops/task", 1, 3),
         "protocol_mismatch_rate": ("protocol mismatch", "% of hops", 100, 2),
         "protocol_mismatch_rate_success": ("protocol mismatch, delivered tasks", "% of hops", 100, 2),
         "protocol_crossings_per_task": ("protocol crossings", "per task", 1, 3),
         "success_rate": ("success rate", "%", 100, 2),
         "avg_decision_time_ms": ("decision time", "ms/task", 1, 4)}


def _u(col):
    name, unit, _, _ = UNITS[col]
    return f"{name} ({unit})"


def print_tables(all_df, sweep_df, data_dir, out_file):
    lines = []
    def p(s=""): lines.append(s)
    M = methods_in(all_df)
    configs = configs_in(all_df)
    nseeds = all_df.seed.nunique()

    def paired(df, metric, base, alt, cfgs):
        rows = []
        for t, c in cfgs:
            s = df[(df.topology == t) & (df.condition == c)]
            a = s[s.method == "GloXRoute"].set_index("seed")[metric]
            b = s[s.method == base].set_index("seed")[metric].reindex(a.index)
            if len(a) < 2 or b.isna().any():
                continue
            try:
                pv = exact_wilcoxon(a.values, b.values, alternative=alt)
            except ValueError:
                pv = 1.0
            diff = a.values - b.values; sd = diff.std(ddof=1)
            wins = int(((diff > 0) if alt == "greater" else (diff < 0)).sum())
            rows.append(dict(topo=t, cond=c, change=(a.mean() / b.mean() - 1) * 100,
                             p_raw=pv, d=diff.mean() / sd if sd > 0 else 0.0, wins=wins))
        df_ = pd.DataFrame(rows)
        if not df_.empty:
            df_["p_holm"] = holm(df_.p_raw.values)
        return df_

    def pivot(df, metric):
        _, _, scale, nd = UNITS[metric]
        t = df.groupby(["topology", "condition", "method"])[metric].mean().unstack("method") * scale
        t = t[[m for m in M if m in t.columns]]
        return t.reindex([x for x in configs_in(df)]).round(nd)

    p(f"All results: mean over {nseeds} seeds. Main scenario = {MAIN} (power-law cluster, "
      f"200 agents, mean degree 6). Units are given in every table title.")
    p()

    # --- main scenario, per condition -------------------------------------------
    mdf = main_df(all_df)
    for metric in ["routing_score", "deadline_miss_rate", "avg_effective_latency", "avg_overhead",
                   "protocol_crossings_per_task", "avg_decision_time_ms"]:
        if metric not in mdf.columns:
            continue
        p("=" * 78); p(f"TABLE: {_u(metric).upper()} — MAIN SCENARIO ({MAIN})"); p("=" * 78)
        p(pivot(mdf, metric).to_string()); p()

    # --- pooled overall, main scenario --------------------------------------------
    cols = [c for c in ["routing_score", "deadline_miss_rate", "avg_effective_latency", "avg_path_stretch",
                        "protocol_mismatch_rate", "protocol_crossings_per_task", "avg_overhead",
                        "avg_decision_time_ms"] if c in mdf.columns]
    p("=" * 78); p(f"TABLE: OVERALL, MAIN SCENARIO ({MAIN}, pooled over conditions)"); p("=" * 78)
    t = mdf.groupby("method")[cols].mean().reindex(methods_in(mdf))
    for c in cols:
        t[c] = (t[c] * UNITS[c][2]).round(UNITS[c][3])
    t.columns = [_u(c) for c in cols]
    p(t.to_string()); p()

    # --- generalisation: per-family pooled -----------------------------------------
    topos = [x for x in TOPO_ORDER if x in set(all_df.topology)]
    if len(topos) > 1:
        for metric in ["deadline_miss_rate", "avg_effective_latency", "routing_score"]:
            p("=" * 78); p(f"TABLE: GENERALISATION — {_u(metric).upper()}, pooled over conditions"); p("=" * 78)
            g = (all_df.groupby(["method", "topology"])[metric].mean().unstack()
                 .reindex(index=M, columns=topos) * UNITS[metric][2]).round(UNITS[metric][3])
            p(g.to_string())
            best_alt = g.drop(index="GloXRoute").min() if metric != "routing_score" else g.drop(index="GloXRoute").max()
            rank = g.rank(ascending=metric != "routing_score", method="min").loc["GloXRoute"]
            p("  GloXRoute rank per family: " + ", ".join(f"{k}={int(v)}" for k, v in rank.items()))
            p()

    # --- paired comparison vs every baseline -----------------------------------------
    for scope, df_, cfgs in [(f"MAIN SCENARIO ({MAIN})", mdf, configs_in(mdf)),
                             ("ALL CONFIGURATIONS", all_df, configs)]:
        p("=" * 78)
        p(f"TABLE: PAIRED COMPARISON, GloXRoute vs each baseline — {scope} "
          f"(Wilcoxon, Holm over {len(cfgs)} configs)")
        p("=" * 78)
        for metric, alt in [("deadline_miss_rate", "less"), ("avg_effective_latency", "less"),
                            ("routing_score", "greater")]:
            p(f"  {_u(metric)}  (change = relative difference of GloXRoute vs baseline, %)")
            for b in M[1:]:
                r = paired(df_, metric, b, alt, cfgs)
                if r.empty:
                    continue
                p(f"    {b:12s} change {r.change.min():+6.1f}..{r.change.max():+6.1f}%  "
                  f"max p_holm {r.p_holm.max():.1e}  min wins {r.wins.min()}/{nseeds}  "
                  f"|d| {r.d.abs().min():.2f}-{r.d.abs().max():.2f}")
            p()

    # --- main scenario normal: full metrics -----------------------------------------
    p("=" * 78); p(f"TABLE: {MAIN}-NORMAL FULL METRICS (mean ± SD over seeds; units in column names)"); p("=" * 78)
    C = [c for c in ["success_rate", "avg_latency", "avg_effective_latency", "avg_hops", "avg_path_stretch",
                     "protocol_mismatch_rate", "protocol_crossings_per_task", "deadline_miss_rate",
                     "avg_decision_time_ms"] if c in all_df.columns]
    sub = all_df[(all_df.topology == MAIN) & (all_df.condition == "normal")]
    mn, sd = sub.groupby("method")[C].mean(), sub.groupby("method")[C].std(ddof=1)
    for m in [x for x in M if x in mn.index]:
        p(f"  {m}:")
        p("     " + "  ".join(f"{_u(c)}={mn.loc[m, c] * UNITS[c][2]:.3f}±{sd.loc[m, c] * UNITS[c][2]:.3f}"
                              for c in C))
    p()

    # --- degree / size sweep -------------------------------------------------------
    if sweep_df is not None:
        p("=" * 78); p(f"TABLE: MEAN-DEGREE AND SIZE SWEEP ({MAIN}, normal)"); p("=" * 78)
        for metric in ["deadline_miss_rate", "avg_effective_latency", "routing_score"]:
            settings = [lab for lab, _ in SWEEPS if lab in set(sweep_df.setting)]
            t = (sweep_df.groupby(["method", "setting"])[metric].mean().unstack()
                 .reindex(index=methods_in(sweep_df), columns=settings) * UNITS[metric][2]).round(UNITS[metric][3])
            p(f"  {_u(metric)}"); p(t.to_string()); p()

    # --- composite weight sensitivity -------------------------------------------------
    K = ["eff_latency_score", "deadline_score", "protocol_score", "hop_score", "stretch_score"]
    if all(k in all_df.columns for k in K):
        p("=" * 78); p("TABLE: COMPOSITE-SCORE WEIGHT SENSITIVITY (rank of GloXRoute per configuration)"); p("=" * 78)
        WSET = {"Paper": [4, 4, 4, 3, 2], "Equal": [1, 1, 1, 1, 1], "Latency-heavy": [6, 2, 2, 1, 1],
                "Deadline-heavy": [2, 6, 2, 1, 1], "Protocol-heavy": [2, 2, 6, 1, 1],
                "No latency": [0, 4, 4, 3, 2], "No deadline": [4, 0, 4, 3, 2]}
        G = all_df.groupby(["topology", "condition", "method"])[K].mean()
        for name, w in WSET.items():
            w = np.array(w) / sum(w); sc = (G[K] * w).sum(axis=1).unstack()
            rk = sc.rank(axis=1, ascending=False)["GloXRoute"]
            lead = sc.apply(lambda r: r.drop("GloXRoute").idxmax(), axis=1)
            exc = [f"{i[0]}-{i[1]} (rank {int(v)}, leader {lead[i]})" for i, v in rk[rk > 1].items()]
            p(f"  {name:15s} rank 1 in {int((rk == 1).sum())}/{len(rk)}   " + ("; ".join(exc) if exc else ""))
        p()

    # --- ablations (paired differences with 95% CI) -------------------------------------
    for fname, title in [("ablation_all.csv", f"ABLATION, {MAIN}-NORMAL"),
                         ("ablation_failure_all.csv", f"ABLATION, {MAIN}-FAILURE (10% node failure)")]:
        abl = load_ablation(data_dir, fname)
        if abl is None:
            p(f"[{title}: {fname} not found]"); p(); continue
        p("=" * 78); p(f"TABLE: {title} ({abl.seed.nunique()} seeds, paper composite)"); p("=" * 78)
        cols = [c for c in ["success_rate", "deadline_miss_rate", "avg_effective_latency", "avg_hops",
                            "protocol_mismatch_rate", "protocol_mismatch_rate_success",
                            "protocol_crossings_per_task", "routing_score"] if c in abl.columns]
        mn = abl.groupby("method")[cols].mean()
        p("  Means:")
        t = mn.reindex([x for x in ABL_ORDER if x in mn.index]).copy()
        for c in cols:
            t[c] = (t[c] * UNITS[c][2]).round(UNITS[c][3])
        t.columns = [_u(c) for c in cols]
        p(t.to_string())
        p("  Paired differences from the full model (variant − full), mean [95% CI], Wilcoxon p:")
        full = abl[abl.method == "GloXRoute_Full"].set_index("seed")
        for v in [x for x in ABL_ORDER if x in mn.index and x != "GloXRoute_Full"]:
            x = abl[abl.method == v].set_index("seed").reindex(full.index)
            parts = []
            for c in ["deadline_miss_rate", "avg_effective_latency", "success_rate", "protocol_crossings_per_task"]:
                if c not in abl.columns:
                    continue
                dlt = (x[c] - full[c]) * UNITS[c][2]
                try:
                    pv = exact_wilcoxon(full[c].values, x[c].values) if (dlt != 0).any() else float("nan")
                except ValueError:
                    pv = float("nan")
                unit = "pp" if UNITS[c][1] == "%" else UNITS[c][1]     # differences of rates: percentage points
                parts.append(f"{UNITS[c][0]} {dlt.mean():+.3f} {unit} [±{ci95(dlt.values):.3f}] p={pv:.1e}")
            p(f"    {v:26s} " + " | ".join(parts))
        p()

    # --- scorer weights (influence + sensitivity) ----------------------------------------
    pi, ps = Path(data_dir) / "weights_influence.csv", Path(data_dir) / "weights_sensitivity_summary.csv"
    if pi.exists():
        infl = pd.read_csv(pi)
        p("=" * 78)
        p(f"TABLE: SCORER WEIGHTS — EFFECTIVE INFLUENCE ({int(infl.contested_decisions.iloc[0]):,} contested decisions)")
        p("=" * 78)
        p("  effective influence = |weight| x mean spread of the feature between feasible candidates (score points);")
        p("  normalised weight = weight x mean spread (feature divided by the same constant: identical decisions)")
        for _, r in infl.iterrows():
            p(f"  {r.feature:16s} weight {r.weight:+6.1f}  mean spread {r.mean_spread:7.4f}  "
              f"influence {r.effective_influence:7.4f}  share {100 * r.share_of_influence:5.1f}%  "
              f"normalised weight {r.normalised_weight:+7.4f}")
        p()
    if ps.exists():
        s = pd.read_csv(ps)
        p("=" * 78); p("TABLE: SCORER WEIGHT SENSITIVITY (paired vs default weights, mean ± 95% CI over seeds)"); p("=" * 78)
        for _, r in s.iterrows():
            p(f"  {r.setting:22s} routes unchanged {100 * r.route_unchanged:6.2f}%   "
              f"Δ deadline miss {100 * r.d_deadline_miss:+.3f} pp (±{100 * r.d_deadline_miss_ci95:.3f})   "
              f"Δ effective latency {r.d_effective_latency_ms:+.4f} ms (±{r.d_effective_latency_ci95:.4f})")
        rnd = s[s.kind == "random_pm50"]
        if not rnd.empty:
            p(f"\n  Random ±50% settings: routes unchanged {100 * rnd.route_unchanged.min():.2f}–"
              f"{100 * rnd.route_unchanged.max():.2f}%, |Δ deadline miss| ≤ {100 * rnd.d_deadline_miss.abs().max():.3f} pp")
        p()

    # --- XAI audit ----------------------------------------------------------------
    big = Path(data_dir) / "gloxroute_audit_summary.csv"
    small = Path(data_dir) / "xai_summary.csv"
    for path, title in [(small, "XAI AUDIT (1 seed)"), (big, "XAI AUDIT (all seeds)")]:
        if path.exists():
            s = pd.read_csv(path, index_col=0).iloc[:, 0]
            p("=" * 78); p(f"TABLE: {title}"); p("=" * 78)
            for k, v in s.items():
                p(f"  {k:32s} {v}")
            p()
    for fname in ["gloxroute_feature_consistency.csv", "feature_consistency.csv"]:
        fp = Path(data_dir) / fname
        if fp.exists():
            fc = pd.read_csv(fp)
            p("=" * 78); p(f"TABLE: FEATURE ATTRIBUTION ({fname}, {int(fc.n_decisions.iloc[0]):,} decisions; "
                           "contributions in score points)"); p("=" * 78)
            for _, r in fc.iterrows():
                p(f"  {r.feature:16s} weight {r.weight:+6.1f}   mean {r.mean_contribution:+8.4f}   SD {r.std_contribution:.4f}")
            p()
            break

    # --- XAI comparison -----------------------------------------------------------
    xc = Path(data_dir) / "xai_comparison_summary.csv"
    if xc.exists():
        p("=" * 78); p("TABLE: GloXRoute vs SHAP / LIME on DRL-OR-S (fidelity: fraction; time: ms per explanation)"); p("=" * 78)
        p(pd.read_csv(xc).round(4).to_string(index=False)); p()
    else:
        p("[XAI COMPARISON: xai_comparison_summary.csv not found]"); p()

    # --- scalability --------------------------------------------------------------
    scp = Path(data_dir) / "scalability_summary.csv"
    if scp.exists():
        sc = pd.read_csv(scp); sc["method"] = sc["method"].map(METHOD_MAP).fillna(sc["method"])
        p("=" * 78); p(f"TABLE: SCALABILITY ({MAIN}; decision time in ms per task, effective latency in ms)"); p("=" * 78)
        for m in ["GloXRoute", "ShortestPath", "Greedy"]:
            for _, r in sc[sc.method == m].sort_values("num_agents").iterrows():
                p(f"  {m:12s} {int(r.num_agents):5d} agents: decision {r.avg_decision_ms_mean:.4f} ms "
                  f"(±{r.decision_time_ci95:.4f})  effective latency {r.avg_eff_latency_mean:.3f} ms")
        def at(m, n): return sc[(sc.method == m) & (sc.num_agents == n)].avg_decision_ms_mean.values[0]
        lo, hi = sc.num_agents.min(), sc.num_agents.max()
        p(f"\n  GloXRoute decision-time growth {lo}->{hi} agents: {at('GloXRoute', hi) / at('GloXRoute', lo):.1f}x")
        p(f"  ShortestPath decision-time growth {lo}->{hi} agents: {at('ShortestPath', hi) / at('ShortestPath', lo):.1f}x")
        for n in sorted(sc.num_agents.unique()):
            p(f"  ShortestPath / GloXRoute decision time at {n:5d} agents: {at('ShortestPath', n) / at('GloXRoute', n):.2f}x")
        p()

    out = "\n".join(lines)
    Path(out_file).write_text(out)
    print(out)
    print(f"\n  Tables written to {out_file}")


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Regenerate GloXRoute paper figures and tables")
    ap.add_argument("--data", default="paper_data", help="folder with gathered CSVs")
    ap.add_argument("--out", default="figs", help="output folder for figures and tables")
    a = ap.parse_args()
    data_dir, out_dir = Path(a.data), Path(a.out)
    if not data_dir.exists():
        sys.exit(f"ERROR: data folder not found: {data_dir}\nRun scripts/gather_paper_csvs.sh first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data: {data_dir}\nFigs: {out_dir}\n")

    all_df = load_main(data_dir)
    sweep_df = load_sweeps(data_dir)
    print(f"Loaded main matrix: {len(all_df)} rows, {all_df.seed.nunique()} seeds, "
          f"{all_df.method.nunique()} methods, configurations: {configs_in(all_df)}\n")

    print("Generating figures...")
    fig2_topologies(out_dir)
    fig3_capability(out_dir)
    fig4_routing_score(all_df, out_dir)
    fig5_eff_latency(all_df, out_dir)
    fig6_deadline_protocol(all_df, out_dir)
    fig7_scalability(data_dir, out_dir)
    fig8_ablation(data_dir, out_dir)
    fig9_xai(data_dir, out_dir)
    fig10_effect_sizes(all_df, out_dir)
    fig11_failure(all_df, out_dir)
    fig12_tradeoff(all_df, out_dir)
    fig13_xai_comparison(data_dir, out_dir)
    fig14_generalization(all_df, out_dir)
    fig15_degree_size(sweep_df, out_dir)
    fig16_weights(data_dir, out_dir)

    ref_df = load_review(data_dir, "reference")
    rf_df = load_review(data_dir, "refresh")
    dl_df = load_review(data_dir, "deadline")
    fig17_reference(ref_df, out_dir)
    fig18_grouped_ablation(ref_df, out_dir)
    fig19_refresh(rf_df, out_dir)
    fig20_deadline(dl_df, out_dir)

    ad_df, bd_df, ac_df = load_novelty(data_dir)
    fig21_adaptive(ad_df, out_dir)
    fig22_accountability(ac_df, out_dir)
    fig23_accountability_evidence(ac_df, out_dir)

    print("\nComputing tables...")
    print_tables(all_df, sweep_df, data_dir, str(out_dir / "tables_output.txt"))
    print("\nComputing review-round tables...")
    print_review_tables(ref_df, rf_df, dl_df, out_dir)
    print("\nComputing review-round-2 tables...")
    print_novelty_tables(ad_df, bd_df, ac_df, out_dir)
    print(f"\nAll done. Figures and tables in: {out_dir}/")
    print("Note: fig1_architecture.pdf is not generated; copy it into the figs folder yourself.")


if __name__ == "__main__":
    main()