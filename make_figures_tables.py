#!/usr/bin/env python3
"""
make_figures_tables.py
======================
Regenerates every data figure of the GloXRoute paper and writes all result
tables, from the paper_data/ folder produced by scripts/gather_paper_csvs.sh.

Usage
-----
    python make_figures_tables.py                       # ./paper_data -> ./figs
    python make_figures_tables.py --data paper_data --out figs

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

Tables
------
    <out>/tables_output.txt      (every quantity is printed with its unit)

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
                pv = stats.wilcoxon(a.values, b.values, alternative=alt).pvalue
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
                    pv = stats.wilcoxon(full[c].values, x[c].values).pvalue if (dlt != 0).any() else float("nan")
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

    print("\nComputing tables...")
    print_tables(all_df, sweep_df, data_dir, str(out_dir / "tables_output.txt"))
    print(f"\nAll done. Figures and tables in: {out_dir}/")
    print("Note: fig1_architecture.pdf is not generated; copy it into the figs folder yourself.")


if __name__ == "__main__":
    main()
