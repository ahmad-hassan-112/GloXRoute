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

Figures (PDF + PNG)
-------------------
    fig1_architecture.pdf        -- architecture diagram (NOT generated here)
    fig2_topologies              -- example topologies + degree histograms
    fig3_capability              -- Zipf capability assignment
    fig4_routing_score           -- composite score, all methods x 9 configurations
    fig5_eff_latency             -- effective latency, all methods x 9 configurations
    fig6_deadline_protocol       -- pooled deadline miss + protocol mismatch
    fig7_scalability             -- decision time + effective latency vs. network size
    fig8_ablation                -- component ablation (BA-normal, and BA-failure if available)
    fig9_xai                     -- GloXRoute feature attribution
    fig10_effect_sizes           -- Cohen's d and seed wins vs. every baseline
    fig11_failure                -- normal vs. 10% node failure (stretch, effective latency)
    fig12_tradeoff               -- deadline miss vs. control overhead / decision time
    fig13_xai_comparison         -- GloXRoute vs. SHAP/LIME on DRL-OR-S (if available)

Tables
------
    <out>/tables_output.txt

All composite scores use the paper formula (weights 4:4:4:3:2 over effective
latency, deadline, protocol, hops and stretch; overhead excluded).
Optional inputs (BA-failure ablation, XAI comparison) are skipped with a
warning when their CSVs are not in the data folder.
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
}
METHOD_ORDER = ["GloXRoute", "DRL-OR-S", "AgentNet", "BiRouter", "ShortestPath",
                "Centralized", "SAW", "TOPSIS", "Greedy"]
METHOD_MAP = {
    "HybridXAI_HeuristicCoord": "GloXRoute", "DRLOR_S": "DRL-OR-S",
    "AgentNetStyle": "AgentNet", "BiRouterStyle": "BiRouter",
    "SAW_MADM": "SAW", "TOPSIS_MADM": "TOPSIS", "DecentralizedGreedy": "Greedy",
    "Centralized": "Centralized", "ShortestPath": "ShortestPath",
}
TOPO_ORDER = ["BA", "WS", "ER"]
COND_ORDER = ["normal", "congestion", "failure"]
CONFIGS = [(t, c) for t in TOPO_ORDER for c in COND_ORDER]

ABL_ORDER = ["GloXRoute_Full", "Ablation_NoGlobal", "Ablation_NoCostTerm",
             "Ablation_NoDeadlineBudget", "Ablation_NoCapability", "Ablation_NoLoad",
             "Ablation_NoProtocol", "Ablation_NoReliability"]
ABL_LABEL = {"GloXRoute_Full": "Full", "Ablation_NoGlobal": "− global\ncoord.",
             "Ablation_NoCostTerm": "− cost\nterm", "Ablation_NoDeadlineBudget": "− deadline\nbudget",
             "Ablation_NoCapability": "− capab.", "Ablation_NoLoad": "− load",
             "Ablation_NoProtocol": "− protocol", "Ablation_NoReliability": "− reliab."}
ABL_COLORS = ["#1F4E79", "#C00000", "#E65100"] + ["#6B8BA4"] * 5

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


def save(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(Path(out_dir) / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


def load_main(data_dir):
    """Load and merge the 9 topology x condition result files."""
    frames = []
    for t, c in CONFIGS:
        path = Path(data_dir) / f"{t.lower()}_{c}_multiseed_all.csv"
        if not path.exists():
            print(f"  WARNING: missing {path}"); continue
        df = pd.read_csv(path)
        df["method"] = df["method"].map(METHOD_MAP).fillna(df["method"])
        df["topology"], df["condition"] = t, c
        frames.append(df)
    if not frames:
        sys.exit("ERROR: no main-matrix CSVs found")
    return pd.concat(frames, ignore_index=True)


def load_ablation(data_dir, fname):
    path = Path(data_dir) / fname
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d["routing_score"] = composite(d)          # always the paper formula
    return d


# ════════════════════════════════════════════════════════════════════════════
# Figure 2 – main scenario topology (plc) + five generalisation topologies
# ════════════════════════════════════════════════════════════════════════════
def fig2_topologies(out_dir):
    try:
        import networkx as nx
    except ImportError:
        print("  skipping fig2 — networkx not installed"); return

    n, d, seed = 100, 6, 42          # same size and mean degree for every family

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
# Figure 3 – capability distribution
# ════════════════════════════════════════════════════════════════════════════
def fig3_capability(out_dir):
    caps = ["search", "reasoning", "coding", "math", "planning", "translation", "vision", "storage"]
    counts = [52, 19, 10, 7, 5, 3, 2, 2]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(caps, counts, color=["#C00000"] + ["#1F4E79"] * 7, edgecolor="white", zorder=3)
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, str(n),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("agents providing capability")
    ax.set_title("Zipf capability assignment ($\\alpha=1.5$), 100 agents", fontweight="bold")
    ax.set_ylim(0, 62)
    fig.tight_layout()
    save(fig, out_dir, "fig3_capability")


# ════════════════════════════════════════════════════════════════════════════
# Figures 4 & 5 – composite score and effective latency per configuration
# ════════════════════════════════════════════════════════════════════════════
def _grouped(all_df, metric, ylabel, name, out_dir, zoom):
    means = all_df.groupby(["topology", "condition", "method"])[metric].mean()
    x = np.arange(len(CONFIGS)); width = 0.8 / len(METHOD_ORDER)
    fig, ax = plt.subplots(figsize=(13, 5))
    vals_all = []
    for j, m in enumerate(METHOD_ORDER):
        v = [means.get((t, c, m), np.nan) for t, c in CONFIGS]
        vals_all += [z for z in v if not np.isnan(z)]
        ax.bar(x + j * width - 0.4 + width / 2, v, width=width * 0.9, color=COLORS[m],
               label=m, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{t}\n{c}" for t, c in CONFIGS], fontsize=9)
    ax.set_xlim(-0.5, len(CONFIGS) - 0.5)
    for i in [2.5, 5.5]:
        ax.axvline(i, color="0.6", lw=0.8, ls=":")
    if zoom and vals_all:
        lo, hi = min(vals_all), max(vals_all); pad = (hi - lo) * 0.15 or hi * 0.1
        ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.set_ylabel(ylabel)
    ax.legend(ncol=9, fontsize=8, loc="upper left", framealpha=0.9, edgecolor="0.8")
    fig.tight_layout()
    save(fig, out_dir, name)


def fig4_routing_score(all_df, out_dir):
    _grouped(all_df, "routing_score", "composite routing score", "fig4_routing_score", out_dir, zoom=True)


def fig5_eff_latency(all_df, out_dir):
    _grouped(all_df, "avg_effective_latency", "effective latency", "fig5_eff_latency", out_dir, zoom=False)


# ════════════════════════════════════════════════════════════════════════════
# Figure 6 – pooled deadline miss and protocol mismatch
# ════════════════════════════════════════════════════════════════════════════
def fig6_deadline_protocol(all_df, out_dir):
    order = [m for m in METHOD_ORDER if m in set(all_df.method)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel, title in [
            (axes[0], "deadline_miss_rate", "fraction of tasks", "Deadline miss rate"),
            (axes[1], "protocol_mismatch_rate", "fraction of hops", "Protocol mismatch rate")]:
        d = all_df.groupby("method")[metric].mean()[order]
        bars = ax.bar(range(len(order)), d.values, color=[COLORS[m] for m in order],
                      edgecolor="white", zorder=3)
        for b, v in zip(bars, d.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold"); ax.set_ylim(0, d.max() * 1.15)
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
    methods = ["GloXRoute", "ShortestPath", "Greedy"]
    marker = {"GloXRoute": "o", "ShortestPath": "s", "Greedy": "^"}
    agents = sorted(sc.num_agents.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for m in methods:
        s = sc[sc.method == m].set_index("num_agents")
        ax.errorbar(agents, s.avg_decision_ms_mean.reindex(agents), yerr=s.decision_time_ci95.reindex(agents),
                    label=m, color=COLORS[m], marker=marker[m], lw=2, ms=7, capsize=4)
    g = sc[(sc.method == "GloXRoute") & (sc.num_agents == max(agents))].avg_decision_ms_mean.values[0]
    s_ = sc[(sc.method == "ShortestPath") & (sc.num_agents == max(agents))].avg_decision_ms_mean.values[0]
    ax.annotate(f"{s_ / g:.1f}×\nfaster", xy=(max(agents), g), xytext=(280, g * 3.5),
                arrowprops=dict(arrowstyle="->", color="#C00000", lw=1.5),
                color="#C00000", fontsize=11, fontweight="bold")
    for a_ in axes:
        a_.set_xscale("log"); a_.set_xticks(agents); a_.set_xticks([], minor=True)
        a_.xaxis.set_major_formatter(mticker.FixedFormatter([str(a) for a in agents]))
        a_.set_xlabel("number of agents")
    ax.set_yscale("log"); ax.set_ylabel("decision time (ms)")
    ax.set_title("(a) Per-decision computation time", fontweight="bold"); ax.legend()
    ax = axes[1]
    for m in methods:
        s = sc[sc.method == m].set_index("num_agents")
        y = s.avg_eff_latency_mean.reindex(agents)
        if m == "Greedy":
            ax.plot(agents, y, color=COLORS[m], marker=marker[m], lw=1.5, ms=6, ls="--",
                    label=m + " (high variance)")
        else:
            ci = s.avg_eff_latency_std.reindex(agents) * 1.96 / np.sqrt(10)
            ax.errorbar(agents, y, yerr=ci, label=m, color=COLORS[m], marker=marker[m], lw=2, ms=7, capsize=4)
    ax.set_ylabel("effective latency"); ax.set_ylim(8, 28)
    ax.set_title("(b) Routing quality vs. scale", fontweight="bold"); ax.legend(fontsize=10)
    fig.tight_layout(pad=2.0)
    save(fig, out_dir, "fig7_scalability")


# ════════════════════════════════════════════════════════════════════════════
# Figure 8 – ablation (BA-normal; adds a BA-failure row when available)
# ════════════════════════════════════════════════════════════════════════════
def fig8_ablation(data_dir, out_dir):
    rows = [(load_ablation(data_dir, "ablation_all.csv"), "BA-normal"),
            (load_ablation(data_dir, "ablation_failure_all.csv"), "BA-failure")]
    rows = [(d, lab) for d, lab in rows if d is not None]
    if not rows:
        print("  WARNING: no ablation CSVs found"); return
    panels = [("routing_score", "Composite score"), ("deadline_miss_rate", "Deadline miss rate"),
              ("avg_effective_latency", "Effective latency"), ("success_rate", "Success rate")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(15, 3.9 * len(rows)), squeeze=False)
    for r, (d, lab) in enumerate(rows):
        order = [v for v in ABL_ORDER if v in set(d.method)]
        g = d.groupby("method")
        for c, (m, title) in enumerate(panels):
            ax = axes[r][c]
            ax.bar(range(len(order)), [g[m].mean()[v] for v in order],
                   yerr=[g[m].std()[v] for v in order], color=ABL_COLORS[:len(order)],
                   capsize=3, edgecolor="black", linewidth=0.4)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([ABL_LABEL[v] for v in order], fontsize=8, rotation=35, ha="right")
            ax.set_title(f"{title}" + (f" ({lab})" if len(rows) > 1 else ""), fontweight="bold")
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
    ax.set_xlabel("mean weighted contribution to decision")
    ax.set_title(f"Feature attribution ({n:,} decisions)", fontweight="bold")
    fig.tight_layout()
    save(fig, out_dir, "fig9_xai")
    print(f"    (source: {fname})")


# ════════════════════════════════════════════════════════════════════════════
# Figure 10 – effect sizes vs. every baseline
# ════════════════════════════════════════════════════════════════════════════
def fig10_effect_sizes(all_df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (metric, title) in zip(axes, [("deadline_miss_rate", "(a) Deadline miss rate"),
                                          ("avg_effective_latency", "(b) Effective latency")]):
        M = np.zeros((8, 9)); W = np.zeros((8, 9), int)
        for j, (t, c) in enumerate(CONFIGS):
            s = all_df[(all_df.topology == t) & (all_df.condition == c)]
            g = s[s.method == "GloXRoute"].sort_values("seed")[metric].values
            for i, b in enumerate(METHOD_ORDER[1:]):
                diff = s[s.method == b].sort_values("seed")[metric].values - g   # >0: GloXRoute better
                M[i, j] = diff.mean() / diff.std(ddof=1); W[i, j] = int((diff > 0).sum())
        im = ax.imshow(np.clip(M, 0, 10), cmap="Blues", vmin=0, vmax=10, aspect="auto")
        for i in range(8):
            for j in range(9):
                ax.text(j, i, f"{M[i, j]:.1f}\n{W[i, j]}/20", ha="center", va="center", fontsize=7.5,
                        color="white" if M[i, j] > 5.5 else "black")
        ax.set_xticks(range(9))
        ax.set_xticklabels([f"{t}-{c[:4]}" for t, c in CONFIGS], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(8)); ax.set_yticklabels(METHOD_ORDER[1:], fontsize=9)
        ax.grid(False); ax.set_title(title, fontweight="bold")
    axes[1].set_yticklabels([]); fig.subplots_adjust(wspace=0.05)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Cohen's d in favour of GloXRoute (clipped at 10)")
    save(fig, out_dir, "fig10_effect_sizes")


# ════════════════════════════════════════════════════════════════════════════
# Figure 11 – normal vs. node failure
# ════════════════════════════════════════════════════════════════════════════
def fig11_failure(all_df, out_dir):
    P = all_df.groupby(["condition", "method"])[["avg_path_stretch", "avg_effective_latency"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    x = np.arange(len(METHOD_ORDER)); w = 0.38
    for ax, (m, lab) in zip(axes, [("avg_path_stretch", "(a) Path stretch"),
                                   ("avg_effective_latency", "(b) Effective latency")]):
        n = [P.loc[("normal", k), m] for k in METHOD_ORDER]
        f = [P.loc[("failure", k), m] for k in METHOD_ORDER]
        ax.bar(x - w / 2, n, w, color=[COLORS[k] for k in METHOD_ORDER], alpha=0.45,
               edgecolor="black", linewidth=0.5, label="normal")
        ax.bar(x + w / 2, f, w, color=[COLORS[k] for k in METHOD_ORDER], edgecolor="black",
               linewidth=0.5, hatch="//", label="10% node failure")
        for i, (a, b) in enumerate(zip(n, f)):
            ax.text(i + w / 2, b, f"{(b / a - 1) * 100:+.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=25, ha="right", fontsize=9)
        ax.set_title(lab, fontweight="bold"); ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, out_dir, "fig11_failure")


# ════════════════════════════════════════════════════════════════════════════
# Figure 12 – quality vs. cost trade-off
# ════════════════════════════════════════════════════════════════════════════
def _pareto_front(points):
    front = [k for k, (x, y) in points.items()
             if not any(x2 <= x and y2 <= y and (x2 < x or y2 < y)
                        for k2, (x2, y2) in points.items() if k2 != k)]
    return sorted(front, key=lambda k: points[k][0])


def fig12_tradeoff(all_df, out_dir):
    Q = all_df.groupby("method")[["deadline_miss_rate", "avg_overhead", "avg_decision_time_ms"]].mean()
    offsets = {"GloXRoute": (8, -14), "DRL-OR-S": (8, 4), "SAW": (-4, -17),
               "BiRouter": (6, 5), "Centralized": (6, 5), "ShortestPath": (6, -12)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (m, lab, xl) in zip(axes, [
            ("avg_overhead", "(a) Quality vs. control overhead", "control messages per task (log)"),
            ("avg_decision_time_ms", "(b) Quality vs. per-decision cost", "decision time, ms (log)")]):
        pts = {k: (Q.loc[k, m], Q.loc[k, "deadline_miss_rate"]) for k in METHOD_ORDER}
        gx, gy = pts["GloXRoute"]; xmax = max(x for x, _ in pts.values()) * 3
        ax.fill_between([gx, xmax], gy, 0.65, color="#1F4E79", alpha=0.07, zorder=0)
        ax.text(xmax / 1.15, 0.63, "dominated by\nGloXRoute", ha="right", va="top",
                fontsize=9, color="#1F4E79", style="italic")
        front = _pareto_front(pts)
        ax.step([pts[k][0] for k in front], [pts[k][1] for k in front], where="post",
                color="black", lw=1.2, ls="--", zorder=1, label="Pareto front")
        for k in METHOD_ORDER:
            star = k == "GloXRoute"
            ax.scatter(*pts[k], s=280 if star else 110, color=COLORS[k], edgecolor="black",
                       zorder=3, marker="*" if star else "o")
            ax.annotate(k, pts[k], xytext=offsets.get(k, (6, 5)), textcoords="offset points",
                        fontsize=9, fontweight="bold" if star else "normal")
        ax.set_xscale("log"); ax.set_xlim(right=xmax); ax.set_ylim(0.1, 0.65)
        ax.set_xlabel(xl); ax.set_ylabel("deadline miss rate (pooled)")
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
            ("decision_fidelity", "(a) Decision fidelity", False),
            ("stability_spearman", "(b) Stability (Spearman, repeated runs)", False),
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
# Tables
# ════════════════════════════════════════════════════════════════════════════
def print_tables(all_df, data_dir, out_file):
    lines = []
    def p(s=""): lines.append(s)
    M = METHOD_ORDER

    def paired(metric, base, alt):
        rows = []
        for t, c in CONFIGS:
            s = all_df[(all_df.topology == t) & (all_df.condition == c)]
            a = s[s.method == "GloXRoute"].sort_values("seed")[metric].values
            b = s[s.method == base].sort_values("seed")[metric].values
            if len(a) < 2:
                continue
            pv = stats.wilcoxon(a, b, alternative=alt).pvalue
            diff = a - b; sd = diff.std(ddof=1)
            wins = int(((diff > 0) if alt == "greater" else (diff < 0)).sum())
            rows.append(dict(topo=t, cond=c, G=a.mean(), B=b.mean(), change=(a.mean() / b.mean() - 1) * 100,
                             p_raw=pv, d=diff.mean() / sd if sd > 0 else 0.0, wins=wins))
        df = pd.DataFrame(rows); df["p_holm"] = holm(df.p_raw.values)
        return df

    def pivot(metric, nd):
        t = all_df.groupby(["topology", "condition", "method"])[metric].mean().unstack("method")
        t = t[[m for m in M if m in t.columns]]
        t = t.reindex([(a, b) for a, b in CONFIGS])
        return t.round(nd)

    # --- per-configuration tables ------------------------------------------------
    for title, metric, nd in [("COMPOSITE ROUTING SCORE", "routing_score", 4),
                              ("DEADLINE MISS RATE", "deadline_miss_rate", 4),
                              ("EFFECTIVE LATENCY", "avg_effective_latency", 3),
                              ("CONTROL OVERHEAD (msgs/task)", "avg_overhead", 3)]:
        p("=" * 78); p(f"TABLE: {title} (means over 20 seeds)"); p("=" * 78)
        p(pivot(metric, nd).to_string()); p()

    # --- pooled overall ----------------------------------------------------------
    p("=" * 78); p("TABLE: OVERALL (pooled over all configurations)"); p("=" * 78)
    cols = ["routing_score", "deadline_miss_rate", "avg_effective_latency", "avg_path_stretch",
            "protocol_mismatch_rate", "avg_overhead", "avg_decision_time_ms"]
    p(all_df.groupby("method")[cols].mean().reindex(M).round(4).to_string()); p()

    # --- paired comparison vs every baseline -------------------------------------
    p("=" * 78); p("TABLE: PAIRED COMPARISON, GloXRoute vs each baseline (Holm over 9 configs)"); p("=" * 78)
    for metric, alt in [("deadline_miss_rate", "less"), ("avg_effective_latency", "less"),
                        ("routing_score", "greater")]:
        p(f"  {metric}")
        for b in M[1:]:
            r = paired(metric, b, alt)
            p(f"    {b:12s} change {r.change.min():+6.1f}..{r.change.max():+6.1f}%  "
              f"max p_holm {r.p_holm.max():.1e}  min wins {r.wins.min()}/20  "
              f"|d| {r.d.abs().min():.2f}-{r.d.abs().max():.2f}")
        p()

    # --- BA-normal full metrics ---------------------------------------------------
    p("=" * 78); p("TABLE: BA-NORMAL FULL METRICS (mean ± SD, 20 seeds)"); p("=" * 78)
    C = ["success_rate", "avg_latency", "avg_effective_latency", "avg_hops", "avg_path_stretch",
         "protocol_mismatch_rate", "deadline_miss_rate", "avg_decision_time_ms"]
    sub = all_df[(all_df.topology == "BA") & (all_df.condition == "normal")]
    mn, sd = sub.groupby("method")[C].mean(), sub.groupby("method")[C].std(ddof=1)
    for m in [x for x in M if x in mn.index]:
        p(f"  {m}: " + "  ".join(f"{c}={mn.loc[m, c]:.3f}±{sd.loc[m, c]:.3f}" for c in C))
    p()

    # --- weight sensitivity -------------------------------------------------------
    K = ["eff_latency_score", "deadline_score", "protocol_score", "hop_score", "stretch_score"]
    if all(k in all_df.columns for k in K):
        p("=" * 78); p("TABLE: COMPOSITE WEIGHT SENSITIVITY (rank of GloXRoute)"); p("=" * 78)
        WSET = {"Paper": [4, 4, 4, 3, 2], "Equal": [1, 1, 1, 1, 1], "Latency-heavy": [6, 2, 2, 1, 1],
                "Deadline-heavy": [2, 6, 2, 1, 1], "Protocol-heavy": [2, 2, 6, 1, 1],
                "No latency": [0, 4, 4, 3, 2], "No deadline": [4, 0, 4, 3, 2]}
        G = all_df.groupby(["topology", "condition", "method"])[K].mean()
        for name, w in WSET.items():
            w = np.array(w) / sum(w); sc = (G[K] * w).sum(axis=1).unstack()
            rk = sc.rank(axis=1, ascending=False)["GloXRoute"]
            lead = sc.apply(lambda r: r.drop("GloXRoute").idxmax(), axis=1)
            exc = [f"{i[0]}-{i[1]} (rank {int(v)}, leader {lead[i]})" for i, v in rk[rk > 1].items()]
            p(f"  {name:15s} rank 1 in {int((rk == 1).sum())}/9   " + ("; ".join(exc) if exc else ""))
        p()

    # --- ablations ----------------------------------------------------------------
    for fname, tests, title in [("ablation_all.csv", None, "ABLATION, BA-NORMAL"),
                                ("ablation_failure_all.csv", "ablation_failure_paired_tests.csv",
                                 "ABLATION, BA-FAILURE (10% node failure)")]:
        abl = load_ablation(data_dir, fname)
        if abl is None:
            p(f"[{title}: {fname} not found]"); p(); continue
        p("=" * 78); p(f"TABLE: {title} (20 seeds, paper composite)"); p("=" * 78)
        cols = ["success_rate", "deadline_miss_rate", "avg_effective_latency", "protocol_mismatch_rate",
                "routing_score"]
        mn = abl.groupby("method")[cols].mean()
        full = abl[abl.method == "GloXRoute_Full"].sort_values("seed")
        p(f"  {'variant':28s} {'succ':>7s} {'deadline':>9s} {'efflat':>8s} {'proto':>7s} {'score':>7s} "
          f"{'dScore':>8s} {'p(score)':>9s} {'p(dl)':>9s}")
        for v in [x for x in ABL_ORDER if x in mn.index]:
            r = mn.loc[v]
            if v == "GloXRoute_Full":
                ps = pd_ = "-"
            else:
                x = abl[abl.method == v].sort_values("seed")
                def wx(col):
                    a_, b_ = full[col].values, x[col].values
                    try:
                        return f"{stats.wilcoxon(a_, b_).pvalue:.1e}" if (a_ != b_).any() else "n/a"
                    except ValueError:
                        return "n/a"
                ps, pd_ = wx("routing_score"), wx("deadline_miss_rate")
            p(f"  {v:28s} {r.success_rate:7.4f} {r.deadline_miss_rate:9.4f} {r.avg_effective_latency:8.3f} "
              f"{r.protocol_mismatch_rate:7.4f} {r.routing_score:7.4f} "
              f"{r.routing_score - mn.loc['GloXRoute_Full', 'routing_score']:+8.4f} {ps:>9s} {pd_:>9s}")
        p()

    # --- XAI audit ----------------------------------------------------------------
    big = Path(data_dir) / "gloxroute_audit_summary.csv"
    small = Path(data_dir) / "xai_summary.csv"
    for path, title in [(small, "XAI AUDIT (original, 1 seed)"), (big, "XAI AUDIT (20 seeds)")]:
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
            p("=" * 78); p(f"TABLE: FEATURE ATTRIBUTION ({fname}, {int(fc.n_decisions.iloc[0]):,} decisions)"); p("=" * 78)
            for _, r in fc.iterrows():
                p(f"  {r.feature:16s} weight {r.weight:+6.1f}   mean {r.mean_contribution:+8.4f}   SD {r.std_contribution:.4f}")
            p()
            break

    # --- XAI comparison -----------------------------------------------------------
    xc = Path(data_dir) / "xai_comparison_summary.csv"
    if xc.exists():
        p("=" * 78); p("TABLE: GloXRoute vs SHAP / LIME on DRL-OR-S"); p("=" * 78)
        p(pd.read_csv(xc).round(4).to_string(index=False)); p()
    else:
        p("[XAI COMPARISON: xai_comparison_summary.csv not found]"); p()

    # --- scalability --------------------------------------------------------------
    scp = Path(data_dir) / "scalability_summary.csv"
    if scp.exists():
        sc = pd.read_csv(scp); sc["method"] = sc["method"].map(METHOD_MAP).fillna(sc["method"])
        p("=" * 78); p("TABLE: SCALABILITY"); p("=" * 78)
        for m in ["GloXRoute", "ShortestPath", "Greedy"]:
            for _, r in sc[sc.method == m].sort_values("num_agents").iterrows():
                p(f"  {m:12s} {int(r.num_agents):4d} agents: decision {r.avg_decision_ms_mean:.4f} ms "
                  f"(±{r.decision_time_ci95:.4f})  eff_lat {r.avg_eff_latency_mean:.3f}")
        def at(m, n): return sc[(sc.method == m) & (sc.num_agents == n)].avg_decision_ms_mean.values[0]
        lo, hi = sc.num_agents.min(), sc.num_agents.max()
        p(f"\n  GloXRoute growth {lo}->{hi}: {at('GloXRoute', hi) / at('GloXRoute', lo):.1f}x")
        p(f"  ShortestPath growth {lo}->{hi}: {at('ShortestPath', hi) / at('ShortestPath', lo):.1f}x")
        p(f"  Speed-up at {hi}: {at('ShortestPath', hi) / at('GloXRoute', hi):.1f}x"); p()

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
    print(f"Loaded main matrix: {len(all_df)} rows, {all_df.seed.nunique()} seeds, "
          f"{all_df.method.nunique()} methods\n")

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

    print("\nComputing tables...")
    print_tables(all_df, data_dir, str(out_dir / "tables_output.txt"))
    print(f"\nAll done. Figures and tables in: {out_dir}/")
    print("Note: fig1_architecture.pdf is not generated; copy it into the figs folder yourself.")


if __name__ == "__main__":
    main()