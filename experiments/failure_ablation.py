"""
experiments/failure_ablation.py — component ablation with 10% node failure.

Default topology: the main scenario (power-law cluster, cfg.TOPOLOGY).
    python -m experiments.failure_ablation
    python -m experiments.failure_ablation --topology barabasi_albert
"""
import argparse, os, sys

# ---- 1. set the condition BEFORE importing any simulator module ----------
import core.config as cfg
cfg.FAILURE_RATE = 0.10
cfg.CONGESTION_SCENARIO = False

import pandas as pd
from core.stats_utils import exact_wilcoxon   # exact p-values with ties
from experiments import ablation          # imports core.network_builder now
import core.network_builder as nb
assert nb.FAILURE_RATE == 0.10, "failure rate not applied; run from repo root in a fresh process"


def paper_composite(df):
    """Composite used in the paper (overhead excluded, weights 4:4:4:3:2)."""
    return (4 / (1 + df.avg_effective_latency) + 4 * (1 - df.deadline_miss_rate)
            + 4 * (1 - df.protocol_mismatch_rate) + 3 / (1 + df.avg_hops)
            + 2 / (1 + df.avg_path_stretch)) / 17


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="default: the 20 evaluation seeds in core/config.py")
    p.add_argument("--topology", default=cfg.TOPOLOGY,
                   help="default: the main scenario topology (cfg.TOPOLOGY)")
    p.add_argument("--out_dir", default=os.path.join(cfg.OUTPUT_DIR, "ablation_failure"),
                   help="default: <run folder>/ablation_failure; the Makefile sets the run folder")
    a = p.parse_args()
    seeds = a.seeds or cfg.SEEDS

    cfg.TOPOLOGY = a.topology
    ablation.run_ablation(seeds=seeds, topology=a.topology,
                          num_agents=cfg.NUM_AGENTS, num_tasks=cfg.NUM_TASKS,
                          out_dir=a.out_dir)

    # recompute the composite with the paper formula and rewrite the summaries
    allp = os.path.join(a.out_dir, "ablation_all.csv")
    df = pd.read_csv(allp)
    df["routing_score"] = paper_composite(df)
    df.to_csv(allp, index=False)
    num = [c for c in df.select_dtypes("number").columns if c != "seed"]
    df.groupby("method")[num].mean().to_csv(os.path.join(a.out_dir, "ablation_mean.csv"))
    df.groupby("method")[num].std().to_csv(os.path.join(a.out_dir, "ablation_std.csv"))

    # paired tests: full model vs each variant
    rows = []
    full = df[df.method == "GloXRoute_Full"].sort_values("seed")
    for m in sorted(df.method.unique()):
        if m == "GloXRoute_Full":
            continue
        v = df[df.method == m].sort_values("seed")
        for metric in ["routing_score", "deadline_miss_rate", "avg_effective_latency", "success_rate"]:
            x, y = full[metric].values, v[metric].values
            try:
                pval = exact_wilcoxon(x, y) if len(x) >= 5 and (x != y).any() else float("nan")
            except ValueError:
                pval = float("nan")
            rows.append(dict(variant=m, metric=metric, full_mean=x.mean(), variant_mean=y.mean(),
                             diff=y.mean() - x.mean(), p_wilcoxon=pval, n_seeds=len(x)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "ablation_paired_tests.csv"), index=False)

    print(f"\nFailure ablation on {a.topology} (paper composite):")
    print(df.groupby("method")[["success_rate", "deadline_miss_rate", "avg_effective_latency",
                                 "protocol_mismatch_rate", "routing_score"]].mean().round(4).to_string())
    print("\nSaved to", a.out_dir)


if __name__ == "__main__":
    sys.exit(main())