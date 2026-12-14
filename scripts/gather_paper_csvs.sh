#!/usr/bin/env bash
# gather_paper_csvs.sh
# Copies only the small, paper-relevant CSVs into paper_data/
# Nothing large (no per-seed all_results.csv, no raw files)
#
# Usage:
#   bash gather_paper_csvs.sh outputs/2026-09-03_15-46-09
#   bash gather_paper_csvs.sh outputs/2026-09-03_15-46-09 paper_data

set -euo pipefail

RUN="${1:?Usage: bash gather_paper_csvs.sh <run_folder> [dest]}"
DEST="${2:-paper_data}"

if [[ ! -d "$RUN" ]]; then
    echo "ERROR: run folder not found: $RUN"; exit 1
fi

mkdir -p "$DEST"
echo "Source : $RUN"
echo "Dest   : $DEST"
echo

ok=0; miss=0

cp_file() {
    local src="$1" dest_name="$2"
    if [[ -f "$src" ]]; then
        cp "$src" "$DEST/$dest_name"
        local size; size=$(du -h "$src" | cut -f1)
        printf "  [OK]  %-50s  %s\n" "$dest_name" "$size"
        (( ok++ )) || true
    else
        printf "  [!!]  %-50s  NOT FOUND: %s\n" "$dest_name" "$src"
        (( miss++ )) || true
    fi
}

echo "── MAIN SCENARIO + GENERALISATION (multiseed_all.csv per topology x condition) ──"
# folder name (as written by main.py)  ->  short name used by make_figures_tables.py
for pair in powerlaw_cluster:plc barabasi_albert:ba watts_strogatz:ws erdos_renyi:er sbm:sbm tree:tree; do
    topo="${pair%%:*}"; short="${pair##*:}"
    cp_file "$RUN/${topo}/multiseed_all.csv"            "${short}_normal_multiseed_all.csv"
    cp_file "$RUN/${topo}_congestion/multiseed_all.csv" "${short}_congestion_multiseed_all.csv"
    cp_file "$RUN/${topo}_fail0.10/multiseed_all.csv"   "${short}_failure_multiseed_all.csv"
done

echo
echo "── MEAN-DEGREE AND SIZE SWEEP (main scenario, normal) ───────────────"
cp_file "$RUN/powerlaw_cluster_d10/multiseed_all.csv"   "plc_d10_normal_multiseed_all.csv"
cp_file "$RUN/powerlaw_cluster_d14/multiseed_all.csv"   "plc_d14_normal_multiseed_all.csv"
cp_file "$RUN/powerlaw_cluster_n400/multiseed_all.csv"  "plc_n400_normal_multiseed_all.csv"

echo
echo "── REVIEW ROUND (Dec 2026): oracle, coordinator-only, grouped ablation, refresh, deadline ──"
for f in reference_all reference_mean reference_paired_vs_GloXRoute; do
    cp_file "$RUN/extra/reference/${f}.csv" "${f}.csv"
done
for f in refresh_all refresh_mean; do
    cp_file "$RUN/extra/refresh/${f}.csv" "${f}.csv"
done
for f in deadline_all deadline_mean deadline_paired_vs_GloXRoute; do
    cp_file "$RUN/extra/deadline/${f}.csv" "${f}.csv"
done

echo "── ABLATION ──────────────────────────────────────────────────────────"
cp_file "$RUN/ablation/ablation_all.csv"    "ablation_all.csv"
cp_file "$RUN/ablation/ablation_mean.csv"   "ablation_mean.csv"
cp_file "$RUN/ablation/ablation_std.csv"    "ablation_std.csv"


echo
echo "── ABLATION UNDER 10% NODE FAILURE ───────────────────────────────────"
cp_file "$RUN/ablation_failure/ablation_all.csv"           "ablation_failure_all.csv"
cp_file "$RUN/ablation_failure/ablation_mean.csv"          "ablation_failure_mean.csv"
cp_file "$RUN/ablation_failure/ablation_std.csv"           "ablation_failure_std.csv"
cp_file "$RUN/ablation_failure/ablation_paired_tests.csv"  "ablation_failure_paired_tests.csv"

echo
echo "── SCORER WEIGHTS: INFLUENCE AND SENSITIVITY ─────────────────────────"
cp_file "$RUN/weight_analysis/weights_influence.csv"            "weights_influence.csv"
cp_file "$RUN/weight_analysis/weights_sensitivity_summary.csv"  "weights_sensitivity_summary.csv"
cp_file "$RUN/weight_analysis/weights_sensitivity_raw.csv"      "weights_sensitivity_raw.csv"

echo
echo "── SCALABILITY ───────────────────────────────────────────────────────"
cp_file "$RUN/scalability/scalability_summary.csv"  "scalability_summary.csv"

echo
echo "── XAI ───────────────────────────────────────────────────────────────"
cp_file "$RUN/xai_eval/xai_summary.csv"          "xai_summary.csv"
cp_file "$RUN/xai_eval/feature_consistency.csv"  "feature_consistency.csv"
cp_file "$RUN/xai_eval/counterfactuals.csv"      "counterfactuals.csv"

echo
echo "── XAI: LARGER AUDIT + SHAP/LIME COMPARISON (supervisor revision) ────"
cp_file "$RUN/xai_comparison/gloxroute_audit_summary.csv"        "gloxroute_audit_summary.csv"
cp_file "$RUN/xai_comparison/gloxroute_audit_per_seed.csv"       "gloxroute_audit_per_seed.csv"
cp_file "$RUN/xai_comparison/gloxroute_feature_consistency.csv"  "gloxroute_feature_consistency.csv"
cp_file "$RUN/xai_comparison/gloxroute_counterfactuals.csv"      "gloxroute_counterfactuals.csv"
cp_file "$RUN/xai_comparison/xai_comparison_summary.csv"         "xai_comparison_summary.csv"
cp_file "$RUN/xai_comparison/xai_comparison_per_decision.csv"    "xai_comparison_per_decision.csv"

echo
echo "── REVIEW ROUND 2: ADAPTIVE REFRESH UNDER BURSTY DYNAMICS ─────────────"
cp_file "$RUN/adaptive/adaptive_all.csv"               "adaptive_all.csv"
cp_file "$RUN/adaptive/adaptive_mean.csv"              "adaptive_mean.csv"
cp_file "$RUN/adaptive/adaptive_paired_vs_oracle.csv"  "adaptive_paired_vs_oracle.csv"

echo
echo "── REVIEW ROUND 2: STALENESS BOUND + ACCOUNTABILITY (make novelty) ────"
# These may live in a separate run folder: NOVELTY_RUN=outputs/novelty bash scripts/gather_paper_csvs.sh ...
NRUN="${NOVELTY_RUN:-$RUN}"
cp_file "$NRUN/bound/bound_check_summary.csv"                 "bound_check_summary.csv"
cp_file "$NRUN/accountability/accountability_summary.csv"     "accountability_summary.csv"
cp_file "$NRUN/accountability/accountability_trials.csv"      "accountability_trials.csv"

echo
echo "── RUN LOG ───────────────────────────────────────────────────────────"
cp_file "$RUN/run.log" "run.log"

echo
echo "══════════════════════════════════════════════════════════════════════"
printf "  Done: %d copied, %d missing\n" "$ok" "$miss"
if (( miss == 0 )); then
    echo "  All files gathered. Upload the $DEST/ folder."
else
    echo "  Fix missing files above, then re-run."
fi
echo "  Total size: $(du -sh "$DEST" | cut -f1)"
echo "══════════════════════════════════════════════════════════════════════"