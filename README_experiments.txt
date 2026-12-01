GloXRoute - two new experiments (supervisor comments, Experiments 2 and 4)
==========================================================================

Both scripts use your repository code unchanged (same routers, same seeds,
same evaluation). Put them in the ROOT of the GloXRoute repo (next to main.py).

0) Install extra packages (once)
   pip install scipy shap lime

1) BA-failure ablation  (comment 2)
   python run_ba_failure_ablation.py
   -> outputs/ablation_ba_failure/
        ablation_all.csv, ablation_mean.csv, ablation_std.csv,
        ablation_paired_tests.csv
   Same 8 variants and 20 seeds as the existing ablation, on BA with 10% node
   failure. The composite score is recomputed with the paper's formula.
   Check: the GloXRoute_Full row equals GloXRoute in ba_failure_multiseed_all.csv.

2) Larger XAI audit + SHAP/LIME comparison  (comment 4)
   python run_xai_comparison.py
   -> outputs/xai_comparison/
        gloxroute_audit_summary.csv, gloxroute_audit_per_seed.csv,
        gloxroute_feature_consistency.csv, gloxroute_counterfactuals.csv,
        xai_comparison_summary.csv, xai_comparison_per_decision.csv
   Part 1 audits GloXRoute on all 20 seeds (about 29,000 decisions instead of 1,469).
   Part 2 explains the real, trained DRL-OR-S policy with SHAP and LIME and
   compares decision fidelity, score error, stability and time with GloXRoute.
   Every replayed DRL-OR-S route is checked against DRLORSRouter.route().

   Quick test first (about 1 minute):  python run_xai_comparison.py --quick

3) Send back
   Upload the two output folders (zip them) to the chat. I will add the
   results to Sections 6.8 and 6.11 of the paper.
