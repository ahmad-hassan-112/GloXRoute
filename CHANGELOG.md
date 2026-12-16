# GloXRoute changelog

## 16 Dec 2026: folder restructure (no change to any result)
- The runner scripts moved from the project root into `experiments/` (without the `run_` prefix)
  and the figure scripts into `figures/`; run them from the project root with
  `python3 -m experiments.<name>` or `python3 -m figures.make_figures_tables`.
  `README.md` lists every old name, its new place and the new command.
- `run_ba_failure_ablation.py` removed, as planned below: use
  `python3 -m experiments.failure_ablation --topology barabasi_albert`.
- `logging_utils.py` -> `core/`; `STEP2_README.md` and `README_experiments.txt` -> `docs/`;
  this file was `CHANGES_dec2026.md`. `.DS_Store` removed from git and ignored.
- `Makefile`: same targets and commands with the new paths, plus `make step2` (optional
  reviewer checks) and `make diagrams` (Figure 1, scenario figure, thesis chapter map).
- `figures/thesis_chapter_structure.py` now saves to `figs/` like the other figure scripts.
- Checked: a small `main.py` run, `experiments.extra refresh` and `experiments.accountability`
  (seed 42) give identical CSVs before and after the move, except wall-clock timing columns.

## December 2026 revision

Unzip in the `Experiments` folder (repo root), replacing existing files, then
**delete `run_ba_failure_ablation.py`** (renamed to `run_failure_ablation.py`).

## Run
    python -m pip install -r requirements.txt     # now includes scipy, shap, lime
    make all                                      # full run, about 8-11 hours
    GLOXROUTE_NSEEDS=2 make all                   # quick test with 2 seeds (never for the paper)

## What changed

### New baselines (comment 1)
- `core/iot_qos_routers.py` (new): `RPLRouter` (RPL, MRHOF/ETX, RFC 6550/6719) and
  `DPQRouter` (multi-objective Q-learning, Vaishnav et al., IEEE IoT-J 2026).
- `experiments/experiment.py`: both added to the comparison (11 methods in total).

### Topologies (comments 2/3 and labmate's advice)
- `core/config.py`: main scenario is now `powerlaw_cluster` (Holme-Kim, p = 0.30),
  `NUM_AGENTS = 200`, `MEAN_DEGREE = 6`; new `PLC_P`, `SBM_BLOCKS`, `SBM_MU`.
- `core/network_builder.py`: new families `powerlaw_cluster`, `sbm`, `tree`; every family
  is built to the same mean degree. BA/WS/ER at d = 6 are identical to before.
- `main.py`: new `--mean_degree`; output folders get `_n400` / `_d10` suffixes.
- `core/learned_routers.py`: DRL-OR-S cache key includes the mean degree.
- `experiments/scalability.py`: sizes 200, 400, 800, 1,600, 3,200, 6,400; a fixed random
  sample of 500 tasks per size (the old "exhaustive" mode silently ignored the 500 limit).
- `Makefile`: `matrix` = main scenario (PLC x 3 conditions); new `generalization`
  (BA, WS, ER, SBM, tree x 3 conditions), `sweep` (d = 10, 14; n = 400), `weights`.
- `run_failure_ablation.py` (renamed from `run_ba_failure_ablation.py`): `--topology`,
  default = main scenario; `run_xai_comparison.py`: follows the main scenario.
- `scripts/gather_paper_csvs.sh`: collects all of the above.

### Protocol mismatch (comment 6)
- New columns in the main experiment and the ablation:
  `protocol_mismatch_rate_success` (delivered tasks only) and
  `protocol_crossings_per_task` (mismatched hops per task).

### Weights (comment 7)
- `run_weight_analysis.py` (new): effective influence of each weight
  (|weight| x mean spread between candidates) and a sensitivity test
  (each weight x0.5 / x2, and 20 random +/-50% settings).

### Figures and tables (comments 5 and 8)
- `make_figures_tables.py` rewritten around the new design:
  - every table states its units; rate differences are in percentage points;
  - Fig. 8 (ablation): paired differences from the full model with 95% CIs;
  - new Fig. 14 (generalisation), Fig. 15 (degree/size sweep), Fig. 16 (weights);
  - new Fig. 2 (PLC + five generalisation topologies); Fig. 3 computed for 200 agents.

### Fairness and speed fixes (no change to any route or metric)
- `core/routers.py`: ShortestPath and Centralized now use ONE Dijkstra per task
  instead of one per capable agent (identical routes, checked; 3.6-10x faster).
- `core/utils.py`, `core/metrics.py`: the best-possible-latency reference uses one
  Dijkstra per task instead of one per capable agent (identical numbers, checked).
  A seed now takes about 14 s instead of 32 s at 100 agents.

## Findings from the 2-seed test to keep in mind when rewriting
(final numbers come from the 20-seed run)
- Calibration on the new main scenario again selects cost weight 50.
- With the fair ShortestPath, GloXRoute's decision-time advantage is small:
  about 1.1x at 200 agents and 1.4x at 6,400 (the old "8.7x" claim no longer holds).
- Without the coordinator, protocol mismatch per hop is lower but protocol
  crossings per task are about 3.7x higher (paths are about 5x longer).
- cost_advantage carries about 77% of the scorer's effective influence; dead_end
  never varies between candidates (no effect). Changing weights by +/-50% leaves
  about 99% of routes unchanged.
- GloXRoute ranks first on PLC, BA, WS, ER and SBM, but not on trees (DPQ is best there).
- GloXRoute's control overhead grows with network size (about 112 messages per task at
  200 agents, compared with about 57 at 100).

## Fix (12 December 2026): undelivered tasks and the deadline metric
- `core/metrics.py`: a task that is not delivered to a live agent with the required
  capability now always counts as a deadline miss. Before, the deadline was checked
  against the delay of the partial path, so a route that stopped early could count as
  "on time" (e.g. DPQ on trees: 39% delivered but 8% deadline miss, stretch 0.63).
- `experiments/experiment.py`, `experiments/ablation.py`, `experiments/scalability.py`,
  `run_weight_analysis.py`: latency, effective latency and path stretch are averaged over
  DELIVERED tasks only (reported next to the success rate).
- Results with ~100% delivery for every method (e.g. PLC-normal) are unchanged; trees,
  SBM, the 10% failure runs and the "without coordinator" ablation change.
- All experiments must be rerun: `make all`.

---------------------------------------------------------------------------
## 13 December 2026: review round (code and experiments only)

### Corrections (routes and main results unchanged)
1. **Duplicate scorer term merged** (`core/routers.py`). `load` (-1.0) and
   `congestion` (-0.5) both read the same advertised load. They are now one
   `load` term with weight -1.5. Scores are identical (-1.0x - 0.5x = -1.5x);
   verified: all 8 ablation variants x 3 conditions give exactly the same
   numbers as before. The scorer now has nine terms.
2. **Exact counterfactual** (`experiments/xai_eval.py`, `run_xai_comparison.py`).
   The old "load change to flip a decision" was gap / 1.5, which ignored that
   load also changes the hop cost and therefore the cost-advantage term
   (weight 50) and deadline feasibility. Each recorded decision is now replayed
   exactly with the winner's load raised (bisection on [load, 1]). The replay
   reproduces every real decision (`replay_mismatch` = 0). New summary fields:
   `share_flippable_within_load_range`, `share_flippable_delta_le_0.25`,
   `share_flippable_delta_le_0.1`, `counterfactual_median_delta_flippable`,
   `naive_median_delta_old_method`. 1-2 seed check: about 24% of contested
   decisions can be flipped within the load range (old method: about 2.5%).
3. **Exact Wilcoxon p-values** (`core/stats_utils.py`, used in
   `make_figures_tables.py`, `run_failure_ablation.py`,
   `experiments/experiment.py`). scipy falls back to a normal approximation
   when differences are tied, giving p = 4.4e-5 for 20/20 seeds; the exact
   value is 9.5e-7. The new test is exact with ties (dynamic programming over
   all 2^n sign assignments) and matches scipy's exact test when there are no ties.
4. The decision trace now records `current_load`, `budget`, `spent` and
   `use_budget` (needed for the exact replay).

### New analysis experiments: `run_extra_experiments.py` (make extra)
- `reference`: GloXRoute vs effective-cost oracle
  (`core/reference_routers.py`: per-task Dijkstra on the effective cost with
  fresh state), coordinator-only GloXRoute (`HybridXAIRouter(cost_only=True)`),
  grouped ablation (`active_features=...`) and ShortestPath; 3 conditions.
- `refresh`: refresh interval 1/5/10/20/50/100, static and time-varying loads.
- `deadline`: fixed deadline factor 1.05/1.10/1.20/1.40/1.80, with and
  without the deadline filter; normal and congestion.
- `make review` runs only what these changes affect (extra, xai,
  xai_compare, weights), about 2 hours. The main matrix need not be rerun.

### Findings from 1-seed checks (to be confirmed with 20 seeds)
- With static loads, coordinator-only GloXRoute equals the effective-cost
  oracle exactly, and full GloXRoute is within about 0.15 pp of both
  (slightly worse): the linear scorer does not improve routing quality.
- Refreshing every 100 decisions instead of 10 cuts control traffic from
  about 113 to 18 msgs/task, with effective latency +0.02 ms (dynamic loads).
- The deadline-budget filter changes nothing at any deadline factor
  (1.05 to 1.80).
- ShortestPath is NOT a raw-latency Dijkstra (as the paper says): it plans
  paths on the effective cost but picks the target agent by `path_latency`
  (latency x (1 + receiver load), no protocol penalty). That mismatch, not
  missing load awareness, explains most of its gap to the oracle.
- In the code the effective hop cost is latency + protocol penalty +
  kappa * max(load_u, load_v) (additive, at most about 1 ms of load), not
  latency x (1 + kappa * load_v) as the paper's Equation 2 says.

### 13 Dec (later): figures and tables for the review-round experiments
- `make_figures_tables.py` now also builds, from `paper_data/reference_all.csv`, `refresh_all.csv`
  and `deadline_all.csv` (copied by `make paper`):
  - `fig17_reference`: GloXRoute vs coordinator-only, effective-cost oracle and ShortestPath
    (deadline miss, effective latency, control overhead; normal / congestion / failure).
  - `fig18_grouped_ablation`: paired difference from GloXRoute with 95% CI (coordinator-only,
    oracle, grouped ablations, ShortestPath).
  - `fig19_refresh`: refresh interval 1-100 vs control overhead, and the paired difference from the
    oracle in effective latency and deadline miss, static and dynamic loads.
  - `fig20_deadline`: deadline miss at fixed deadline factors 1.05-1.80, with and without the
    deadline filter.
  - `figs/review_tables_output.txt` plus `review_*_summary.csv` and `review_*_paired.csv`.
- All review numbers are recomputed from the per-seed `*_all.csv` files (means, t-based 95% CI,
  exact two-sided Wilcoxon). Figures 2-16 and `tables_output.txt` are unchanged (checked: identical).
- If the review CSVs are missing, figures 17-20 are skipped with a warning.

### 13 Dec (evening): exact Wilcoxon made machine-independent
- `core/stats_utils.exact_wilcoxon` now rounds the paired differences to 1e-9 before dropping zeros
  and ranking. Differences that are equal in exact arithmetic (rates move in steps of 1/1400) could
  differ in the last bits depending on the pandas/numpy version that read the CSV, so the same data
  gave different p-values on macOS and Linux (e.g. 0.0744 vs 0.0475 for a true 0.0772).
- Only p-values with ties change; means, CIs and every p = 1.9e-06 (20/20 seeds) are unchanged.
  No experiment needs rerunning: all paper p-values are computed from the CSVs by
  make_figures_tables.py (`make figures`).

## Review round 2 (13 Dec 2026, night)
- **Cost-first decision rule (default).** GloXRoute now forwards to the feasible candidate with the
  lowest estimated cost w(u,n)+d(n,c); the nine-term score decides only among candidates within
  COST_TIE_TOLERANCE (1 %) of that cost. The earlier score-maximising rule is kept as
  `decision_rule="score"` (reported as GloXRoute_ScoreRule). Reason: under every tested condition the
  score rule was slightly worse than routing on cost alone. Explanation records are unchanged and add
  `cost_tied_candidates`. xai_eval follows the rule (fidelity 1.0, replay mismatch 0).
- **Adaptive (event-triggered) coordinator refresh** under bursty dynamics: core/events.py
  (BurstyDynamics: drift, congestion hotspots, transient failures; SnapshotCoordinator: fixed polling vs
  threshold-triggered agent reports) and run_adaptive_experiments.py (`make adaptive`, part of `make all`).
- Grouped scorer ablation in run_extra_experiments.py now runs under the score rule (where the scorer
  decides every choice).
- **Everything must be rerun** (`make all`): GloXRoute's routes change in every experiment.
