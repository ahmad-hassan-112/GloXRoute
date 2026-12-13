# GloXRoute code changes (December 2026 revision)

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
