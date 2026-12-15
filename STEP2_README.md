# GloXRoute v4 — targeted final validation

Copy `run_step2_validation.py` into the root of the original project (the folder containing `core/`, `run_accountability_experiments.py` and `run_extra_experiments.py`). No existing files are replaced. Use the same Python environment as your original project. If necessary, install its existing requirements with `python3 -m pip install -r requirements.txt`.

## Recommended commands (full study)

Run each independently so partial results survive interruption. Each uses all 20 configured seeds unless `GLOXROUTE_NSEEDS` is set or `--seeds` overrides them. Unset `GLOXROUTE_NSEEDS` before production. Output directories must be empty or new.

```bash
unset GLOXROUTE_NSEEDS
python3 run_step2_validation.py audit --out-dir outputs/step2_audit
python3 run_step2_validation.py deadline --out-dir outputs/step2_deadline
python3 run_step2_validation.py bytes --out-dir outputs/step2_bytes
```

Or run `python3 run_step2_validation.py all --out-dir outputs/step2_all`. The full audit and deadline sweeps can be computationally expensive. Each completed seed is saved; interrupted runs require separate output folders to avoid overwriting. Do not pool pilot and production outputs.

## What the experiments measure

1. **Audit** — independently route each paired trial with GloXRoute and `HybridXAIRouter(cost_only=True)` on identical claims; both receive identical selected-hop raw claim fields. Compare full, cost-only and path-only auditors. Preserve existing misreport scenarios and leave-one-seed-out threshold calibration. Retry draws are keyed by seed, trial, task, hop and link; jitter uses existing common-random-number implementation. The source-capable tasks are excluded before routing: 1,400 actual routing requests per trial in the original 200-agent exhaustive setup, not 2,000. Default 5 honest controls and 5 liars per attribute per seed and kappa. Full-record detection does not establish that scoring is necessary; a tied result supports decoupling claim logging from forwarding. Each arm calibrates its own threshold; report actual false alarm rates rather than asserting identical specificity. Existing `cost_only=True` still builds candidate score features internally; this experiment tests forwarding/accountability, not computational savings from eliminating scorer computation. No malicious-log-tampering model is added.
2. **Deadline** — fixed external routing SLAs of 5, 10, 20 and 40 ms, crossed with the existing conditions and kappa values. These illustrative synthetic SLAs are set independently of the graph or oracle, not measured application requirements. The router receives the absolute SLA via the existing factor API (SLA divided by cached source distance); outcome evaluation uses absolute SLA directly. A route failure counts as a deadline miss. The oracle optimizes expected effective cost, not stochastic deadline probability. This check uses static loads, as in the main benchmark, and compares four reference methods, not all ten baselines. No new deadline claim about real end-to-end LLM execution is warranted.
3. **Bytes** — replay original bursty dynamics and fixed-10/50/100, adaptive-0.4-4.0 and oracle. Model one compact UTF-8 JSON payload per counted state report or per-agent per-capability guidance dissemination. State fields: type, agent, load, failure; guidance fields: type, agent, capability, map version, distance, hint and next hop. Static protocol and capabilities assumed known at bootstrap; initial state payload separately reported and excluded from steady-state totals, matching the existing message model. Poll requests, transport headers, ACKs, retransmission, routing data and audit logs are excluded. Byte totals are modeled application payloads, not packet captures or actual network traffic; results depend on encoding and the initial-state assumption. Count assertions check the original coordinator message counters. Divide total control messages/payload by the actual number of routing requests (excluding source-capable tasks), including control updates during excluded tasks. This differs from the original dynamic runner which amortizes over all generated tasks before filtering; do not compare those absolute message/task numbers without denominator reconciliation.

All differences in `*_paired.csv` are method minus reference; rates are fractions, multiply by 100 for percentage-point differences. Paired percentile bootstrap resamples seeds, not individual tasks. No formal equivalence test is performed here. Inspect `settings.json` and retain seed-level files. 

## Outputs to return

- audit: `audit_trials.csv`, `audit_summary.csv`, `audit_full_seed.csv`, `audit_paired.csv`
- deadline: `deadline_seed.csv`, `deadline_summary.csv`, `deadline_paired.csv`
- bytes: `bytes_seed.csv`, `bytes_summary.csv`, `bytes_paired.csv`

## Validation status

Tested audit on 200 agents, seeds 42 and 123, kappa 1, one control and one liar per attribute. Tested deadline and bytes functions on 40 agents, seed 42, kappa 1 (normal and 10-ms SLA for deadlines). All three functional smoke checks completed, including message counter assertions. The combined pilot was stopped by the execution time limit after audit finished; the 40-agent checks were then run separately. These tests are not paper results; full 20-seed production runs have not been performed here. The final minor adjustment records oracle bootstrap size at the start instead of end of the trajectory. No modification was made to the original routing/coordinator algorithms or earlier results.
