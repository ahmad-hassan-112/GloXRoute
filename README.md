# GloXRoute experiments

Code for **GloXRoute: interpretable-by-construction hybrid routing for the Internet of Agents**:
the simulator, the router and its ten baselines, every experiment in the paper, and the
scripts that turn the results into the paper's figures and tables.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
python3 -m pip install -r requirements.txt
```

Run every command from this folder (the project root).

## Folder structure

```
.
├── main.py              Main experiment: all methods on one topology and condition
├── Makefile             The full pipeline (make all) and one target per experiment
├── core/                Simulator, GloXRoute and all baselines (imported by everything else)
│   ├── config.py            all settings: topology, sizes, seeds, weights, output folder
│   ├── network_builder.py   topology families (PLC, BA, WS, ER, SBM, tree) and agents
│   ├── task_generator.py    tasks and deadlines
│   ├── coordinator.py       global coordinator
│   ├── routers.py           GloXRoute (HybridXAIRouter), classical and BiRouter-style baselines
│   ├── learned_routers.py   DRL-OR-S and AgentNet-style baselines
│   ├── iot_qos_routers.py   RPL and DPQ baselines
│   ├── reference_routers.py effective-cost oracle (reference only)
│   ├── events.py            bursty dynamics and snapshot / adaptive coordinators
│   ├── dynamics.py          time-varying loads
│   ├── metrics.py           route evaluation and jitter
│   ├── stats_utils.py       exact Wilcoxon test
│   ├── models.py, utils.py  data classes and shared helpers
│   └── logging_utils.py     logger helper (currently unused)
├── experiments/         One file per experiment; run with python -m experiments.<name>
│   ├── experiment.py        main multi-seed comparison (called by main.py)
│   ├── calibrate.py         cost-term weight, chosen on training graphs only
│   ├── ablation.py          component ablation
│   ├── failure_ablation.py  component ablation with 10% node failure
│   ├── scalability.py       200 to 6,400 agents
│   ├── xai_eval.py          explanation audit
│   ├── xai_comparison.py    larger audit + SHAP/LIME on DRL-OR-S
│   ├── weight_analysis.py   weight influence and +/-50% sensitivity
│   ├── extra.py             review round 1: oracle, refresh interval, deadline tightness
│   ├── adaptive.py          review round 2: event-triggered coordinator refresh
│   ├── bound_check.py       review round 2: staleness bound (Proposition 1)
│   ├── accountability.py    review round 2: misreporting agents
│   ├── step2_validation.py  optional reviewer checks (see docs/step2_validation.md)
│   └── multi_run.py         older multi-run helper (not used by the Makefile)
├── figures/             Paper figures and tables
│   ├── make_figures_tables.py   every data figure and table, from paper_data/
│   ├── figure1_design.py        Figure 1 (architecture diagram)
│   ├── scenario_figure.py       scenario figure
│   └── thesis_chapter_structure.py  thesis chapter map
├── scripts/
│   ├── prepare_datasets.py      task splits and datasets (make datasets)
│   └── gather_paper_csvs.sh     copies the paper CSVs from a run into paper_data/
├── other_tried_models/  Earlier learned scorers (logistic, NN, GNN), kept for reference
├── docs/                Notes for specific experiment rounds
└── CHANGELOG.md         What changed in each revision
```

Not in git (see `.gitignore`): `outputs/` (one timestamped folder per run), `paper_data/`
(the CSVs the paper uses), `figs/` (generated figures and tables), `venv/`.

## Running

```bash
make all                        # everything: experiments, paper CSVs, figures (about 8-11 hours)
GLOXROUTE_NSEEDS=2 make all     # quick test with 2 seeds (never for the paper)
make figures                    # rebuild figures and tables from an existing paper_data/
```

Each `make` run saves its results under `outputs/<date_time>/`. To run one part:

| Make target | What it runs |
| --- | --- |
| `make matrix` | Main scenario: PLC, 200 agents, mean degree 6; normal, congestion, 10% failure |
| `make generalization` | BA, WS, ER, SBM and tree, same size and degree, three conditions |
| `make sweep` | Mean degree 10 and 14, and 400 agents |
| `make calibrate` | Cost-term weight on training graphs |
| `make ablation` / `make ablation_failure` | Component ablation, normal and 10% failure |
| `make xai` / `make xai_compare` | Explanation audit; SHAP/LIME comparison |
| `make weights` | Scorer weight influence and sensitivity |
| `make scalability` | 200 to 6,400 agents |
| `make extra` | Oracle, refresh interval, deadline tightness |
| `make adaptive` / `make bound` / `make accountability` | Review round 2 experiments |
| `make step2` | Optional reviewer checks (not part of `make all`) |
| `make paper` | Gather paper CSVs into `paper_data/` and rebuild all figures and tables |
| `make diagrams` | Figure 1, the scenario figure and the thesis chapter map |

Single runs without `make`:

```bash
python3 main.py --multiseed --topology barabasi_albert --congestion
python3 -m experiments.failure_ablation --topology barabasi_albert
python3 -m experiments.weight_analysis --seeds 3 --draws 3      # quick test
```

## Old file names

The runner scripts moved from the root into `experiments/` and `figures/` in December 2026.

| Old | New | Command now |
| --- | --- | --- |
| `run_extra_experiments.py` | `experiments/extra.py` | `python3 -m experiments.extra all` |
| `run_adaptive_experiments.py` | `experiments/adaptive.py` | `python3 -m experiments.adaptive` |
| `run_bound_check.py` | `experiments/bound_check.py` | `python3 -m experiments.bound_check` |
| `run_accountability_experiments.py` | `experiments/accountability.py` | `python3 -m experiments.accountability` |
| `run_failure_ablation.py` | `experiments/failure_ablation.py` | `python3 -m experiments.failure_ablation` |
| `run_weight_analysis.py` | `experiments/weight_analysis.py` | `python3 -m experiments.weight_analysis` |
| `run_xai_comparison.py` | `experiments/xai_comparison.py` | `python3 -m experiments.xai_comparison` |
| `run_step2_validation.py` | `experiments/step2_validation.py` | `python3 -m experiments.step2_validation all` |
| `make_figures_tables.py` | `figures/make_figures_tables.py` | `python3 -m figures.make_figures_tables` |
| `gloxroute_figure1_new_design.py` | `figures/figure1_design.py` | `python3 figures/figure1_design.py` |
| `gloxroute_scenario_figure.py` | `figures/scenario_figure.py` | `python3 figures/scenario_figure.py` |
| `chapter_linking.py` | `figures/thesis_chapter_structure.py` | `python3 figures/thesis_chapter_structure.py` |
| `logging_utils.py` | `core/logging_utils.py` | — |
| `run_ba_failure_ablation.py` | removed | `python3 -m experiments.failure_ablation --topology barabasi_albert` |
| `CHANGES_dec2026.md` | `CHANGELOG.md` | — |
| `STEP2_README.md`, `README_experiments.txt` | `docs/` | — |
