# GloXRoute — run everything from the project root:  make all
PYTHON ?= python3
SHELL  := /bin/bash
.SHELLFLAGS := -eo pipefail -c        # stop on the first failing step (tee no longer hides errors)

RUN_TS  := $(shell date +%Y-%m-%d_%H-%M-%S)
RUN_DIR ?= outputs/$(RUN_TS)
RUN      = GLOXROUTE_RUN_DIR=$(RUN_DIR) $(PYTHON)
LOG      = 2>&1 | tee -a $(RUN_DIR)/run.log

.PHONY: all all_modes datasets calibrate matrix generalization sweep dynamic ablation ablation_failure xai xai_compare weights scalability extra adaptive bound accountability novelty step2 review paper figures diagrams clean

## Full pipeline: experiments + paper CSVs + figures/tables
all: all_modes paper

## Experiments only: main scenario, generalisation, sweep, ablations, XAI, weights, scalability
all_modes: datasets calibrate matrix generalization sweep ablation ablation_failure xai xai_compare weights scalability extra adaptive
	@date +%Y-%m-%d_%H-%M-%S > $(RUN_DIR)/run_finished_at.txt
	@echo "Done. All results saved under $(RUN_DIR)"

$(RUN_DIR):
	@mkdir -p $(RUN_DIR)
	@echo "$(RUN_TS)" > $(RUN_DIR)/run_started_at.txt
	@echo "Saving this run to $(RUN_DIR)"

datasets: | $(RUN_DIR)
	$(RUN) -m scripts.prepare_datasets $(LOG)

## GloXRoute cost-term weight, chosen on training graphs only
calibrate: | $(RUN_DIR)
	$(RUN) -m experiments.calibrate $(LOG)

## Main scenario: power-law cluster, 200 agents, mean degree 6, three conditions
matrix: | $(RUN_DIR)
	@for cond in "" "--congestion" "--failure_rate 0.10"; do \
	  echo ">>> MAIN topology=powerlaw_cluster condition=$${cond:-normal}"; \
	  $(RUN) main.py --multiseed --topology powerlaw_cluster $$cond $(LOG); \
	done

## Generalisation: five further topology families, same size and degree
generalization: | $(RUN_DIR)
	@for topo in barabasi_albert watts_strogatz erdos_renyi sbm tree; do \
	  for cond in "" "--congestion" "--failure_rate 0.10"; do \
	    echo ">>> GENERALISATION topology=$$topo condition=$${cond:-normal}"; \
	    $(RUN) main.py --multiseed --topology $$topo $$cond $(LOG); \
	  done; \
	done

## Main scenario, normal load: mean degree 10 and 14, and 400 agents
sweep: | $(RUN_DIR)
	$(RUN) main.py --multiseed --topology powerlaw_cluster --mean_degree 10 $(LOG)
	$(RUN) main.py --multiseed --topology powerlaw_cluster --mean_degree 14 $(LOG)
	$(RUN) main.py --multiseed --topology powerlaw_cluster --num_agents 400 $(LOG)

## Optional (not part of the paper pipeline): time-varying loads
dynamic: | $(RUN_DIR)
	@for topo in powerlaw_cluster barabasi_albert watts_strogatz erdos_renyi; do \
	  echo ">>> topology=$$topo condition=dynamic"; \
	  $(RUN) main.py --multiseed --topology $$topo --dynamic $(LOG); \
	done

ablation: | $(RUN_DIR)
	$(RUN) -m experiments.ablation --multiseed $(LOG)

xai: | $(RUN_DIR)
	$(RUN) -m experiments.xai_eval $(LOG)

## Ablation on the main scenario with 10% node failure
ablation_failure: | $(RUN_DIR)
	$(RUN) -m experiments.failure_ablation $(LOG)

## Scorer weights: effective influence + +/-50% sensitivity (main scenario)
weights: | $(RUN_DIR)
	$(RUN) -m experiments.weight_analysis $(LOG)

## Larger XAI audit (20 seeds) + SHAP/LIME on DRL-OR-S
xai_compare: | $(RUN_DIR)
	$(RUN) -m experiments.xai_comparison $(LOG)

scalability: | $(RUN_DIR)
	$(RUN) -m experiments.scalability $(LOG)

## Review round (Dec 2026): effective-cost oracle, coordinator-only, grouped
## ablation, refresh-interval sweep, deadline-tightness sweep (main scenario)
extra: | $(RUN_DIR)
	$(RUN) -m experiments.extra all --out_dir $(RUN_DIR)/extra $(LOG)

## Review round 2: adaptive (event-triggered) coordinator refresh under bursty dynamics
adaptive: | $(RUN_DIR)
	$(RUN) -m experiments.adaptive --out_dir $(RUN_DIR)/adaptive $(LOG)

## Review round 2: per-task check of the staleness bound (Proposition 1), ~40 min
bound: | $(RUN_DIR)
	$(RUN) -m experiments.bound_check --out_dir $(RUN_DIR)/bound $(LOG)

## Review round 2: accountability (misreporting agents, three record levels), ~15 min
accountability: | $(RUN_DIR)
	$(RUN) -m experiments.accountability --out_dir $(RUN_DIR)/accountability $(LOG)

## Optional reviewer checks (audit, deadline SLAs, message bytes); see docs/step2_validation.md
step2: | $(RUN_DIR)
	$(RUN) -m experiments.step2_validation all --out-dir $(RUN_DIR)/step2 $(LOG)

## Both new experiments only
novelty: bound accountability
	@echo "Done. Bound and accountability results saved under $(RUN_DIR)"

## Only what the Dec 2026 code changes affect (about 2 hours):
## new analysis experiments, the explanation audit with the exact
## counterfactual, and the weight analysis with the merged load term.
## The main matrix does not need to be rerun: routes are unchanged.
review: extra xai xai_compare weights
	@echo "Done. Review-round results saved under $(RUN_DIR)"

## Collect paper CSVs from the run and rebuild all figures and tables
paper:
	bash scripts/gather_paper_csvs.sh $(RUN_DIR) paper_data
	$(PYTHON) -m figures.make_figures_tables --data paper_data --out figs

## Figures/tables only, from an existing paper_data/
figures:
	$(PYTHON) -m figures.make_figures_tables --data paper_data --out figs

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +