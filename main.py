"""
main.py — entry point for GloXRoute experiments.

Usage
-----
  # Single seed, main scenario topology (power-law cluster, 200 agents, mean degree 6)
  python main.py

  # Multi-seed (20 seeds, reports mean ± std + Wilcoxon)
  python main.py --multiseed

  # Congestion scenario, multi-seed
  python main.py --multiseed --congestion

  # Node-failure scenario
  python main.py --multiseed --failure_rate 0.10

  # Generalisation topologies
  python main.py --multiseed --topology watts_strogatz

  # Mean-degree sweep and network size
  python main.py --multiseed --mean_degree 10
  python main.py --multiseed --num_agents 400
"""

import argparse, logging, os, sys
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("main")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--multiseed",    action="store_true",
                   help="Run all 20 seeds and report aggregated stats")
    p.add_argument("--topology",     default=None,
                   choices=["powerlaw_cluster", "barabasi_albert", "watts_strogatz",
                            "erdos_renyi", "sbm", "tree"])
    p.add_argument("--mean_degree",  type=int, default=None,
                   help="Target mean degree of the topology (default: cfg.MEAN_DEGREE = 6)")
    p.add_argument("--num_agents",   type=int, default=None)
    p.add_argument("--num_tasks",    type=int, default=None)
    p.add_argument("--seed",         type=int, default=None)
    p.add_argument("--congestion",   action="store_true",
                   help="Enable congestion scenario (30 %% hot agents)")
    p.add_argument("--failure_rate", type=float, default=None,
                   help="Fraction of agents that fail (0.0–1.0)")
    p.add_argument("--dynamic",      action="store_true",
                   help="Time-varying agent loads; global state refreshed periodically")
    p.add_argument("--out_dir",      default=None)
    return p.parse_args()


def main():
    args = _parse()

    # Override config knobs from CLI
    import core.config as cfg

    if args.topology:      cfg.TOPOLOGY          = args.topology
    if args.num_agents:    cfg.NUM_AGENTS         = args.num_agents
    if args.mean_degree:   cfg.MEAN_DEGREE        = args.mean_degree
    if args.num_tasks:     cfg.NUM_TASKS          = args.num_tasks
    if args.seed:          cfg.SEED               = args.seed
    if args.congestion:    cfg.CONGESTION_SCENARIO = True
    if args.failure_rate is not None:
        cfg.FAILURE_RATE = args.failure_rate
    if args.dynamic:       cfg.DYNAMIC_LOADS      = True

    tag_parts = [cfg.TOPOLOGY]
    if args.num_agents and args.num_agents != 200: tag_parts.append(f"n{cfg.NUM_AGENTS}")
    if args.mean_degree and args.mean_degree != 6: tag_parts.append(f"d{cfg.MEAN_DEGREE}")
    if cfg.CONGESTION_SCENARIO: tag_parts.append("congestion")
    if cfg.FAILURE_RATE > 0:    tag_parts.append(f"fail{cfg.FAILURE_RATE:.2f}")
    if cfg.DYNAMIC_LOADS:       tag_parts.append("dynamic")
    tag = "_".join(tag_parts)

    out_dir = args.out_dir or os.path.join(cfg.OUTPUT_DIR, tag)

    if args.multiseed:
        from experiments.experiment import run_multiseed
        logger.info("Multi-seed experiment: topology=%s, n=%d, task_mode=%s",
                    cfg.TOPOLOGY, cfg.NUM_AGENTS, cfg.TASK_MODE)
        run_multiseed(
            seeds      = cfg.SEEDS,
            topology   = cfg.TOPOLOGY,
            num_agents = cfg.NUM_AGENTS,
            num_tasks  = cfg.NUM_TASKS,
            out_dir    = out_dir,
        )
    else:
        from experiments.experiment import GloXRouteExperiment
        seed = args.seed or cfg.SEED
        logger.info("Single-seed experiment: seed=%d topology=%s", seed, cfg.TOPOLOGY)
        exp = GloXRouteExperiment(
            seed       = seed,
            topology   = cfg.TOPOLOGY,
            num_agents = cfg.NUM_AGENTS,
            num_tasks  = cfg.NUM_TASKS,
            run_dir    = out_dir,
        )
        exp.run()


if __name__ == "__main__":
    main()