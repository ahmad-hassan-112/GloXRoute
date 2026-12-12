"""
network_builder.py — build an IoA graph with heterogeneous agents.

Supported topologies (all built to the same mean degree d = cfg.MEAN_DEGREE)
-----------------------------------------------------------------------------
  "powerlaw_cluster" — Holme-Kim power-law cluster graph, m = d/2, p = PLC_P.
                       MAIN scenario topology: hubs (preferential attachment)
                       plus communities (triad formation).
  "barabasi_albert"  — BA scale-free, m = d/2           (generalisation)
  "watts_strogatz"   — WS small-world, k = d, beta=0.3  (generalisation)
  "erdos_renyi"      — ER random, p = d/(n-1)           (generalisation)
  "sbm"              — stochastic block model, SBM_BLOCKS equal blocks,
                       a fraction SBM_MU of links between blocks (generalisation)
  "tree"             — uniform random labelled tree, mean degree ~2
                       (generalisation; ignores d: a tree has n-1 edges)

At the default d = 6 the BA, WS and ER graphs are exactly the ones used in
earlier versions (m = 3, k = 6, p = 6/(n-1)).

Citations: Holme & Kim (2002) Phys. Rev. E 65, 026107; Barabasi & Albert
(1999) Science 286, 509-512; Watts & Strogatz (1998) Nature 393, 440-442;
Erdos & Renyi (1959); Holland, Laskey & Leinhardt (1983) Social Networks 5,
109-137.
"""
import random
import numpy as np
import networkx as nx
from typing import Dict, Tuple

import core.config as cfg
from core.config import (
    NUM_AGENTS, CAPABILITIES, PROTOCOLS,
    TOPOLOGY, WS_BETA,
    CAPS_PER_AGENT_MIN, CAPS_PER_AGENT_MAX,
    FAILURE_RATE, CONGESTION_SCENARIO, CONGESTION_FRACTION,
    CAPABILITY_ZIPF_EXPONENT, MIN_AGENTS_PER_CAPABILITY,
)
from core.models import Agent

TOPOLOGIES = ["powerlaw_cluster", "barabasi_albert", "watts_strogatz",
              "erdos_renyi", "sbm", "tree"]


# ------------------------------------------------------------------ #
#  Graph builders (read cfg.MEAN_DEGREE at call time so CLI overrides  #
#  such as --mean_degree take effect)                                  #
# ------------------------------------------------------------------ #

def _m_from_degree() -> int:
    return max(1, int(round(cfg.MEAN_DEGREE / 2)))


def _retry_connected(make, seed: int, name: str, tries: int = 200) -> nx.Graph:
    rng = random.Random(seed)
    for _ in range(tries):
        G = make(rng.randint(1, 10**6))
        if nx.is_connected(G):
            return G
    raise RuntimeError(f"Could not generate a connected {name} graph in {tries} tries.")


def _make_plc_graph(num_agents: int, seed: int) -> nx.Graph:
    """Holme-Kim power-law cluster graph (main scenario)."""
    G = nx.powerlaw_cluster_graph(n=num_agents, m=_m_from_degree(), p=cfg.PLC_P, seed=seed)
    assert nx.is_connected(G), "power-law cluster graph should always be connected"
    return G


def _make_ba_graph(num_agents: int, seed: int) -> nx.Graph:
    """Barabasi-Albert preferential-attachment graph."""
    G = nx.barabasi_albert_graph(n=num_agents, m=_m_from_degree(), seed=seed)
    assert nx.is_connected(G), "BA graph should always be connected"
    return G


def _make_ws_graph(num_agents: int, seed: int) -> nx.Graph:
    """Watts-Strogatz small-world graph; retry until connected."""
    k = int(cfg.MEAN_DEGREE)
    return _retry_connected(lambda s: nx.watts_strogatz_graph(n=num_agents, k=k, p=WS_BETA, seed=s),
                            seed, "WS")


def _make_er_graph(num_agents: int, seed: int) -> nx.Graph:
    """Erdos-Renyi graph with mean degree d; retry until connected."""
    p = cfg.MEAN_DEGREE / (num_agents - 1)
    return _retry_connected(lambda s: nx.erdos_renyi_graph(n=num_agents, p=p, seed=s), seed, "ER")


def _make_sbm_graph(num_agents: int, seed: int) -> nx.Graph:
    """Stochastic block model with SBM_BLOCKS equal blocks and mean degree d;
    a fraction SBM_MU of each agent's expected links leave its block."""
    B = cfg.SBM_BLOCKS
    sizes = [num_agents // B + (1 if i < num_agents % B else 0) for i in range(B)]
    bs = num_agents / B
    d, mu = cfg.MEAN_DEGREE, cfg.SBM_MU
    p_in = min(1.0, d * (1 - mu) / max(1.0, bs - 1))
    p_out = min(1.0, d * mu / max(1.0, num_agents - bs))
    probs = [[p_in if i == j else p_out for j in range(B)] for i in range(B)]

    def make(s):
        G = nx.stochastic_block_model(sizes, probs, seed=s)
        # keep only nodes and edges: networkx stores the block partition as a
        # graph attribute (a list of sets), which the GraphML snapshot cannot hold
        H = nx.Graph()
        H.add_nodes_from(range(G.number_of_nodes()))
        H.add_edges_from(G.edges())
        return H
    return _retry_connected(make, seed, "SBM")


def _make_tree_graph(num_agents: int, seed: int) -> nx.Graph:
    """Uniform random labelled tree (hierarchy, no alternative paths)."""
    if hasattr(nx, "random_labeled_tree"):       # networkx >= 3.4
        return nx.random_labeled_tree(num_agents, seed=seed)
    return nx.random_tree(num_agents, seed=seed)


_BUILDERS = {
    "powerlaw_cluster": _make_plc_graph,
    "barabasi_albert": _make_ba_graph,
    "watts_strogatz": _make_ws_graph,
    "erdos_renyi": _make_er_graph,
    "sbm": _make_sbm_graph,
    "tree": _make_tree_graph,
}


def create_network(
    num_agents: int = NUM_AGENTS,
    seed: int = 42,
    topology: str = TOPOLOGY,
) -> nx.Graph:
    random.seed(seed)
    np.random.seed(seed)

    if topology not in _BUILDERS:
        raise ValueError(f"Unknown topology {topology!r}; choose from {TOPOLOGIES}")
    G = _BUILDERS[topology](num_agents, seed)
    if set(G.nodes()) != set(range(G.number_of_nodes())):   # keep original order otherwise
        G = nx.convert_node_labels_to_integers(G)

    # Assign edge attributes
    rng = np.random.default_rng(seed)
    for u, v in G.edges():
        G[u][v]["latency"]   = float(rng.uniform(1.0, 10.0))
        G[u][v]["bandwidth"] = float(rng.uniform(0.5, 5.0))

    return G


# ------------------------------------------------------------------ #
#  Agent builder                                                       #
# ------------------------------------------------------------------ #

def _capability_quota(num_agents: int) -> dict:
    """
    Decide how many agents hold each capability, following a Zipf
    distribution so that some capabilities are genuinely SCARCE.

    With exponent=1.5 and 100 agents over 8 capabilities this yields
    roughly {52, 18, 10, 7, 5, 4, 3, 2} holders — a 26x range between
    the most common and rarest capability. Routing to a rare capability
    then requires real multi-hop search.
    """
    n_caps  = len(CAPABILITIES)
    weights = np.array(
        [1.0 / ((i + 1) ** CAPABILITY_ZIPF_EXPONENT) for i in range(n_caps)]
    )
    weights = weights / weights.sum()

    quota = np.floor(weights * num_agents).astype(int)
    quota = np.maximum(quota, MIN_AGENTS_PER_CAPABILITY)

    # print("🚀 ~ _capability_quota ~ quota:", quota)

    # Reconcile so total assignments == num_agents (1 capability per agent)
    diff = num_agents - int(quota.sum())
    i = 0
    while diff != 0:
        # print("🚀 ~ _capability_quota ~ diff:", diff)
        idx = i % n_caps
        if diff > 0:
            quota[idx] += 1
            diff -= 1
        elif quota[idx] > MIN_AGENTS_PER_CAPABILITY:
            quota[idx] -= 1
            diff += 1
        i += 1

    # print("🚀 ~ _capability_quota ~ {CAPABILITIES[i]: int(quota[i]) for i in range(n_caps)}:", {CAPABILITIES[i]: int(quota[i]) for i in range(n_caps)})
    return {CAPABILITIES[i]: int(quota[i]) for i in range(n_caps)}


def create_agents(G: nx.Graph, seed: int = 42) -> Dict[int, Agent]:
    rng = np.random.default_rng(seed + 1)
    random.seed(seed + 2)

    nodes = list(G.nodes())

    # --- Assign capabilities according to the scarcity quota -------------
    quota = _capability_quota(len(nodes))
    cap_pool = []
    for cap, count in quota.items():
        cap_pool.extend([cap] * count)
    rng.shuffle(cap_pool)
    # Guard against off-by-one
    while len(cap_pool) < len(nodes):
        cap_pool.append(CAPABILITIES[0])
    cap_pool = cap_pool[:len(nodes)]

    agents = {}
    for i, node in enumerate(nodes):
        caps = {cap_pool[i]}

        # Extra capabilities if configured (default: none)
        extra = int(rng.integers(CAPS_PER_AGENT_MIN, CAPS_PER_AGENT_MAX + 1)) - 1
        if extra > 0:
            caps |= set(random.sample(CAPABILITIES, extra))

        # Congestion scenario: a fraction of agents become heavily loaded
        if CONGESTION_SCENARIO and rng.random() < CONGESTION_FRACTION:
            load = float(rng.beta(5, 1))          # heavy tail toward 1
        else:
            load = float(rng.uniform(0.0, 0.5))

        failed = FAILURE_RATE > 0 and rng.random() < FAILURE_RATE

        agents[node] = Agent(
            agent_id     = node,
            capabilities = caps,
            reliability  = float(rng.uniform(0.65, 0.99)),
            load         = load,
            resource     = float(rng.uniform(0.4, 1.0)),
            protocol     = random.choice(PROTOCOLS),
            failed       = failed,
        )

    return agents


def capability_distribution(agents: Dict[int, Agent]) -> dict:
    """Report how many agents hold each capability (for the paper)."""
    counts = {c: 0 for c in CAPABILITIES}
    for a in agents.values():
        for c in a.capabilities:
            counts[c] = counts.get(c, 0) + 1
    return counts


# ------------------------------------------------------------------ #
#  Public API                                                          #
# ------------------------------------------------------------------ #

def build_ioa_network(
    seed: int = 42,
    topology: str = TOPOLOGY,
    num_agents: int = NUM_AGENTS,
) -> Tuple[nx.Graph, Dict[int, Agent]]:
    G      = create_network(num_agents=num_agents, seed=seed, topology=topology)
    agents = create_agents(G, seed=seed)
    return G, agents