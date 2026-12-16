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
    G = nx.powerlaw_cluster_graph(n=num_agents, m=_m_from_degree(), p=cfg.PLC_P, seed=seed)
    assert nx.is_connected(G), "power-law cluster graph should always be connected"
    return G


def _make_ba_graph(num_agents: int, seed: int) -> nx.Graph:
    G = nx.barabasi_albert_graph(n=num_agents, m=_m_from_degree(), seed=seed)
    assert nx.is_connected(G), "BA graph should always be connected"
    return G


def _make_ws_graph(num_agents: int, seed: int) -> nx.Graph:
    k = int(cfg.MEAN_DEGREE)
    return _retry_connected(lambda s: nx.watts_strogatz_graph(n=num_agents, k=k, p=WS_BETA, seed=s),
                            seed, "WS")


def _make_er_graph(num_agents: int, seed: int) -> nx.Graph:
    p = cfg.MEAN_DEGREE / (num_agents - 1)
    return _retry_connected(lambda s: nx.erdos_renyi_graph(n=num_agents, p=p, seed=s), seed, "ER")


def _make_sbm_graph(num_agents: int, seed: int) -> nx.Graph:
    B = cfg.SBM_BLOCKS
    sizes = [num_agents // B + (1 if i < num_agents % B else 0) for i in range(B)]
    bs = num_agents / B
    d, mu = cfg.MEAN_DEGREE, cfg.SBM_MU
    p_in = min(1.0, d * (1 - mu) / max(1.0, bs - 1))
    p_out = min(1.0, d * mu / max(1.0, num_agents - bs))
    probs = [[p_in if i == j else p_out for j in range(B)] for i in range(B)]

    def make(s):
        G = nx.stochastic_block_model(sizes, probs, seed=s)
        H = nx.Graph()
        H.add_nodes_from(range(G.number_of_nodes()))
        H.add_edges_from(G.edges())
        return H
    return _retry_connected(make, seed, "SBM")


def _make_tree_graph(num_agents: int, seed: int) -> nx.Graph:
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
    if set(G.nodes()) != set(range(G.number_of_nodes())):
        G = nx.convert_node_labels_to_integers(G)

    rng = np.random.default_rng(seed)
    for u, v in G.edges():
        G[u][v]["latency"]   = float(rng.uniform(1.0, 10.0))
        G[u][v]["bandwidth"] = float(rng.uniform(0.5, 5.0))

    return G

def _capability_quota(num_agents: int) -> dict:
    n_caps  = len(CAPABILITIES)
    weights = np.array(
        [1.0 / ((i + 1) ** CAPABILITY_ZIPF_EXPONENT) for i in range(n_caps)]
    )
    weights = weights / weights.sum()

    quota = np.floor(weights * num_agents).astype(int)
    quota = np.maximum(quota, MIN_AGENTS_PER_CAPABILITY)
    diff = num_agents - int(quota.sum())
    i = 0
    while diff != 0:
        idx = i % n_caps
        if diff > 0:
            quota[idx] += 1
            diff -= 1
        elif quota[idx] > MIN_AGENTS_PER_CAPABILITY:
            quota[idx] -= 1
            diff += 1
        i += 1
    return {CAPABILITIES[i]: int(quota[i]) for i in range(n_caps)}


def create_agents(G: nx.Graph, seed: int = 42) -> Dict[int, Agent]:
    rng = np.random.default_rng(seed + 1)
    random.seed(seed + 2)

    nodes = list(G.nodes())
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
        extra = int(rng.integers(CAPS_PER_AGENT_MIN, CAPS_PER_AGENT_MAX + 1)) - 1
        if extra > 0:
            caps |= set(random.sample(CAPABILITIES, extra))
        if CONGESTION_SCENARIO and rng.random() < CONGESTION_FRACTION:
            load = float(rng.beta(5, 1))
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

def build_ioa_network(
    seed: int = 42,
    topology: str = TOPOLOGY,
    num_agents: int = NUM_AGENTS,
) -> Tuple[nx.Graph, Dict[int, Agent]]:
    G      = create_network(num_agents=num_agents, seed=seed, topology=topology)
    agents = create_agents(G, seed=seed)
    return G, agents