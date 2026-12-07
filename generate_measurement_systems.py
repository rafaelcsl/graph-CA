"""Regenerates the 80 measuring systems of the paper (5 numbers of cuts k x 4
redundancy levels per grid). With the fixed seeds below, the output is identical
to data/measurement_systems. Output goes to results/generated_measurement_systems."""

import math
import os
import random
import sys
import warnings

import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from io_utils import load_network

K_VALUES = [0, 1, 2, 3, 5]
REDUNDANCY = {
    "ieee-118-bus": ("ieee-118-bus", [0.16, 0.22, 0.27, 0.32]),
    "ieee-300-bus": ("ieee-300-bus", [0.17, 0.23, 0.28, 0.34]),
    "polish-2383-bus": ("polish_network_2383_bus", [0.19, 0.26, 0.32, 0.38]),
    "pegase-9241-bus": ("case_9241_bus", [0.15, 0.20, 0.25, 0.30]),
}
MIN_COMPONENT_SIZE = 3
SEED = 42


class UnionFind:
    def __init__(self, elements):
        self.parent = {e: e for e in elements}
        self.rank = {e: 0 for e in elements}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def network_graph(A):
    G = nx.Graph()
    for i, j in zip(*np.where(A == 1)):
        if i < j:
            G.add_edge(i + 1, j + 1)
    return G


def partition(G, k, min_component_size, seed):
    rng = random.Random(seed)
    if k == 0:
        Gw = G.copy()
        for u, v in Gw.edges():
            Gw[u][v]["weight"] = rng.random()
        T = nx.minimum_spanning_tree(Gw, weight="weight")
        return {"removed": [], "F_trees": [T.copy()], "H": G.copy(), "H_components": [G.copy()]}
    k_max = max(0, G.number_of_nodes() // max(min_component_size, 1) - 1)
    if k > k_max:
        warnings.warn(f"k={k} exceeds the structural maximum {k_max}; using k={k_max}.")
        k = k_max
    Gw = G.copy()
    for u, v in Gw.edges():
        Gw[u][v]["weight"] = rng.random()
    T = nx.minimum_spanning_tree(Gw, weight="weight")
    eligible = [(u, v) for u, v in T.edges() if T.degree(u) != 1 and T.degree(v) != 1]
    rng.shuffle(eligible)
    removed, used = [], set()
    for u, v in eligible:
        if len(removed) >= k:
            break
        if u not in used and v not in used:
            removed.append((u, v))
            used.update((u, v))
    if len(removed) < k:
        warnings.warn(f"Only {len(removed)} disjoint edges could be cut (k={k}).")
    F = T.copy()
    F.remove_edges_from(removed)
    F_trees = [F.subgraph(c).copy() for c in nx.connected_components(F)]
    H = nx.Graph()
    for comp in nx.connected_components(F):
        H = nx.compose(H, G.subgraph(comp).copy())
    H_components = [H.subgraph(c).copy() for c in nx.connected_components(H)]
    return {"removed": removed, "F_trees": F_trees, "H": H, "H_components": H_components}


def crucial_flows(F_trees, seed):
    rng = random.Random(seed)
    meas = []
    for tree in F_trees:
        for u, v in tree.edges():
            meas.append([u, v, 1] if rng.random() < 0.5 else [v, u, 1])
    return meas


def crucial_injections(H_components, removed, seed):
    rng = random.Random(seed)
    comp_of = {n: i for i, comp in enumerate(H_components) for n in comp.nodes()}
    uf = UnionFind(range(len(H_components)))
    meas, buses = [], set()
    shuffled = removed.copy()
    rng.shuffle(shuffled)
    for u, v in shuffled:
        cu, cv = comp_of[u], comp_of[v]
        if uf.find(cu) == uf.find(cv):
            continue
        u, v = int(u), int(v)
        if u not in buses and v not in buses:
            chosen = rng.choice([u, v])
        elif u not in buses:
            chosen = u
        elif v not in buses:
            chosen = v
        else:
            uf.union(cu, cv)
            continue
        meas.append([chosen, chosen, 2])
        buses.add(chosen)
        uf.union(cu, cv)
    return meas, buses


def redundant_flows(H, existing, n_red, seed):
    rng = random.Random(seed)
    candidates = []
    for u, v in H.edges():
        if (u, v) not in existing:
            candidates.append((u, v))
        if (v, u) not in existing:
            candidates.append((v, u))
    n_red = min(n_red, len(candidates))
    rng.shuffle(candidates)
    meas, allocated = [], set()
    for d in candidates:
        if len(meas) >= n_red:
            break
        if d not in allocated:
            meas.append([d[0], d[1], 1])
            allocated.add(d)
    return meas


def redundant_injections(G, buses, n_red, seed):
    rng = random.Random(seed)
    free = sorted({int(n) for n in G.nodes()} - {int(b) for b in buses})
    return [[b, b, 2] for b in rng.sample(free, min(n_red, len(free)))]


def measuring_system(G, k, redundancy, min_component_size, seed):
    rng = random.Random(seed)
    s_part, s_cf, s_ci, s_rf, s_ri = (rng.randint(0, 2**31) for _ in range(5))
    part = partition(G, k, min_component_size, s_part)
    m_cf = crucial_flows(part["F_trees"], s_cf)
    m_ci, inj_buses = crucial_injections(part["H_components"], part["removed"], s_ci)
    flows = {(m[0], m[1]) for m in m_cf}
    flow_slots = sum(((u, v) not in flows) + ((v, u) not in flows) for u, v in part["H"].edges())
    inj_slots = len(set(G.nodes()) - inj_buses)
    m_rf = redundant_flows(part["H"], flows, int(math.floor(flow_slots * redundancy)), s_rf)
    m_ri = redundant_injections(G, inj_buses, int(math.floor(inj_slots * redundancy)), s_ri)
    meas = m_cf + m_ci + m_rf + m_ri
    stats = {
        "components": len(part["H_components"]),
        "flows": len(m_cf) + len(m_rf),
        "injections": sum(1 for x in meas if x[2] == 2),
    }
    return meas, stats


def main():
    out_root = os.path.join(ROOT, "results", "generated_measurement_systems")
    for grid, (prefix, levels) in REDUNDANCY.items():
        G = network_graph(load_network(os.path.join(ROOT, "data", "networks", f"{grid}.csv")))
        os.makedirs(os.path.join(out_root, grid), exist_ok=True)
        for rf in levels:
            for k in K_VALUES:
                meas, st = measuring_system(
                    G, k, rf, MIN_COMPONENT_SIZE, SEED + 1000 * k + int(round(rf * 100))
                )
                name = (
                    f"{prefix}_k{k}_rf{int(round(rf * 100)):02d}_comp{st['components']}"
                    f"_fl{st['flows']}_inj{st['injections']}.txt"
                )
                with open(os.path.join(out_root, grid, name), "w") as f:
                    for m in sorted(meas, key=lambda x: (x[2], x[0], x[1])):
                        f.write(f"{m[0]},{m[1]},{m[2]}\n")
        print(f"{grid}: {len(levels) * len(K_VALUES)} measuring systems")


if __name__ == "__main__":
    main()
