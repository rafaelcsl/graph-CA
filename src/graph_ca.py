"""Graph-CA: topological identification of critical measurements (C1s),
critical pairs (C2s) and critical sets (Csets) of a measuring system."""

import sys
import time
from collections import defaultdict, deque
from itertools import combinations

import networkx as nx
import numpy as np


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent, rank, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]:
        rank[ra] += 1


def build_graphs(A, Meas):
    order = np.size(A, 0)
    F = nx.MultiGraph()
    P = nx.MultiGraph()
    T = nx.Graph()
    edge_label_to_meas = {}
    meas_in_T = {}
    label_in_T = {}
    num_inj = 0
    edges_F = []
    edges_P = []
    remove_zero = True
    T.add_nodes_from(range(order + 1))

    t0 = time.time()
    for row in Meas:
        frm, to, typ = int(row[0]), int(row[1]), int(row[2])
        if frm != to and A[frm - 1, to - 1] and typ in (1, 7):
            label = ("P" if typ == 1 else "I") + f"{frm}-{to}"
            edges_F.append((frm, to, {"type": "f", "weight": 1, "label": label, "meas": label}))
            meas_in_T[label] = -1
            label_in_T[label] = False
        if frm == to and typ == 3:
            remove_zero = False
            label = f"A{frm}"
            edges_F.append((frm, 0, {"type": "f", "weight": 1, "label": label, "meas": label}))
            meas_in_T[label] = -1
            label_in_T[label] = False
        if frm == to and typ == 2:
            num_inj += 1
            meas = f"P{frm}"
            meas_in_T[meas] = -1
            for col in np.flatnonzero(A[frm - 1]):
                if col == frm - 1:
                    continue
                nbr = int(col) + 1
                label = f"P{frm} ({frm}, {nbr})"
                edge_label_to_meas[label] = meas
                label_in_T[label] = False
                edges_P.append(
                    (
                        frm,
                        nbr,
                        {
                            "From": frm,
                            "To": nbr,
                            "type": "p",
                            "weight": 1,
                            "label": label,
                            "meas": meas,
                            "color": num_inj,
                        },
                    )
                )
    F.add_edges_from(edges_F)
    P.add_edges_from(edges_P)
    if remove_zero:
        T.remove_node(0)
    else:
        order += 1
    tt_build = time.time() - t0
    return order, F, P, T, edge_label_to_meas, meas_in_T, label_in_T, num_inj, tt_build


def flow_edges_bfs(F, T, meas_in_T, label_in_T):
    visited = set()
    edges_T = []
    roots = ([0] if 0 in F else []) + [n for n in F if n != 0]
    for start in roots:
        if start in visited:
            continue
        visited.add(start)
        queue = deque([start])
        while queue:
            parent = queue.popleft()
            for child in F[parent]:
                if child in visited:
                    continue
                meas = F[parent][child][0]["meas"]
                label = F[parent][child][0]["label"]
                edges_T.append(
                    (parent, child, {"type": "f", "weight": 1, "label": label, "meas": meas})
                )
                meas_in_T[meas] = label
                label_in_T[label] = True
                visited.add(child)
                queue.append(child)
    T.add_edges_from(edges_T)
    return T, meas_in_T, label_in_T


def contract_P(P, T):
    parent = {n: n for n in T.nodes()}
    rank = {n: 0 for n in T.nodes()}
    for u, v in T.edges():
        _union(parent, rank, u, v)

    def rep(n):
        return _find(parent, n) if n in parent else n

    P_red = nx.MultiGraph()
    for u, v, data in P.edges(data=True):
        ru, rv = rep(u), rep(v)
        if ru != rv:
            d = dict(data)
            d["From"], d["To"] = u, v
            P_red.add_edge(ru, rv, **d)
    return P_red


def _find_bridges(P_red):
    adj = {}
    for u, v, k, data in P_red.edges(keys=True, data=True):
        eid = (frozenset((u, v)), k)
        adj.setdefault(u, []).append((v, eid, data))
        adj.setdefault(v, []).append((u, eid, data))
    disc, low, bridges, timer = {}, {}, [], [0]
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10 * len(adj) + 1000))

    def dfs(u, parent_eid):
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v, eid, data in adj.get(u, []):
            if eid == parent_eid:
                continue
            if v in disc:
                low[u] = min(low[u], disc[v])
            else:
                dfs(v, eid)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    bridges.append((u, v, eid[1], data))

    for node in list(adj):
        if node not in disc:
            dfs(node, None)
    return bridges


def _recontract(P_red, T):
    parent = {n: n for n in T.nodes()}
    rank = {n: 0 for n in T.nodes()}
    for u, v in T.edges():
        _union(parent, rank, u, v)

    def rep(n):
        return _find(parent, n) if n in parent else n

    new_P = nx.MultiGraph()
    for u, v, data in P_red.edges(data=True):
        ru, rv = rep(u), rep(v)
        if ru != rv:
            d = dict(data)
            d["From"] = data.get("From", u)
            d["To"] = data.get("To", v)
            new_P.add_edge(ru, rv, **d)
    return new_P


def bridge_processing(P_red, T, meas_in_T, label_in_T, order):
    while True:
        bridges = _find_bridges(P_red)
        if not bridges:
            break
        bridge_meas = [data.get("meas") for _, _, _, data in bridges]
        if len(bridge_meas) != len(set(bridge_meas)):
            return P_red, T, meas_in_T, label_in_T, False
        for u, v, k, data in bridges:
            meas, label = data.get("meas"), data.get("label")
            T.add_edge(u, v, type="p", weight=1, label=label, meas=meas)
            meas_in_T[meas] = label
            label_in_T[label] = True
            if len(T.edges()) == order - 1:
                return P_red, T, meas_in_T, label_in_T, True
            P_red.remove_edges_from(
                [
                    (a, b, key)
                    for a, b, key, d in P_red.edges(keys=True, data=True)
                    if d.get("meas") == meas
                ]
            )
        P_red = _recontract(P_red, T)
    return P_red, T, meas_in_T, label_in_T, None


def matroid_intersection(P_red, T, meas_in_T, label_in_T):
    inj_edges = {}
    for i, (u, v, data) in enumerate(P_red.edges(data=True), 1):
        d = dict(data)
        d["index"] = i
        inj_edges[i] = (u, v, d)
    nodes = list(P_red.nodes())
    target = len(nodes) - 1
    color_count = defaultdict(int)
    for _, _, data in P_red.edges(data=True):
        color_count[data["color"]] += 1
    static_order = sorted(inj_edges, key=lambda i: (color_count[inj_edges[i][2]["color"]], i))
    adj = {n: defaultdict(int) for n in nodes}
    edge_idx = defaultdict(list)
    color_in_I = defaultdict(set)
    I = set()
    not_in_I = set(inj_edges)

    def get_path(start, end):
        if start == end:
            return []
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            node, path = queue.popleft()
            for nbr in adj[node]:
                if nbr == end:
                    return path + [(node, nbr)]
                if nbr not in seen:
                    seen.add(nbr)
                    queue.append((nbr, path + [(node, nbr)]))
        return None

    def augmenting_path(exchange, sources, targets):
        if not sources:
            return None
        queue = deque([[s] for s in sources])
        seen = set(sources)
        while queue:
            path = queue.popleft()
            if path[-1] in targets:
                return path
            for nbr in exchange.get(path[-1], ()):
                if nbr not in seen:
                    seen.add(nbr)
                    queue.append(path + [nbr])
        return None

    def add(idx):
        u, v, data = inj_edges[idx]
        adj[u][v] += 1
        adj[v][u] += 1
        edge_idx[frozenset((u, v))].append(idx)
        color_in_I[data["color"]].add(idx)
        I.add(idx)
        not_in_I.discard(idx)

    def remove(idx):
        u, v, data = inj_edges[idx]
        adj[u][v] -= 1
        if adj[u][v] == 0:
            del adj[u][v]
        adj[v][u] -= 1
        if adj[v][u] == 0:
            del adj[v][u]
        key = frozenset((u, v))
        edge_idx[key].remove(idx)
        if not edge_idx[key]:
            del edge_idx[key]
        color_in_I[data["color"]].discard(idx)
        I.discard(idx)
        not_in_I.add(idx)

    while len(I) < target:
        added = False
        for idx in static_order:
            if idx in I:
                continue
            u, v, data = inj_edges[idx]
            if color_in_I[data["color"]]:
                continue
            if get_path(u, v) is None:
                add(idx)
                added = True
                if len(I) == target:
                    break
        if len(I) == target:
            break
        if added:
            continue
        V_color, V_cycle, exchange = [], [], {}
        for idx in not_in_I:
            u, v, data = inj_edges[idx]
            same_color = color_in_I[data["color"]]
            if not same_color:
                V_color.append(idx)
            else:
                exchange.setdefault(next(iter(same_color)), set()).add(idx)
            path = get_path(u, v)
            if path is None:
                V_cycle.append(idx)
            else:
                for a, b in path:
                    for in_idx in edge_idx[frozenset((a, b))]:
                        exchange.setdefault(idx, set()).add(in_idx)
        path = augmenting_path(exchange, V_color, set(V_cycle))
        if not path:
            break
        for idx in path[1::2]:
            remove(idx)
        for idx in path[0::2]:
            add(idx)

    edges_T = []
    for idx in I:
        _, _, data = inj_edges[idx]
        edges_T.append(
            (
                data["From"],
                data["To"],
                {"type": "p", "weight": 1, "label": data["label"], "meas": data["meas"]},
            )
        )
        meas_in_T[data["meas"]] = data["label"]
        label_in_T[data["label"]] = True
    T.add_edges_from(edges_T)
    return T, meas_in_T, label_in_T


def observable_spanning_tree(order, F, P, T, meas_in_T, label_in_T):
    t0 = time.time()
    T, meas_in_T, label_in_T = flow_edges_bfs(F, T, meas_in_T, label_in_T)
    if len(T.edges()) == order - 1:
        return True, T, meas_in_T, label_in_T, time.time() - t0
    P_red = contract_P(P, T)
    if len(P_red.edges()) == 0 or not nx.is_connected(P_red):
        return False, T, meas_in_T, label_in_T, time.time() - t0
    P_red, T, meas_in_T, label_in_T, done = bridge_processing(
        P_red, T, meas_in_T, label_in_T, order
    )
    if done is not None:
        return done, T, meas_in_T, label_in_T, time.time() - t0
    if len(P_red.edges()) == 0 or not nx.is_connected(P_red):
        return False, T, meas_in_T, label_in_T, time.time() - t0
    T, meas_in_T, label_in_T = matroid_intersection(P_red, T, meas_in_T, label_in_T)
    ok = len(T.edges()) == order - 1 and nx.is_tree(T)
    return ok, T, meas_in_T, label_in_T, time.time() - t0


def _tree_path_edges(T, source, target):
    if source == target:
        return []
    try:
        nodes = nx.shortest_path(T, source=source, target=target)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []
    return list(zip(nodes[:-1], nodes[1:]))


def search_C1s(F, P, T, meas_in_T, label_in_T):
    t0 = time.time()
    B = nx.DiGraph()
    X = set()
    for _, _, d in T.edges(data=True):
        X.add(d["label"])
        B.add_node(d["label"], partition="X", meas=d["meas"])
    for u, v, d in P.edges(data=True):
        label, meas = d["label"], d["meas"]
        if label_in_T[label]:
            continue
        is_source = meas_in_T[meas] == -1
        B.add_node(label, partition="Y", meas=meas, is_source=is_source)
        if not is_source:
            B.add_edge(meas_in_T[meas], label)
        for s, t in _tree_path_edges(T, u, v):
            B.add_edge(label, T[s][t]["label"])
    for u, v, d in F.edges(data=True):
        label, meas = d["label"], d["meas"]
        if label_in_T[label]:
            continue
        B.add_node(label, partition="Y", meas=meas, is_source=True)
        for s, t in _tree_path_edges(T, u, v):
            B.add_edge(label, T[s][t]["label"])

    sources_by_meas = {}
    for n, d in B.nodes(data=True):
        if d.get("partition") == "Y" and d.get("is_source", False):
            sources_by_meas.setdefault(d["meas"], set()).add(n)
    F_Y = {vx: set() for vx in X}
    for meas, srcs in sources_by_meas.items():
        seen = set(srcs)
        queue = deque(srcs)
        while queue:
            node = queue.popleft()
            if node in X:
                F_Y[node].add(meas)
            for nbr in B.successors(node):
                if nbr not in seen:
                    seen.add(nbr)
                    queue.append(nbr)
    C1s = {B.nodes[vx]["meas"] for vx in X if not F_Y[vx]}
    return C1s, B, X, F_Y, time.time() - t0


def search_C2s_and_Csets(C1s, B_crit, X_crit, edge_label_to_meas, F_Y):
    t0 = time.time()

    def to_meas(label):
        return edge_label_to_meas.get(label, label)

    B = B_crit.copy()
    X = set()
    removed = []
    for vx in X_crit:
        if to_meas(vx) in C1s:
            removed.extend(B_crit.successors(vx))
            removed.append(vx)
        else:
            X.add(vx)
    B.remove_nodes_from(removed)
    preds = {vx: set(B.predecessors(vx)) for vx in X}
    succs = {vx: set(B.successors(vx)) for vx in X}
    X_sorted = sorted(X)

    parent, rank = {}, {}

    def merge(meas_set):
        it = iter(meas_set)
        first = next(it)
        parent.setdefault(first, first)
        rank.setdefault(first, 0)
        for m in it:
            parent.setdefault(m, m)
            rank.setdefault(m, 0)
            _union(parent, rank, first, m)

    visited = set()
    counts = {"C2-XY-1": 0, "C2-XY-2": 0, "C2-XX": 0}

    for vx in X_sorted:
        m_vx = to_meas(vx)
        reaching = {m for m in F_Y.get(vx, set()) if m not in C1s and m != m_vx}
        if len(reaching) == 1:
            merge({m_vx, next(iter(reaching))})
            counts["C2-XY-1"] += 1
            visited.add(vx)

    for vx in X_sorted:
        if vx in visited:
            continue
        involved = {to_meas(vx)} | {to_meas(p) for p in preds[vx]}
        if len(involved) == 2:
            merge(involved)
            counts["C2-XY-2"] += 1
            visited.add(vx)

    inj_meas = set(edge_label_to_meas.values())
    buckets = {}
    for vx in X_sorted:
        if vx in visited:
            continue
        key = frozenset(p for p in preds[vx] if to_meas(p) not in inj_meas)
        buckets.setdefault(key, []).append(vx)
    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        local = {vx: vx for vx in bucket}

        def local_find(x):
            while local[x] != x:
                local[x] = local[local[x]]
                x = local[x]
            return x

        for i, vxk in enumerate(bucket):
            for vxm in bucket[i + 1 :]:
                xi = succs[vxk] | succs[vxm]
                if preds[vxk] - xi == preds[vxm] - xi:
                    rk, rm = local_find(vxk), local_find(vxm)
                    if rk != rm:
                        local[rk] = rm
        groups = {}
        for vx in bucket:
            groups.setdefault(local_find(vx), []).append(vx)
        for vxs in groups.values():
            if len(vxs) < 2:
                continue
            merge({to_meas(vx) for vx in vxs})
            counts["C2-XX"] += len(vxs)
            visited.update(vxs)

    groups = {}
    for m in parent:
        groups.setdefault(_find(parent, m), set()).add(m)
    Csets = list(groups.values())
    tt = time.time() - t0
    C2s = [pair for cset in Csets for pair in combinations(cset, 2)]
    return C2s, Csets, tt, counts


def graph_ca(A, Meas, kmax=2):
    order, F, P, T, label_to_meas, meas_in_T, label_in_T, _, tt_build = build_graphs(A, Meas)
    ok, T, meas_in_T, label_in_T, tt_ost = observable_spanning_tree(
        order, F, P, T, meas_in_T, label_in_T
    )
    if not ok:
        raise ValueError("The measuring system is not observable.")
    C1s, B_crit, X_crit, F_Y, tt_c1 = search_C1s(F, P, T, meas_in_T, label_in_T)
    C2s, Csets, tt_c2, counts = [], [], 0.0, {}
    if kmax > 1:
        C2s, Csets, tt_c2, counts = search_C2s_and_Csets(C1s, B_crit, X_crit, label_to_meas, F_Y)
    times = {"build": tt_build, "ost": tt_ost, "C1s": tt_c1, "C2s": tt_c2}
    return {"C1s": C1s, "C2s": C2s, "Csets": Csets, "times": times, "pattern_counts": counts}
