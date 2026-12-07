"""Matroid-CA: topological criticality analysis of Simoes Costa, Piazza and Mandel
(1990), based on matroid intersection, used as the topological baseline."""

import time
from itertools import combinations

import networkx as nx
import numpy as np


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
            for col in range(order):
                if frm - 1 != col and A[frm - 1][col]:
                    label = f"P{frm} ({frm}, {col + 1})"
                    edge_label_to_meas[label] = meas
                    label_in_T[label] = False
                    edges_P.append(
                        (
                            frm,
                            col + 1,
                            {
                                "From": frm,
                                "To": col + 1,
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


def _path(G, source, target):
    if source == target:
        return {"e": [], "v": []}
    try:
        nodes = nx.shortest_path(G, source=source, target=target)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {"e": [], "v": []}
    return {"e": list(zip(nodes[:-1], nodes[1:])), "v": nodes}


def flow_edges_kruskal(F, T, meas_in_T, label_in_T):
    edges = []
    for u, v, _, data in nx.tree.minimum_spanning_edges(
        F, weight="weight", algorithm="kruskal", data=True
    ):
        attrs = data.copy()
        meas_in_T[attrs["meas"]] = attrs["label"]
        label_in_T[attrs["label"]] = True
        edges.append((u, v, attrs))
    T.add_edges_from(edges)
    return T, meas_in_T, label_in_T


def matroid_intersection(P, T, meas_in_T, label_in_T, num_inj):
    inj_edges = {}
    B = nx.DiGraph()
    I = set()
    for k, (frm, to, data) in enumerate(P.edges(data=True), 1):
        data["index"] = k
        inj_edges[k] = (frm, to, data)
    color_in_T = {c: -1 for c in range(1, num_inj + 1)}

    while len(T.edges()) < len(T.nodes()) - 1:
        B.clear_edges()
        S_color, S_cycle = [], []
        search_B = True
        for idx, (frm, to, data) in inj_edges.items():
            if idx in I:
                continue
            insert = False
            if T.has_edge(frm, to) and data["type"] == "f":
                continue
            path = _path(T, frm, to)
            if path["e"]:
                for s, t in path["e"]:
                    if T[s][t]["type"] == "p":
                        B.add_edge(idx, T[s][t]["index"])
            else:
                S_cycle.append(idx)
                insert = True
            in_T = color_in_T[data["color"]]
            if in_T != -1:
                B.add_edge(in_T, idx)
            elif insert:
                T.add_edge(frm, to, **data)
                color_in_T[data["color"]] = idx
                I.add(idx)
                search_B = False
                break
            else:
                S_color.append(idx)
        if not search_B:
            continue
        best = {"e": [], "v": []}
        for s in S_color:
            for t in S_cycle:
                path = _path(B, s, t)
                if len(path["e"]) > 1:
                    if len(path["e"]) == 2:
                        best = path
                        break
                    if not best["e"] or len(path["e"]) < len(best["e"]):
                        best = path
            else:
                continue
            break
        if len(best["e"]) < 2:
            break
        for v in best["v"][1::2]:
            frm, to, data = inj_edges[v]
            T.remove_edge(frm, to)
            color_in_T[data["color"]] = -1
            I.remove(data["index"])
        for v in best["v"][0::2]:
            frm, to, data = inj_edges[v]
            T.add_edge(frm, to, **data)
            color_in_T[data["color"]] = v
            I.add(data["index"])

    for _, _, data in T.edges(data=True):
        if data["type"] == "p":
            meas_in_T[data["meas"]] = data["label"]
            label_in_T[data["label"]] = True
    return T, meas_in_T, label_in_T


def observable_spanning_tree(order, F, P, T, meas_in_T, label_in_T, num_inj):
    t0 = time.time()
    T, meas_in_T, label_in_T = flow_edges_kruskal(F, T, meas_in_T, label_in_T)
    if len(T.edges()) == order - 1:
        return True, T, meas_in_T, label_in_T, time.time() - t0
    T, meas_in_T, label_in_T = matroid_intersection(P, T, meas_in_T, label_in_T, num_inj)
    ok = len(T.edges()) == order - 1 and nx.is_tree(T)
    return ok, T, meas_in_T, label_in_T, time.time() - t0


def build_B_crit_and_search_C1s(F, P, T, meas_in_T, label_in_T, ignore=frozenset()):
    t0 = time.time()
    B = nx.DiGraph()
    X, Y, meas_in_X = set(), set(), set()
    nodes, edges = [], []
    for u, v, d in T.edges(data=True):
        if d["meas"] in ignore:
            continue
        meas_in_X.add(d["meas"])
        X.add(d["label"])
        nodes.append((d["label"], {"meas": d["meas"]}))
    for u, v, d in P.edges(data=True):
        label, meas = d["label"], d["meas"]
        if meas in ignore or label_in_T[label]:
            continue
        Y.add(label)
        nodes.append((label, {"meas": meas}))
        if meas_in_T[meas] != -1:
            edges.append((meas_in_T[meas], label))
        for s, t in _path(T, u, v)["e"]:
            edges.append((label, T[s][t]["label"]))
    for u, v, d in F.edges(data=True):
        label, meas = d["label"], d["meas"]
        if meas in ignore or label_in_T[label]:
            continue
        Y.add(label)
        nodes.append((label, {"meas": meas}))
        for s, t in _path(T, u, v)["e"]:
            edges.append((label, T[s][t]["label"]))
    B.add_nodes_from(nodes)
    B.add_edges_from(edges)

    sources = [vy for vy in Y if B.in_degree(vy) == 0]
    seen = set(sources)
    stack = list(sources)
    while stack:
        for w in B.successors(stack.pop()):
            if w not in seen:
                seen.add(w)
                stack.append(w)
    C1s = {B.nodes[vx]["meas"] for vx in X if vx not in seen}
    return C1s, meas_in_X, time.time() - t0


def _merge_intersecting(sets):
    merged = []
    for s in sets:
        for m in merged:
            if not s.isdisjoint(m):
                m |= s
                break
        else:
            merged.append(set(s))
    changed = True
    while changed:
        changed = False
        new = []
        for s in merged:
            for m in new:
                if not s.isdisjoint(m):
                    m |= s
                    changed = True
                    break
            else:
                new.append(s)
        merged = new
    return merged


def _label(row):
    f, t, ty = int(row[0]), int(row[1]), int(row[2])
    if f != t and ty == 1:
        return f"P{f}-{t}"
    if f != t and ty == 7:
        return f"I{f}-{t}"
    if f == t and ty == 2:
        return f"P{f}"
    if f == t and ty == 3:
        return f"A{f}"
    return None


def _without(F, P, excl):
    F_f = nx.MultiGraph()
    F_f.add_nodes_from(F.nodes())
    for u, v, d in F.edges(data=True):
        if d.get("meas") not in excl:
            F_f.add_edge(u, v, **d.copy())
    P_f = nx.MultiGraph()
    P_f.add_nodes_from(P.nodes())
    color, nc = {}, 0
    for u, v, d in P.edges(data=True):
        m = d.get("meas")
        if m not in excl and m not in color:
            nc += 1
            color[m] = nc
    for u, v, d in P.edges(data=True):
        m = d.get("meas")
        if m in excl:
            continue
        nd = d.copy()
        nd["color"] = color[m]
        P_f.add_edge(u, v, **nd)
    return F_f, P_f, nc


def search_C2s_and_Csets(A, Meas, C1s, F, P, T, meas_in_T, label_in_T, meas_in_X):
    t0 = time.time()
    nbus = np.shape(A)[0]
    labels, seen = [], set()
    for row in Meas:
        lb = _label(row)
        if lb is not None and lb not in seen:
            seen.add(lb)
            labels.append(lb)
    angles = [l for l in labels if l.startswith("A")]
    in_cset = set()
    Csets = []
    for z in labels:
        if z in C1s or z in in_cset:
            continue
        if z not in meas_in_X:
            C1s_z, _, _ = build_B_crit_and_search_C1s(F, P, T, meas_in_T, label_in_T, {z})
        else:
            has_ang = any(a != z for a in angles)
            T_z = nx.Graph()
            T_z.add_nodes_from(range(nbus + 1) if has_ang else range(1, nbus + 1))
            F_z, P_z, num_inj_z = _without(F, P, {z})
            meas_z, label_z = {}, {}
            for _, _, d in F_z.edges(data=True):
                meas_z[d["meas"]] = -1
                label_z[d["label"]] = False
            for _, _, d in P_z.edges(data=True):
                meas_z.setdefault(d["meas"], -1)
                label_z[d["label"]] = False
            ok, T_z, meas_z, label_z, _ = observable_spanning_tree(
                nbus + (1 if has_ang else 0), F_z, P_z, T_z, meas_z, label_z, num_inj_z
            )
            if not ok:
                continue
            C1s_z, _, _ = build_B_crit_and_search_C1s(F_z, P_z, T_z, meas_z, label_z)
        new = set(C1s_z) - C1s - {z}
        if new:
            Csets.append({z} | new)
            in_cset |= {z} | new
    Csets = _merge_intersecting(Csets)
    C2s = [pair for cset in Csets for pair in combinations(cset, 2)]
    return C2s, Csets, time.time() - t0


def matroid_ca(A, Meas, kmax=2):
    order, F, P, T, _, meas_in_T, label_in_T, num_inj, tt_build = build_graphs(A, Meas)
    ok, T, meas_in_T, label_in_T, tt_ost = observable_spanning_tree(
        order, F, P, T, meas_in_T, label_in_T, num_inj
    )
    if not ok:
        raise ValueError("The measuring system is not observable.")
    C1s, meas_in_X, tt_c1 = build_B_crit_and_search_C1s(F, P, T, meas_in_T, label_in_T)
    C2s, Csets, tt_c2 = [], [], 0.0
    if kmax > 1:
        C2s, Csets, tt_c2 = search_C2s_and_Csets(
            A, Meas, C1s, F, P, T, meas_in_T, label_in_T, meas_in_X
        )
    times = {"build": tt_build, "ost": tt_ost, "C1s": tt_c1, "C2s": tt_c2}
    return {"C1s": C1s, "C2s": C2s, "Csets": Csets, "times": times}
