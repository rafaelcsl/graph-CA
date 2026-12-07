"""Cov-CA: numerical criticality analysis based on the residual covariance matrix,
used as the numerical reference. Branch susceptances are drawn at random (fixed
seed) so that H has the generic rank of the measuring system."""

import time
from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

TOL_C1 = 1e-10
TOL_TUPLE = 1e-8
B_SEED = 12345
B_RANGE = (1.0, 10.0)


def build_H(A, Meas):
    nbus = np.shape(A)[0]
    nmeas = np.shape(Meas)[0]
    has_ref = False
    labels = []
    rng = np.random.default_rng(B_SEED)
    ii, jj = np.nonzero(np.triu(A, 1))
    bvals = rng.uniform(B_RANGE[0], B_RANGE[1], size=ii.size)
    b = {}
    for i, j, v in zip(ii, jj, bvals):
        b[int(i), int(j)] = b[int(j), int(i)] = float(v)
    H = np.zeros((nmeas + 1, nbus), np.float64)
    H[nmeas, 0] = 1
    for k, row in enumerate(Meas):
        frm, to, typ = int(row[0]), int(row[1]), int(row[2])
        if frm != to and A[frm - 1][to - 1]:
            H[k, frm - 1] = b[frm - 1, to - 1]
            H[k, to - 1] = -b[frm - 1, to - 1]
            if typ in (1, 7):
                labels.append(("P" if typ == 1 else "I") + f"{frm}-{to}")
        elif frm == to and typ == 2:
            for col in np.flatnonzero(A[frm - 1, :]):
                if col == frm - 1:
                    continue
                H[k, col] = -b[frm - 1, int(col)]
                H[k, frm - 1] += b[frm - 1, int(col)]
            labels.append(f"P{frm}")
        elif frm == to and typ == 3:
            has_ref = True
            H[k, frm - 1] = 1
            labels.append(f"A{frm}")
    if has_ref:
        H = H[:-1, :]
    return H, labels, has_ref


def residual_covariance(H):
    t0 = time.time()
    G = H.T @ H
    t1 = time.time()
    try:
        cho = cho_factor(G, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        raise ValueError("The measuring system is not observable.")
    tt_obs = time.time() - t1
    E = H @ cho_solve(cho, H.T, check_finite=False)
    E *= -1.0
    E[np.diag_indices_from(E)] += 1.0
    tt_build = time.time() - t0 - tt_obs
    return E, tt_build, tt_obs


def is_critical_tuple(block, tol=TOL_TUPLE):
    m = len(block)
    if m == 2:
        a, d, c = block[0, 0], block[1, 1], block[0, 1]
        if a <= TOL_C1 or d <= TOL_C1:
            return True
        return a * d - c * c <= tol * a * d
    s = 1.0 / np.sqrt(np.diag(block))
    block = block * s[:, None] * s[None, :]
    for i in range(m):
        piv = abs(block[i:, i]).argmax() + i
        if abs(block[piv, i]) <= tol:
            return True
        if i < m - 1:
            if piv != i:
                block[[i, piv]] = block[[piv, i]]
            for r in range(i + 1, m):
                ratio = block[r, i] / block[i, i]
                block[r, i] = 0.0
                for c in range(i + 1, m):
                    block[r, c] -= ratio * block[i, c]
    return False


def search_C1s(E, labels, has_ref):
    t0 = time.time()
    diag = np.diag(E) if has_ref else np.diag(E[:-1, :-1])
    zero = np.where(diag < TOL_C1)[0]
    C1s = [labels[i] for i in zero]
    zero_set = set(zero.tolist())
    remaining = [l for i, l in enumerate(labels) if i not in zero_set]
    keep = np.array([i for i in range(E.shape[0]) if i not in zero_set])
    E = E[np.ix_(keep, keep)]
    return C1s, E, remaining, time.time() - t0


def search_Cks(kmax, E, labels):
    found_sets = []
    tuples = []
    times = []
    for k in range(2, kmax + 1):
        t0 = time.time()
        prune = list(found_sets)
        for tup in combinations(range(len(labels)), k):
            tup = list(tup)
            s = frozenset(tup)
            if not any(p <= s for p in prune):
                if is_critical_tuple(E[np.ix_(tup, tup)]):
                    found_sets.append(s)
                    tuples.append([labels[i] for i in tup])
        times.append(time.time() - t0)
    return tuples, times


def merge_pairs(pairs):
    csets = []
    for pair in pairs:
        p = set(pair)
        for c in csets:
            if not p.isdisjoint(c):
                c.update(p)
                break
        else:
            csets.append(p)
    i = 0
    while i < len(csets):
        j = i + 1
        while j < len(csets):
            if not csets[i].isdisjoint(csets[j]):
                csets[i].update(csets[j])
                del csets[j]
            else:
                j += 1
        i += 1
    return csets


def warmup():
    X = np.random.default_rng(0).standard_normal((64, 48))
    G = X.T @ X
    cho_solve(cho_factor(G, lower=True, check_finite=False), X.T, check_finite=False)
    is_critical_tuple(np.array([[1.0, 0.9], [0.9, 1.0]]))


def cov_ca(A, Meas, kmax=2):
    t0 = time.time()
    H, labels, has_ref = build_H(A, Meas)
    tt_H = time.time() - t0
    E, tt_build, tt_obs = residual_covariance(H)
    del H
    C1s, E, labels, tt_c1 = search_C1s(E, labels, has_ref)
    C2s, Csets, tt_c2 = [], [], 0.0
    if kmax > 1:
        C2s, tts = search_Cks(kmax, E, labels)
        t1 = time.time()
        Csets = merge_pairs(C2s)
        tt_c2 = tts[0] + time.time() - t1
    times = {"build": tt_H + tt_build, "observability": tt_obs, "C1s": tt_c1, "C2s": tt_c2}
    return {"C1s": set(C1s), "C2s": [tuple(p) for p in C2s], "Csets": Csets, "times": times}
