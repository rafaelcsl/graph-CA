"""Checks that the three methods identify the same criticalities and builds the
runtime table (mean +- standard deviation, speedups as the mean of the per-MS
runtime ratios), the empirical scaling exponents and the runtime figure."""

import glob
import json
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "results", "raw")
REF = os.path.join(ROOT, "reference_results")
GRIDS = ["ieee-118-bus", "ieee-300-bus", "polish-2383-bus", "pegase-9241-bus"]
METHODS = ["graph", "cov", "matroid"]
LABELS = {"graph": "Graph-CA", "cov": "Cov-CA", "matroid": "Matroid-CA"}


def load():
    data = {}
    for path in glob.glob(os.path.join(RAW, "*", "*", "*.json")):
        with open(path) as f:
            r = json.load(f)
        method = os.path.basename(os.path.dirname(os.path.dirname(path)))
        data[(method, r["grid"], r["ms"])] = r
    return data


def fmt(t):
    if t < 1:
        return f"{t * 1e3:.1f} ms"
    if t < 60:
        return f"{t:.2f} s"
    return f"{t / 60:.1f} min"


def key(r):
    return {frozenset([c]) for c in r["C1s"]}, {frozenset(c) for c in r["Csets"]}


def key_full(r):
    return key(r) + ({frozenset(p) for p in r["C2s"]},)


def check_reference(data):
    n_ok = n_cmp = 0
    for (method, grid, ms), r in sorted(data.items()):
        path = os.path.join(REF, grid, f"{ms}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            ref = json.load(f)
        n_cmp += 1
        if key(r) == key(ref):
            n_ok += 1
        else:
            print(f"DIFFERS FROM REFERENCE: {method} {grid} {ms}")
    if n_cmp:
        print(f"Reference check: {n_ok}/{n_cmp} results identical to reference_results/")


def main():
    data = load()
    mss = sorted({(g, ms) for (_, g, ms) in data})
    methods = [m for m in METHODS if any(k[0] == m for k in data)]

    n_ok = n_cmp = 0
    totals = {m: [0, 0, 0] for m in methods}
    for g, ms in mss:
        res = {m: data[(m, g, ms)] for m in methods if (m, g, ms) in data}
        for m, r in res.items():
            totals[m][0] += len(r["C1s"])
            totals[m][1] += len(r["C2s"])
            totals[m][2] += len(r["Csets"])
        if len(res) > 1:
            n_cmp += 1
            keys = [key_full(r) for r in res.values()]
            if all(k == keys[0] for k in keys):
                n_ok += 1
            else:
                print(f"DIVERGENCE: {g} {ms}")
    print(f"Agreement: {n_ok}/{n_cmp} MSs with identical C1s, C2s and Csets")
    check_reference(data)
    for m in methods:
        print(
            f"  {LABELS[m]:10s} totals: {totals[m][0]} C1s, {totals[m][1]} C2s, {totals[m][2]} Csets"
        )

    header = ["Grid", "Graph-CA", "Cov-CA", "Speedup", "Matroid-CA", "Speedup"]
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for g in GRIDS:
        row = [g]
        t = {
            m: {ms: data[(m, gg, ms)]["total_time"] for (mm, gg, ms) in data if mm == m and gg == g}
            for m in methods
        }
        for m in ["graph", "cov", "matroid"]:
            vals = list(t.get(m, {}).values())
            if not vals:
                row += ["-"] if m == "graph" else ["-", "-"]
                continue
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            row.append(f"{fmt(statistics.mean(vals))} ± {fmt(sd)}")
            if m != "graph":
                ratios = [t[m][ms] / t["graph"][ms] for ms in t[m] if ms in t.get("graph", {})]
                row.append(f"{statistics.mean(ratios):,.0f}x" if ratios else "-")
        print("| " + " | ".join(row) + " |")

    print("\nEmpirical scaling (runtime ~ m^a, least squares in log-log over all MSs):")
    for m in methods:
        pts = [(r["m"], r["total_time"]) for (mm, _, _), r in data.items() if mm == m]
        if len(pts) > 2:
            x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            print(f"  {LABELS[m]:10s} a = {np.polyfit(x, y, 1)[0]:.2f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    style = {"graph": ("o", "#1a7f37"), "cov": ("D", "#2c6fbb"), "matroid": ("s", "#c0392b")}
    for m in methods:
        pts = [(r["m"], r["total_time"]) for (mm, _, _), r in data.items() if mm == m]
        if len(pts) < 3:
            continue
        x, y = np.array(pts, float).T
        a, b = np.polyfit(np.log(x), np.log(y), 1)
        marker, color = style[m]
        ax.scatter(x, y, s=9, marker=marker, color=color, edgecolor="none",
                   label=f"{LABELS[m]} ($\\propto m^{{{a:.2f}}}$)")
        xf = np.logspace(np.log10(x.min()), np.log10(x.max()), 50)
        ax.plot(xf, np.exp(b) * xf ** a, color=color, lw=0.7, ls="--")
    if ax.collections:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of measurements $m$")
        ax.set_ylabel("Runtime (s)")
        ax.grid(True, lw=0.4, color="0.85")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout(pad=0.3)
        out = os.path.join(ROOT, "results", "runtime_vs_measurements.pdf")
        fig.savefig(out)
        print(f"\nFigure saved to {out}")

if __name__ == "__main__":
    main()
