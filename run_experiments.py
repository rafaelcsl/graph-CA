"""Runs Graph-CA, Cov-CA and Matroid-CA on the measuring systems of the paper and
stores one JSON file per (method, measuring system) in results/raw."""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cov_ca import cov_ca, warmup
from graph_ca import graph_ca
from io_utils import load_measuring_system, load_network
from matroid_ca import matroid_ca

GRIDS = ["ieee-118-bus", "ieee-300-bus", "polish-2383-bus", "pegase-9241-bus"]
METHODS = {"graph": graph_ca, "cov": cov_ca, "matroid": matroid_ca}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="graph,cov,matroid")
    ap.add_argument("--grids", default=",".join(GRIDS))
    ap.add_argument("--force", action="store_true", help="recompute existing results")
    args = ap.parse_args()
    methods = args.methods.split(",")
    if "cov" in methods:
        warmup()
    for grid in args.grids.split(","):
        A = load_network(os.path.join(ROOT, "data", "networks", f"{grid}.csv"))
        for path in sorted(
            glob.glob(os.path.join(ROOT, "data", "measurement_systems", grid, "*.txt"))
        ):
            ms = os.path.basename(path)[:-4]
            Meas = load_measuring_system(path)
            for method in methods:
                out = os.path.join(ROOT, "results", "raw", method, grid, f"{ms}.json")
                if os.path.exists(out) and not args.force:
                    continue
                r = METHODS[method](A, Meas)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "w") as f:
                    json.dump(
                        {
                            "grid": grid,
                            "ms": ms,
                            "m": len(Meas),
                            "C1s": sorted(r["C1s"]),
                            "C2s": sorted(sorted(p) for p in r["C2s"]),
                            "Csets": sorted(sorted(c) for c in r["Csets"]),
                            "times": r["times"],
                            "total_time": sum(r["times"].values()),
                            "pattern_counts": r.get("pattern_counts"),
                        },
                        f,
                    )
                print(
                    f"{method:8s} {grid:16s} {ms}: {len(r['C1s'])} C1s, {len(r['C2s'])} C2s, "
                    f"{len(r['Csets'])} Csets, {sum(r['times'].values()):.3f} s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
