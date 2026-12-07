# Graph-CA

Source code and data of the paper On the Limits of Power-System Observability: A Structural Approach to Identifying Critical Measurements and Measurement Sets, submitted to the Journal of Modern Power Systems and Clean Energy. Graph-CA identifies the critical measurements (C1s), critical pairs (C2s), and critical sets (Csets) of a measuring system (MS) by a purely topological approach. The numerical (Cov-CA) and topological (Matroid-CA) baselines adopted in the paper are also provided.

## Contents

- `src/`: Graph-CA, Cov-CA, and Matroid-CA algorithms.
- `data/networks/`: IEEE 118-bus, IEEE 300-bus, Polish 2,383-bus, and PEGASE 9,241-bus grids.
- `data/measurement_systems/`: the 80 MSs (20 per grid).
- `reference_results/`: C1s and Csets of each MS; the C2s are the pairs of measurements within each Cset.
- `generate_measurement_systems.py`: regenerates the 80 MSs.

## Usage

Python 3.13 was used in the paper.

```
pip install -r requirements.txt
python run_experiments.py
python summarize_results.py
```

`run_experiments.py` runs the three algorithms on all MSs and stores the results in `results/`. `summarize_results.py` checks that all algorithms identify the same criticalities, and reports the runtimes, speedups, and scaling exponents, as well as the runtime figure. 
It should be noted that Matroid-CA requires more than one hour per PEGASE MS, and Cov-CA requires about 6 GB of RAM for this grid.

## Data format

- Networks: one line `from_bus,to_bus` per pair of connected buses. Parallel branches are merged, since only the topology is relevant.
- MSs: one line `i,j,type` per measurement, where type 1 is the power flow at bus `i` on branch `i-j`, and type 2 is the power injection at bus `i` (`i = j`).

## Citation

If you use this code or data, please cite:
```
R. C. Soares Lima, M. B. Do Coutto Filho, J. C. Stacchini de Souza, and F. Protti, "Graph-CA: Source code and data," Zenodo, 2026, doi: 10.5281/zenodo.24916417.
```

## License

MIT License. See `LICENSE`.
