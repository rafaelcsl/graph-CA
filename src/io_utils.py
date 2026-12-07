import numpy as np


def load_network(path):
    branches = np.loadtxt(path, dtype=int, delimiter=",", skiprows=1, ndmin=2)
    n = int(branches.max())
    A = np.zeros((n, n), dtype=int)
    A[branches[:, 0] - 1, branches[:, 1] - 1] = 1
    A[branches[:, 1] - 1, branches[:, 0] - 1] = 1
    return A


def load_measuring_system(path):
    return np.loadtxt(path, dtype=int, delimiter=",", ndmin=2)
