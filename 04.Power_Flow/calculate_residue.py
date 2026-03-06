# Choose type of graph to test
import numpy as np
import yroots as yr
from time import time
import networkx as nx
import matplotlib.pyplot as plt
import os
import json


def residuals(dim, funcs, roots):
    """Compute |f_i(roots[j])| for each i,j."""
    res = []
    for i in range(dim):
        row = []
        for root in roots:
            row.append(abs(funcs[i](root))[0])
        res.append(row)
    return res

def convert_matrix(efficient, n):

    # Create coeff matrix shape
    dim = 2*(n-1)
    shape = [dim] + [3]*dim
    coeff_matrix = np.zeros(shape)

    # Fill the first half of matrix
    first_half = np.stack([np.asarray(poly, dtype=float) for poly in efficient[:n-1]], axis=0)
    coordinates = first_half[:, :, :dim].astype(int)
    values = first_half[:, :, dim]

    for func in range(n-1):
        for i, idx in enumerate(coordinates[func]):
            coeff_matrix[func, *idx] = values[func, i]

    # Fill in the second half of matrix
    for j, poly in enumerate(efficient[n-1:]):
        poly_arr = np.asarray(poly, dtype=float)
        coords2 = poly_arr[:, :dim].astype(int)
        vals2   = poly_arr[:, dim]

        for i, idx in enumerate(coords2):
            coeff_matrix[(n-1) + j, *idx] = vals2[i]

    return coeff_matrix

graph_type = "cyclic"
max_yroots = []
max_jroots = []
max_bertini = []
for nodes in range(2, 9):
    # Create file paths
    file_path = os.path.join("power_flow_tests", graph_type, f"{nodes}_nodes.npy")
    root_path = os.path.join("results_yroots", graph_type, f"yroot_{nodes}_nodes.json")

    # Load and run tests
    tests = np.load(file_path, allow_pickle=True)
    numtests = 10

    graph = graph_type
    file = ["results_yroots", "results_jroots2", "v1.6"]
    methods = ["yroot", "roots", "bertini"]
    extensions = [".json", ".jsonl", ".json"]

    filepath = [os.path.join(name, graph, f"{method}_{nodes}_nodes{extension}") for name, method, extension in zip(file, methods, extensions)]

    roots = []
    for path in filepath:
        with open(path, "r") as f:
            roots.append(json.load(f))


    yroots_residual = []
    bertini_residual = []
    jroots_residual = []

    for i in range(len(roots[2])):
        yroots, jroots, bertini  = roots[0][i], roots[1][i], roots[2][i]

        assert len(yroots) == len(bertini)
        assert len(jroots) == len(bertini)

        coeffs = convert_matrix(tests[i], nodes)
        funcs = [yr.MultiPower(c) for c in coeffs]

        for residue in residuals(2*(nodes - 1), funcs, yroots):
            yroots_residual.extend(residue)

        for residue in residuals(2*(nodes - 1), funcs, bertini):
            bertini_residual.extend(residue)

        for residue in residuals(2*(nodes - 1), funcs, jroots):
            jroots_residual.extend(residue)

    max_yroots.append(max(yroots_residual))
    max_jroots.append(max(jroots_residual))
    max_bertini.append(max(bertini_residual))

names = ["Yroots", 'Jroots', "Bertini"]

for data, name in zip([max_yroots, max_jroots, max_bertini], names):
    plt.semilogy(range(2, 9), data, label=name)

plt.legend()
plt.title("Max Residual")
plt.xlabel("Number of Nodes")
plt.ylabel("Residual")
plt.savefig("cyclic_residual.png")
