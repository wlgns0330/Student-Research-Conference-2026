import numpy as np
import yroots as yr
from time import time
import networkx as nx
import matplotlib.pyplot as plt
import os
import json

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

def run_test(coeffs, nodes, roots_only=True):
    dim = 2*(nodes-1)
    a = -np.ones(dim)
    b = np.ones(dim)

    funcs = [yr.MultiPower(c) for c in coeffs]
    if roots_only:
        return yr.solve(funcs, a, b)
    else:
        start = time()
        roots = yr.solve(funcs, a, b)
        t = time() - start
        return residuals(dim, funcs, roots), roots, t

def residuals(dim, funcs, roots):
    """Compute |f_i(roots[j])| for each i,j."""
    res = []
    for i in range(dim):
        row = []
        for root in roots:
            row.append(abs(funcs[i](root))[0])
        res.append(row)
    return res

if __name__ == "__main__":
    # Choose type of graph to test
    graph_type = "cyclic"
    os.makedirs(os.path.join("results_yroots", graph_type), exist_ok=True)
    time_path = os.path.join("results_yroots", graph_type, f"times.txt")

    for nodes in range(8, 11):
        times = []
        roots = []

        # Create file paths
        file_path = os.path.join("power_flow_tests", graph_type, f"{nodes}_nodes.npy")
        root_path = os.path.join("results_yroots", graph_type, f"yroot_{nodes}_nodes.json")

        # Load and run tests
        tests = np.load(file_path, allow_pickle=True)
        numtests = 10

        
        # Run warm up tests
        print(f"Running warm up tests for {nodes} nodes")
        for i in range(1):
            coeffs = convert_matrix(tests[i], nodes)
            run_test(coeffs, nodes)

        # Run main tests
        print("Running main tests")
        for i in range(numtests):
            coeffs = convert_matrix(tests[i], nodes)

            start = time()
            roots.append(run_test(coeffs, nodes).tolist())
            times.append(time() - start)
        
        with open(time_path, "a") as f:
            f.write(f"{nodes} {sum(times)/len(times)}\n")

        with open(root_path, "w") as f:
            json.dump(roots, f)

    print("Finished")

    