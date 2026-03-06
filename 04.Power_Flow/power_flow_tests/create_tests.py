import numpy as np
import yroots as yr
from time import time
import networkx as nx
import matplotlib.pyplot as plt
import os
import bson

rng = np.random.default_rng(42) 

def sample_on_unit_sphere(n):
    """
    Generates a specified number of points uniformly distributed
    on the surface of a 3D unit sphere.
    """
    # Get a single vector of length n with uniform
    points = rng.standard_normal((1, n))
    
    # Calculate the Euclidean norm (length) for each vector
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    
    # Normalize each vector to have a length of 1 (unit sphere)
    # Handle the edge case of a zero vector (though highly unlikely with normal distribution)
    norms[norms == 0] = 1 
    unit_points = points / norms
    
    return unit_points

def random_cyclic(n):
    G = nx.cycle_graph(n)
    susceptance = sample_on_unit_sphere(n)[0]

    for (u, v), b in zip(G.edges(), susceptance):
        G[u][v]['weight'] = b

    return G

def random_complete(n):
    G = nx.complete_graph(n)
    susceptance = sample_on_unit_sphere(int(n*(n-1)/2))[0]

    for (u, v), b in zip(G.edges(), susceptance):
        G[u][v]['weight'] = b

    return G

def create_first_matrices(graph):
    # Variable Order
    # x1, x2, ..., y1, y2, ...

    n = graph.number_of_nodes()
    dim = 2*(n-1)
    coeff_matrix = []

    for i in range(n-1):
        coeffs = []

        # Constant
        coeff_vec = [0]*(dim + 1)
        coeff_vec[-1] = -1
        coeffs.append(coeff_vec)

        coeff_vec = [0]*(dim + 1)
        coeff_vec[i] = 2
        coeff_vec[-1] = 1
        coeffs.append(coeff_vec)

        coeff_vec = [0]*(dim + 1)
        coeff_vec[i + (n-1)] = 2
        coeff_vec[-1] = 1
        coeffs.append(coeff_vec)

        coeff_matrix.append(coeffs)

    return coeff_matrix

def create_second_matrices(graph):
    # Variable Order
    # x1, x2, ..., y1, y2, ...

    n = graph.number_of_nodes()
    dim = 2*(n-1)
    coeff_matrix = []

    for i in range(n-1):
        coeffs = []

        # When second node is 0
        coeff_vec = [0]*(dim + 1)
        coeff_vec[i + (n-1)] = 1
        if graph.has_edge(i+1, 0):
            coeff_vec[-1] = graph[i + 1][0].get('weight')
        coeffs.append(coeff_vec)

        for j in range(n-1):
            if graph.has_edge(i+1, j+1):
                b = graph[i + 1][j + 1].get('weight')

                coeff_vec = [0]*(dim + 1)
                coeff_vec[i] = 1
                coeff_vec[j + (n-1)] = 1
                coeff_vec[-1] = b
                coeffs.append(coeff_vec)

                coeff_vec = [0]*(dim + 1)
                coeff_vec[j] = 1
                coeff_vec[i + (n-1)] = 1
                coeff_vec[-1] = -b
                coeffs.append(coeff_vec)
        
        coeff_matrix.append(coeffs)

    return coeff_matrix

def create_full_matrix(graph):
    coeff_matrix = []

    coeff_matrix.extend(create_first_matrices(graph))
    coeff_matrix.extend(create_second_matrices(graph))

    return coeff_matrix

def make_dir(dir, path=None):

    if path is None:
        path = ""
    else:
        path = path.rstrip("/") + "/"
    try:
        os.makedirs(path + dir)
    except FileExistsError:
        pass

def make_files(n, node_type="cyclic"):
    # Create directory
    base_dir = os.path.join(node_type)
    make_dir(base_dir)

    # Create file path as txt
    file_path = os.path.join(base_dir, f"{n}_nodes")

    tests = []

    for _ in range(100):
        if node_type == "cyclic":
            G = random_cyclic(n)
        else:
            G = random_complete(n)

        coeffs = create_full_matrix(G)
        tests.append(coeffs)

    arr = np.array(tests, dtype=object)
    np.save(file_path, arr, allow_pickle=True)


if __name__ == "__main__":
    for i in range(6, 11):
        make_files(i, node_type="complete")