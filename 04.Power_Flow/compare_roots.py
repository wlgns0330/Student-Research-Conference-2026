import json
import numpy as np
import os

def assert_same_points(A, B, tol=1e-10):
    """
    Use to verify roots in different order are the same
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    assert A.shape == B.shape, "Different number of roots"

    A = A.copy()
    B = B.copy()

    used = np.zeros(len(B), dtype=bool)
    for i in range(len(A)):
        d = np.linalg.norm(B - A[i], axis=1)
        j = np.argmin(d)
        assert d[j] < tol, f"Point {A[i]} not found within tol; best dist={d[j]}"
        assert not used[j], "Matched the same point twice (duplicate roots?)"
        used[j] = True

graph = "complete"
nodes = 6
# file = ["results_yroots", "results_jroots", "v1.6"]
# methods = ["yroot", "roots", "bertini"]
# extensions = [".json", ".jsonl", ".json"]

file = ["results_yroots", "v1.6"]
methods = ["yroot", "bertini"]
extensions = [".json", ".json"]

filepath = [os.path.join(name, graph, f"{method}_{nodes}_nodes{extension}") for name, method, extension in zip(file, methods, extensions)]

roots = []
for path in filepath:
    with open(path, "r") as f:
        roots.append(json.load(f))

for i in range(4):
    yroots, bertini = roots[0][i], roots[1][i]

    new_yroots = []
    for j in range(len(yroots)):
        if np.isclose(yroots[j][0], -1) or np.isclose(yroots[j][0], 1):
            pass
        else:
            new_yroots.append(yroots[j])
    
    new_bertini = []
    for j in range(len(bertini)):
        if np.isclose(bertini[j][0], -1) or np.isclose(bertini[j][0], 1):
            pass
        else:
            new_bertini.append(bertini[j])

    print(len(new_yroots), len(new_bertini))

    try:
        assert_same_points(new_yroots, new_bertini)
    except:
        for j in range(len(new_yroots)):   
            print(new_yroots[j], new_bertini[j])
            break