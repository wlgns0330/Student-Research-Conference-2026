import json
import matplotlib.pyplot as plt
import numpy as np
import os


graph_type = "cyclic"

names = ['Yroots', 'Jroots', 'Bertini']
methods = ["results_yroots", "results_jroots2", "v1.6"]

for method, name in zip(methods, names):
    path = os.path.join(method, graph_type, "times.txt")

    nodes = np.arange(2, 9, 1)
    data = np.loadtxt(path)[:, 1]

    plt.semilogy(nodes, data, label=name)

plt.title(f"Average Solving Time")
plt.xlabel("Number of Nodes")
plt.ylabel("Time (s)")
plt.legend()

plt.savefig(f"{graph_type}_time.png")