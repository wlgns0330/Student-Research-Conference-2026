import os
import numpy as np

graph = "cyclic"
nodes = 4
filepath = os.path.join("power_flow_tests", graph, f"{nodes}_nodes.npy")

data = np.load(filepath, allow_pickle=True)

print(data[[0]])