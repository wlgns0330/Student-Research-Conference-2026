import numpy as np
import yroots as yr
from time import time
import matplotlib.pyplot as plt
import pygad

def classify_equilibria(funcs, roots, h=1e-6, tol=1e-8):
    stable = []
    unstable = []
    inconclusive = []

    for r in roots:
        J = numerical_jacobian(funcs, r, h=h)
        eig = np.linalg.eigvals(J)
        re = np.real(eig)

        if np.any(re > tol):
            unstable.append(r)
        elif np.all(re < -tol):
            stable.append(r)
        else:
            inconclusive.append(r)

    return np.array(stable), np.array(unstable), np.array(inconclusive)


# Vehicle Sturcture Parameters
d_r = 0                                             # rear wheel steering angle
m = 1500                                            # mass
I_z = 3000                                          # moment of inertia
l_f = 1.2                                           # distance from front wheel to center of mass
l_r = 1.3                                           # distance from rear wheel to center of mass

# Tire slip angle
alpha_f = lambda vy, w: df - np.arctan((vy + w*l_f) / vx)
alpha_r = lambda vy, w: - np.arctan((vy - w*l_r) / vx)

# Tire Force Parameter ([B, C, D, E])
lf_val = [11.275, 1.56, 2576.8, 0.4109]
sf_val = [11.275, 1.56, 2574.7, -1.999]
lr_val = [18.631, 1.56, 1749.6, 0.4108]
sr_val = [18.631, 1.56, 1749.7, -1.7908]

# Magic Formula
F = lambda B, C, D, E, alpha: D*np.sin(C*np.arctan((1 - E)*B*alpha + E*np.arctan(B*alpha)))

F_lf = lambda vy, w: F(*lf_val, alpha_f(vy, w))      # longitudinal tire force of the front wheels
F_sf = lambda vy, w: F(*sf_val, alpha_f(vy, w))      # lateral tire force of the front wheels
F_lr = lambda vy, w: F(*lr_val, alpha_r(vy, w))          # longitudinal tire force of the rear wheels
F_sr = lambda vy, w: F(*sr_val, alpha_r(vy, w))          # lateral tire force of the rear wheels

# Equilibrium System
# f_v_x = lambda vy, w: vy*w - (F_sf(vy, w)*np.sin(df)) / m
f_v_y = lambda vy, w: - vx*w + (F_sf(vy, w)*np.cos(df) + F_sr(vy, w)) / m
f_w =   lambda vy, w: (F_sf(vy, w) * l_f * np.cos(df) - F_sr(vy, w) * l_r) / I_z



vx = 20                                             # longitudinal velocity
df = 0.008                                          # front wheel sterring angle

# ---- Your functions already defined above this point ----
# Make sure vx and df are defined before you RUN the GA evaluation.
# vx = 20
# df = 0.008

import numpy as np
import pygad

# --- System (2 equations, 2 unknowns) ---
funcs2 = [f_v_y, f_w]

def F_vec(x):
    vy, w = x
    return np.array([f(vy, w) for f in funcs2], dtype=float)

# ----------------------
# 1) Run GA ONCE
# ----------------------


# ----------------------
# 2) Newton refinement
# ----------------------

def numerical_jacobian(F, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    n = len(x)
    J = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        J[:, j] = (F(x + h*e) - F(x - h*e)) / (2*h)
    return J

def damped_newton(F, x0, tol=1e-10, max_iter=50):
    x = np.array(x0, dtype=float)

    def merit(r): return 0.5 * float(r @ r)

    r = F(x); phi = merit(r)
    for k in range(max_iter):
        if np.linalg.norm(r) < tol:
            return x, True

        J = numerical_jacobian(F, x)
        dx, *_ = np.linalg.lstsq(J, -r, rcond=None)

        # backtracking
        alpha = 1.0
        for _ in range(20):
            x_new = x + alpha*dx
            r_new = F(x_new)
            if merit(r_new) < phi:
                x, r, phi = x_new, r_new, merit(r_new)
                break
            alpha *= 0.5
        else:
            return x, False

    return x, False

def unique_roots(cands, eps=1e-5):
    roots = []
    for x in cands:
        if not any(np.linalg.norm(x - r) < eps for r in roots):
            roots.append(x)
    return np.array(roots)

def objective(x):
    r = F_vec(x)
    return float(r @ r)

def fitness_func(ga_instance, solution, solution_idx):
    return 1.0 / (1.0 + objective(solution))

timer = 0
start = time()

ga = pygad.GA(
    num_generations=300,
    sol_per_pop=80,
    num_parents_mating=20,
    num_genes=2,
    gene_space=[{"low": -5, "high": 5},   # vy bounds
                {"low": -1,  "high": 1}],   # w bounds
    fitness_func=fitness_func,
    random_seed=0
)

ga.run()

x0, _, _ = ga.best_solution()
timer += time() - start

x0 = np.array(x0, dtype=float)

print("GA solution:", x0)
print("Residual norm:", np.linalg.norm(F_vec(x0)))

start = time()
# ---- after you run ga.run() ----
pop = np.array(ga.population, dtype=float)         # (sol_per_pop, 2)

# score population by residual norm (smaller = better)
scores = np.array([np.linalg.norm(F_vec(ind)) for ind in pop])
idx = np.argsort(scores)

# take top K candidates and polish
K = min(30, len(pop))
polished = []
for i in idx[:K]:
    x_star, ok = damped_newton(F_vec, pop[i])
    if ok and np.linalg.norm(F_vec(x_star)) < 1e-8:
        polished.append(x_star)

polished = np.array(polished)
roots = unique_roots(polished, eps=1e-5)

timer += time() - start

print(f"Time = {timer}")

print("Found roots:")
for r in roots:
    print(r, "||F|| =", np.linalg.norm(F_vec(r)))





















# # Starting yroots
# a = [-5, -1]
# b = [5, 1]
# funcs = [f_v_y, f_w]

# start = time()
# roots = yr.solve(funcs, a, b)
# print("Time took =", time() - start)

# stable, unstable, inconclusive = classify_equilibria(funcs, roots)
# print(stable, unstable, inconclusive)

# if True:
#     y = np.linspace(a[0], b[0], 50) 
#     w = np.linspace(a[1], b[1], 50)
#     # Create a grid of all combinations of (x, y) points
#     Y, W = np.meshgrid(y, w)

#     dy = np.zeros_like(Y)
#     dw = np.zeros_like(W)

#     for i in range(Y.shape[0]):
#         for j in range(W.shape[1]):
#             # Evaluate the ODEs at each grid point (X[i, j], Y[i, j])
#             y_ij = Y[i, j]
#             w_ij = W[i, j]

#             dy[i, j] = f_v_y(y_ij, w_ij)   # <- pass values, not indices
#             dw[i, j] = f_w(y_ij, w_ij)

#     # 4. Plot the phase portrait
#     plt.figure(figsize=(8, 6))
#     # Use streamplot to visualize the vector field
#     plt.streamplot(Y, W, dy, dw, density=1.5, color='b', linewidth=1.5)
    
#     if stable.ndim > 1:
#         plt.scatter(stable[:, 0], stable[:, 1], label="Stable")
#     if unstable.ndim > 1:
#         plt.scatter(unstable[:, 0], unstable[:, 1], label="Unstable")
#     if inconclusive.ndim > 1:
#         plt.scatter(inconclusive[:, 0], inconclusive[:, 1], label="Inconclusive")
#     plt.legend()
#     plt.grid(True)
#     plt.savefig("3dof.png")