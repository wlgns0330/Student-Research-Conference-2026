import numpy as np
import yroots as yr
from time import time
import matplotlib.pyplot as plt

def numerical_jacobian(funcs, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    n = x.size
    m = len(funcs)
    J = np.zeros((m, n))
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        xp = x + h*e
        xm = x - h*e
        fp = np.array([f(*xp) for f in funcs], dtype=float)
        fm = np.array([f(*xm) for f in funcs], dtype=float)
        J[:, j] = (fp - fm) / (2*h)
    return J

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


# Starting yroots
a = [-5, -1]
b = [5, 1]
funcs = [f_v_y, f_w]

roots = yr.solve(funcs, a, b)

start = time()
roots = yr.solve(funcs, a, b, )
print("Time took =", time() - start)

residue = []
for func in funcs:
    for root in roots:
        residue.append(func(*root))

print(max(residue))

stable, unstable, inconclusive = classify_equilibria(funcs, roots)
print(stable, unstable, inconclusive)

if False:
    y = np.linspace(a[0], b[0], 50) 
    w = np.linspace(a[1], b[1], 50)
    # Create a grid of all combinations of (x, y) points
    Y, W = np.meshgrid(y, w)

    dy = np.zeros_like(Y)
    dw = np.zeros_like(W)

    for i in range(Y.shape[0]):
        for j in range(W.shape[1]):
            # Evaluate the ODEs at each grid point (X[i, j], Y[i, j])
            y_ij = Y[i, j]
            w_ij = W[i, j]

            dy[i, j] = f_v_y(y_ij, w_ij)   # <- pass values, not indices
            dw[i, j] = f_w(y_ij, w_ij)

    # 4. Plot the phase portrait
    plt.figure(figsize=(8, 6))
    # Use streamplot to visualize the vector field
    plt.streamplot(Y, W, dy, dw, density=1.5, color='b', linewidth=1.5)
    
    if stable.ndim > 1:
        plt.scatter(stable[:, 0], stable[:, 1], label="Stable")
    if unstable.ndim > 1:
        plt.scatter(unstable[:, 0], unstable[:, 1], label="Unstable")
    if inconclusive.ndim > 1:
        plt.scatter(inconclusive[:, 0], inconclusive[:, 1], label="Inconclusive")
    plt.legend()
    plt.grid(True)
    plt.savefig("3dof.png")