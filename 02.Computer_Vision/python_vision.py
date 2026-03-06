import numpy as np
import yroots as yr
import sympy as sp
import matplotlib.pyplot as plt
from time import time
import os
import tempfile
import requests
from juliacall import Main as jl
from scipy.optimize import least_squares



# -----------------------------
# Load cams, ps from Julia gists
# -----------------------------
def download_to_temp(url: str) -> str:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    fd, path = tempfile.mkstemp(suffix=".jl")
    os.close(fd)
    with open(path, "wb") as f:
        f.write(r.content)
    return path


def load_cams_and_ps():
    cams_url = "https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"
    pics_url = "https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"

    jl.include(download_to_temp(cams_url))
    jl.include(download_to_temp(pics_url))

    # Convert cams (likely Vector{Matrix}) -> (Nc, 3, 4) float64
    cams_list = [np.array(M, copy=True).astype(np.float64, copy=False) for M in jl.cams]
    cams = np.stack(cams_list, axis=0)

    # Convert ps (likely a dense matrix) -> float64 ndarray
    ps = np.array(jl.ps, copy=True).astype(np.float64, copy=False)

    return cams, ps

# ----------------------------
# Data prep
# ----------------------------
def preprocess_photos(ps, n1: int, n2: int, N: int = 4983, scale: float = 648.0):
    cols = [2 * n1 - 2, 2 * n1 - 1, 2 * n2 - 2, 2 * n2 - 1]  # 0-based
    photos = [ps[i, cols].astype(float) for i in range(N)]
    photos = [p for p in photos if np.all(p > 0)]  # drop missing (-1)
    photos = [p / scale for p in photos]          # normalize
    return photos


# ----------------------------
# Build the symbolic system ONCE
# ----------------------------
def build_grad_functions(cams, n1=1, n2=2, z_scale=648.0):
    """
    Returns:
      grad_lambdas: list of 7 callables f(x1,x2,x3,t1,t2,l1,l2,p11,p21,p12,p22)->float
      G_lambda: callable G(x1,x2,x3,t1,t2,p11,p21,p12,p22)->float
      sym_vars: tuple of sympy vars (x1,x2,x3,t1,t2,l1,l2,p11,p21,p12,p22)
    """
    cams = np.asarray(cams, dtype=float)
    cam_ids = [n1 - 1, n2 - 1]

    # Unknowns
    x1, x2, x3, t1, t2, l1, l2 = sp.symbols("x1 x2 x3 t1 t2 l1 l2", real=True)
    # Photo parameters (already normalized by 1/648 in preprocess)
    p11, p21, p12, p22 = sp.symbols("p11 p21 p12 p22", real=True)

    x_vec = sp.Matrix([x1, x2, x3, 1])
    t_syms = [t1, t2]
    lam_syms = [l1, l2]

    # p matrix matches Julia reshape(P,2,2) with P=[p11,p21,p12,p22]
    # i.e. column 1 is [p11,p21], column 2 is [p12,p22]
    p_mat = sp.Matrix([[p11, p12],
                       [p21, p22]])

    # Build y_i, z_i for the two cameras
    y_list, z_list = [], []
    for idx in cam_ids:
        C = sp.Matrix(cams[idx])        # 3x4 numeric -> sympy constant matrix
        y_i = C[0:2, :] * x_vec         # 2x1
        z_i = (C[2, :] * x_vec)[0] * z_scale  # scalar
        y_list.append(y_i)
        z_list.append(z_i)

    # g_i = t_i * y_i - p[:,i]
    g_list = []
    for i in range(2):
        p_col = p_mat[:, i]             # 2x1
        g_i = t_syms[i] * y_list[i] - p_col
        g_list.append(g_i)

    # G = Σ g_i⋅g_i
    G_sym = sum((g.T * g)[0] for g in g_list)

    # L = G - Σ λ_i (t_i z_i - 1)
    L_sym = G_sym - sum(lam_syms[i] * (t_syms[i] * z_list[i] - 1) for i in range(2))

    # Gradient wrt 7 unknowns
    var_syms = (x1, x2, x3, t1, t2, l1, l2)
    grad_syms = [sp.diff(L_sym, v) for v in var_syms]

    # Lambdify ONCE; include photo parameters at the end
    all_syms = var_syms + (p11, p21, p12, p22)

    grad_lambdas = [sp.lambdify(all_syms, g, "numpy") for g in grad_syms]
    G_lambda = sp.lambdify((x1, x2, x3, t1, t2, p11, p21, p12, p22), G_sym, "numpy")

    return grad_lambdas, G_lambda, all_syms


# ----------------------------
# Pick best critical point by minimizing G
# ----------------------------
def pick_best_solution(solutions, G_lambda, p_vec):
    """
    solutions: (K,7) array
    p_vec: (4,) photo params [p11,p21,p12,p22]
    Returns 3D point or None
    """
    if solutions is None or len(solutions) == 0:
        return None

    p11, p21, p12, p22 = map(float, p_vec)

    vals = np.empty(len(solutions), dtype=float)
    for i, r in enumerate(solutions):
        x1, x2, x3, t1, t2 = r[:5]
        try:
            vals[i] = float(G_lambda(x1, x2, x3, t1, t2, p11, p21, p12, p22))
        except Exception:
            vals[i] = np.inf

    j = int(np.argmin(vals))
    return solutions[j][:3].copy()


# ----------------------------
# Main reconstruction loop
# ----------------------------
def reconstruct_points(cams, ps, n1=1, n2=2, N=4983, scale=648.0,
                       bounds_lo=-1.0, bounds_hi=1.0, verbose_every=25):
    photos = preprocess_photos(ps, n1, n2, N=N, scale=scale)

    grad_lambdas, G_lambda, all_syms = build_grad_functions(cams, n1=n1, n2=n2, z_scale=648.0)

    a = np.full(7, bounds_lo, dtype=float)
    b = np.full(7, bounds_hi, dtype=float)

    reconstructed = []
    t_all = time()

    for k, P in enumerate(photos, start=1):
        # P is [p11,p21,p12,p22] already normalized by 1/648 in preprocess
        p11, p21, p12, p22 = map(float, P)

        # Build yroots callables that only take 7 scalars (freeze p's)
        eqs = []
        for f in grad_lambdas:
            def make_eq(ff):
                return lambda x1, x2, x3, t1, t2, l1, l2: float(
                    ff(x1, x2, x3, t1, t2, l1, l2, p11, p21, p12, p22)
                )
            eqs.append(make_eq(f))

        try:
            start = time()
            sols = yr.solve(eqs, a, b)
            print("time to solve =", time() - start)
        except KeyboardInterrupt:
            raise
        except Exception:
            sols = None

        pt = pick_best_solution(sols, G_lambda, P)
        reconstructed.append(pt)

        if verbose_every and (k % verbose_every == 0):
            ok = sum(p is not None for p in reconstructed)
            print(f"Processed {k}/{len(photos)} | have {ok} points | elapsed {time()-t_all:.1f}s")

    print("Total processed:", len(photos))
    print("Total elapsed seconds:", time() - t_all)
    return reconstructed


def plot_points(points, out_path="points_vision1.png"):
    pts = np.array([p for p in points if p is not None], dtype=float)
    if pts.size == 0:
        print("No points to plot.")
        return

    mu = pts.mean(axis=0)
    Xc = pts - mu
    maxnorm = np.linalg.norm(Xc, axis=1).max()
    if maxnorm > 0:
        Xc /= maxnorm

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Xc[:, 0], Xc[:, 1], Xc[:, 2], s=2)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Reconstructed points")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    # Recommended: export from Julia once to NPZ:
    #   using NPZ; npzwrite("data.npz", Dict("cams"=>cams, "ps"=>ps))
    cams, ps = load_cams_and_ps()

    n1, n2 = 1, 2
    camera_numbers = [n1, n2]

    points = reconstruct_points(cams, ps, n1=1, n2=2, N=4983, scale=648.0)
    print("Reconstructed points (including None):", len(points))
    plot_points(points, "points_vision1.png")