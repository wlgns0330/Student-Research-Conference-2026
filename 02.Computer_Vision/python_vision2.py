import os
import tempfile
import requests
import numpy as np
import yroots as yr

from juliacall import Main as jl
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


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



# -----------------------------
# Preprocess photos (match Julia)
# -----------------------------
def preprocess_photos(ps: np.ndarray, n1: int, n2: int, N: int = 4983, scale: float = 648.0):
    # Julia cols = (2n1-1, 2n1, 2n2-1, 2n2), 1-based indexing
    cols_1based = [2 * n1 - 1, 2 * n1, 2 * n2 - 1, 2 * n2]
    cols = [c - 1 for c in cols_1based]  # to 0-based

    photos = ps[:N, cols]  # shape (N,4)
    mask = np.all(photos > 0.0, axis=1)  # drop missing (-1)
    photos = photos[mask] / scale        # normalize like Julia
    return photos


# -----------------------------
# Camera pieces and objective G
# -----------------------------
def camera_pieces(cams: np.ndarray, camera_numbers_1based):
    """
    From cams[i] (3x4), precompute:
      A_i = cams[i][0:2,0:3]  (2x3)
      b_i = cams[i][0:2,3]    (2,)
      c_i = cams[i][2,0:3]    (3,)
      d_i = cams[i][2,3]      (scalar)
    """
    A, b, c, d = [], [], [], []
    for idx in camera_numbers_1based:
        M = np.array(cams[idx - 1], dtype=np.float64)
        A.append(M[0:2, 0:3])
        b.append(M[0:2, 3])
        c.append(M[2, 0:3])
        d.append(float(M[2, 3]))
    return np.array(A), np.array(b), np.array(c), np.array(d)


def grad_G_normalized(x: np.ndarray, p: np.ndarray, A, b, c, d, SCALE: float = 648.0, z_eps: float = 1e-12):
    """
    G(x) = sum_i || (y_i(x)/z_i(x)) - p_i ||^2
    where:
      y_i(x) = A_i x + b_i      (2,)
      z_i(x) = SCALE*(c_i·x + d_i)  (scalar)

    Returns analytic gradient (3,).
    """
    grad = np.zeros(3, dtype=np.float64)

    for i in range(2):
        Ai = A[i]          # (2,3)
        bi = b[i]          # (2,)
        ci = c[i]          # (3,)
        di = d[i]          # scalar
        pi = p[:, i]       # (2,)

        y = Ai @ x + bi                    # (2,)
        z = SCALE * (ci @ x + di)          # scalar

        if abs(z) < z_eps:
            # mimic your "huge penalty" behavior; gradient not well-defined here
            return np.full(3, 1e30, dtype=np.float64)

        g = (y / z) - pi                   # (2,)

        # J = A/z - (y/z^2) * c^T  (2x3)
        J = (Ai / z) - np.outer(y / (z*z), ci)

        grad += 2.0 * (J.T @ g)

    return grad

def make_grad_callables_normalized(p, A, b, c, d, SCALE: float = 648.0):
    def partial(j):
        def f(x1, x2, x3):
            x = np.array([x1, x2, x3], dtype=np.float64)
            return grad_G_normalized(x, p, A, b, c, d, SCALE=SCALE)[j]
        return f
    return [partial(0), partial(1), partial(2)]


def solve_grad(p, A, b, c, d):

    eqs = make_grad_callables_normalized(p, A, b, c, d)
    roots = yr.solve(eqs, -np.ones(3), np.ones(3))
    return roots


def pick_best_solution(sols, p, A, b, c, d):
    if not sols:
        return None
    vals = [G_of_x(s, p, A, b, c, d) for s in sols]
    best = sols[int(np.argmin(vals))]
    return tuple(map(float, best))


# -----------------------------
# Main (mirrors Julia flow)
# -----------------------------
def main():
    cams, ps = load_cams_and_ps()

    n1, n2 = 1, 2
    camera_numbers = [n1, n2]

    photos = preprocess_photos(ps, n1, n2, N=4983, scale=648.0)
    print(f"Number of photos is {len(photos)}")

    A, b, c, d = camera_pieces(cams, camera_numbers)

    reconstructed_points = []
    empty = 0

    for k, P in enumerate(photos, start=1):
        # Julia: p = reshape(P, 2, 2) (column-major)
        p = np.reshape(P, (2, 2), order="F")

        sols = solve_grad(p, A, b, c, d)
        best = pick_best_solution(sols, p, A, b, c, d)

        if best is None:
            empty += 1
        else:
            reconstructed_points.append(best)

        if k % 25 == 0:
            print(f"Processed {k} / {len(photos)}")

    print(len(reconstructed_points))
    print(f"Empty solves: {empty}")

    if not reconstructed_points:
        print("No reconstructed points to plot.")
        return

    # Normalize + plot (match Julia)
    X = np.array(reconstructed_points, dtype=np.float64)  # (M,3)
    mu = X.mean(axis=0)
    Xc = X - mu
    denom = np.max(np.linalg.norm(Xc, axis=1))
    if denom <= 0:
        denom = 1.0
    Xc /= denom

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Xc[:, 0], Xc[:, 1], Xc[:, 2], s=4)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Reconstructed points")

    out = "python_vision.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.show()
    print("Saved plot")


if __name__ == "__main__":
    main()
