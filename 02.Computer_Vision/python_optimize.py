import numpy as np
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

    cams_list = [np.array(M, copy=True).astype(np.float64, copy=False) for M in jl.cams]
    cams = np.stack(cams_list, axis=0)

    ps = np.array(jl.ps, copy=True).astype(np.float64, copy=False)
    return cams, ps


# ----------------------------
# Data prep
# ----------------------------
def preprocess_photos(ps, n1: int, n2: int, N: int = 4983, scale: float = 648.0):
    cols = [2 * n1 - 2, 2 * n1 - 1, 2 * n2 - 2, 2 * n2 - 1]  # 0-based
    photos = [ps[i, cols].astype(float) for i in range(min(N, ps.shape[0]))]
    photos = [p for p in photos if np.all(p > 0)]  # drop missing (-1)
    photos = [p / scale for p in photos]          # normalize
    return photos


# ----------------------------
# Residual function
# ----------------------------
def make_residual_fun(cams, n1, n2, P, z_scale=648.0):
    cam_ids = [n1 - 1, n2 - 1]
    C1 = np.asarray(cams[cam_ids[0]], dtype=float)
    C2 = np.asarray(cams[cam_ids[1]], dtype=float)

    # col1 = [p11,p21], col2 = [p12,p22]
    p1 = np.array([P[0], P[1]], dtype=float)
    p2 = np.array([P[2], P[3]], dtype=float)

    def residual(u):
        x1, x2, x3, t1, t2 = u
        X = np.array([x1, x2, x3, 1.0], dtype=float)

        y1 = C1[0:2, :] @ X
        z1 = (C1[2, :] @ X) * z_scale

        y2 = C2[0:2, :] @ X
        z2 = (C2[2, :] @ X) * z_scale

        r_img1 = t1 * y1 - p1
        r_img2 = t2 * y2 - p2
        r_con1 = t1 * z1 - 1.0
        r_con2 = t2 * z2 - 1.0

        return np.hstack([r_img1, r_img2, r_con1, r_con2])

    return residual


def z_values_at_x(cams, n1, n2, x, z_scale=648.0):
    cam_ids = [n1 - 1, n2 - 1]
    C1 = np.asarray(cams[cam_ids[0]], dtype=float)
    C2 = np.asarray(cams[cam_ids[1]], dtype=float)
    X = np.array([x[0], x[1], x[2], 1.0], dtype=float)
    z1 = float((C1[2, :] @ X) * z_scale)
    z2 = float((C2[2, :] @ X) * z_scale)
    return z1, z2


# ----------------------------
# Solve per photo (robust)
# ----------------------------
def solve_photo_least_squares(
    cams, n1, n2, P,
    x_init,
    z_scale=648.0,
    max_nfev=500,
    accept_norm=1e-3,     # <- relaxed
    restarts=6,
    seed=0
):
    """
    Unknown u = [x1,x2,x3,t1,t2]
    Returns (x_hat, sol, resnorm) or None
    """
    rng = np.random.default_rng(seed)

    # bounds: keep t positive
    lower = np.array([-5.0, -5.0, -5.0, 1e-12, 1e-12], dtype=float)
    upper = np.array([ 5.0,  5.0,  5.0, 1e6,   1e6 ], dtype=float)

    resfun = make_residual_fun(cams, n1, n2, P, z_scale=z_scale)

    best = None  # (norm, sol)

    # Build several initial guesses for robustness
    x_guesses = [np.array(x_init, dtype=float)]
    for _ in range(restarts):
        x_guesses.append(np.array(x_init, dtype=float) + rng.normal(scale=0.2, size=3))

    for x0_xyz in x_guesses:
        z1, z2 = z_values_at_x(cams, n1, n2, x0_xyz, z_scale=z_scale)

        # t ≈ 1/z from constraint; keep positive
        # if z is negative, t would be negative; clamp by abs to keep consistent with t>0
        t1 = 1.0 / max(abs(z1), 1e-12)
        t2 = 1.0 / max(abs(z2), 1e-12)

        u0 = np.array([x0_xyz[0], x0_xyz[1], x0_xyz[2], t1, t2], dtype=float)

        try:
            sol = least_squares(
                resfun,
                x0=u0,
                bounds=(lower, upper),
                method="trf",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=max_nfev,
            )
        except Exception:
            continue

        rnorm = float(np.linalg.norm(sol.fun))

        if (best is None) or (rnorm < best[0]):
            best = (rnorm, sol)

        # early exit if already great
        if rnorm < accept_norm:
            break

    if best is None:
        return None

    rnorm, sol = best
    if (not sol.success) or (rnorm > accept_norm):
        return None

    return sol.x[:3].copy(), sol, rnorm


# ----------------------------
# Reconstruction loop
# ----------------------------
def reconstruct_points_scipy(
    cams, ps, n1=1, n2=2, N=4983, scale=648.0,
    verbose_every=25,
    accept_norm=1e-3
):
    photos = preprocess_photos(ps, n1, n2, N=N, scale=scale)

    reconstructed = []
    resnorms = []
    t_all = time()

    # warm-start x (3D only)
    last_x = np.array([0.0, 0.0, 0.0], dtype=float)

    ok_count = 0

    for k, P in enumerate(photos, start=1):
        out = solve_photo_least_squares(
            cams, n1, n2, P,
            x_init=last_x,
            z_scale=648.0,
            max_nfev=500,
            accept_norm=accept_norm,
            restarts=6,
            seed=k
        )

        if out is None:
            reconstructed.append(None)
            resnorms.append(np.inf)
        else:
            x_hat, sol, rnorm = out
            reconstructed.append(x_hat)
            resnorms.append(rnorm)
            last_x = x_hat
            ok_count += 1

        if verbose_every and (k % verbose_every == 0):
            finite = [r for r in resnorms if np.isfinite(r)]
            med = np.median(finite) if finite else np.inf
            print(f"Processed {k}/{len(photos)} | OK {ok_count} | median rnorm {med:.2e} | elapsed {time()-t_all:.1f}s")

    print("Total processed:", len(photos))
    print("Total OK:", ok_count)
    print("Total elapsed seconds:", time() - t_all)
    return reconstructed, np.array(resnorms, dtype=float)


# ----------------------------
# Plotting
# ----------------------------
def plot_points(points, out_path="points_vision1.png"):
    pts = np.array([p for p in points if p is not None], dtype=float)
    print("Points to plot:", len(pts))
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


# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    cams, ps = load_cams_and_ps()

    points, resnorms = reconstruct_points_scipy(
        cams, ps,
        n1=1, n2=2,
        N=4983,
        scale=648.0,
        verbose_every=50,
        accept_norm=1e-3,   # try 1e-2 if still too few
    )

    print("Finite residuals:", np.isfinite(resnorms).sum())
    print("Best residual:", np.nanmin(resnorms))
    plot_points(points, "optimize_vision.png")