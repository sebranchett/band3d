"""Interpolate band energies on the kz plane onto a mesh inside the BZ."""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path

from .bz import inplane_reciprocal_basis


def mesh_in_polygon(poly: np.ndarray, n: int) -> np.ndarray:
    """n x n mesh over the polygon's bounding box, masked to it, (m, 2)."""
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    xs, ys = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    # radius > 0 keeps mesh points that sit exactly on the boundary
    return pts[Path(poly).contains_points(pts, radius=-1e-9 * np.ptp(poly))]


def _periodic_images(
    kxy: np.ndarray, e: np.ndarray, gbasis: np.ndarray, reps: int = 1
):
    shifts = [
        i * gbasis[0] + j * gbasis[1]
        for i in range(-reps, reps + 1)
        for j in range(-reps, reps + 1)
    ]
    return (np.vstack([kxy + s for s in shifts]), np.tile(e, len(shifts)))


def cubic(kxy, e, rlat, mesh):
    """scipy cubic interpolation on the periodically padded point set."""
    from scipy.interpolate import CloughTocher2DInterpolator

    pk, pe = _periodic_images(kxy, e, inplane_reciprocal_basis(rlat))
    return CloughTocher2DInterpolator(pk, pe)(mesh)


def _unique_classes(k, e, g):
    """Keep one point per class mod the reciprocal lattice (rows of g)."""
    frac = np.mod(np.round(k @ np.linalg.inv(g) * 1e4) / 1e4, 1.0) % 1.0
    frac = np.round(frac, 3) % 1.0
    _, keep = np.unique(frac, axis=0, return_index=True)
    keep = np.sort(keep)
    return k[keep], e[keep]


def _shortest_vectors(a, nR: int) -> np.ndarray:
    """The nR shortest integer combinations of the rows of a, sorted."""
    d = len(a)
    m = int(np.ceil(nR ** (1 / d))) + 2
    rng = np.arange(-m, m + 1)
    ij = np.stack(np.meshgrid(*([rng] * d), indexing="ij"), -1).reshape(-1, d)
    R = ij @ a
    order = np.argsort(np.linalg.norm(R, axis=1), kind="stable")[:nR]
    return R[order]


def _fourier_fit(k, e, R, rho):
    """Minimum-roughness exact Fourier fit; returns (coefficients, mean).

    E(k) = mean + sum_R c_R exp(i k.R), with
    c_R = (1/rho_R) sum_i lambda_i exp(-i k_i.R) and H lambda = E - mean.
    """
    npts = len(k)
    phase = np.exp(1j * k @ R.T)  # (npts, nR)
    H = (phase / rho) @ phase.conj().T
    H += 1e-10 * np.trace(H).real / npts * np.eye(npts)
    mean = e.mean()
    lam = np.linalg.solve(H, e - mean)
    return (phase.conj().T @ lam) / rho, mean


def _fourier_eval(c, mean, R, pts):
    return (np.exp(1j * pts @ R.T) @ c).real + mean


def smooth(kxy, e, rlat, mesh, nR: int | None = None):
    """Exact, smooth periodic Fourier interpolation (BoltzTraP-style).

    E(k) = sum_R c_R exp(i k.R) over in-plane direct lattice vectors R.
    Among all coefficient sets reproducing the data exactly, the one
    minimising sum_R rho(R) |c_R|^2 is chosen, where rho grows with |R| and
    thereby penalises roughness.
    """
    g = inplane_reciprocal_basis(rlat)  # (2, 2) rows
    a = (
        2 * np.pi * np.linalg.inv(g).T
    )  # dual lattice: a_i . g_j = 2 pi delta_ij
    # Boundary points appear at several equivalent positions:
    # keep one per class (mod G)
    kxy, e = _unique_classes(kxy, e, g)
    nR = nR or max(12 * len(kxy), 200)
    R = _shortest_vectors(a, nR)
    r = np.linalg.norm(R, axis=1)
    x = (r / r.max()) ** 2
    rho = 1 + 40 * x + 50 * x**3  # grows with |R|: penalises roughness
    rho[0] = 1.0  # R = 0 term (the mean) is unpenalised
    c, mean = _fourier_fit(kxy, e, R, rho)
    return _fourier_eval(c, mean, R, mesh)


def smooth3d(
    k, e, rlat, mesh, kz: float, nR: int | None = None, c1=0.75, c2=0.75
):
    """Like ``smooth``, but fitted in 3D to the whole k-grid.

    ``k`` (n, 3) are Cartesian grid points (1/Angstrom) with energies ``e``;
    the fit uses every point, not only those on the plane, and is evaluated
    at the in-plane mesh (m, 2) lifted to height ``kz``. The penalty is
    rho = 1 + c1 x + c2 x^2 with x = (|R| / |R|_min)^2, so it does not
    depend on how many lattice vectors are kept.

    A grid with a single kz layer (monolayer) has nothing to gain from 3D:
    the 2D fit is used instead.
    """
    k, e = _unique_classes(k, e, rlat)
    layers = np.unique(np.round(np.mod(k @ np.linalg.inv(rlat), 1.0)[:, 2], 3))
    if len(layers) < 2:
        return smooth(k[:, :2], e, rlat, mesh)
    a = 2 * np.pi * np.linalg.inv(rlat).T  # direct lattice, rows
    nR = nR or max(12 * len(k), 200)
    R = _shortest_vectors(a, nR)
    r = np.linalg.norm(R, axis=1)
    x = (r / r[1]) ** 2  # r[0] = 0, r[1] = shortest lattice vector
    rho = 1 + c1 * x + c2 * x**2
    rho[0] = 1.0
    c, mean = _fourier_fit(k, e, R, rho)
    pts = np.column_stack([mesh, np.full(len(mesh), kz)])
    return _fourier_eval(c, mean, R, pts)


def interpolate(method: str, kxy, e, rlat, mesh, full=None, kz=0.0):
    """Interpolate ``e`` at the in-plane points ``kxy`` onto ``mesh``.

    ``full`` = (k (n, 3), e (n,)) is the whole grid, needed by smooth3d.
    """
    if method == "smooth3d":
        if full is None:
            raise ValueError("smooth3d needs the full-grid points")
        return smooth3d(full[0], full[1], rlat, mesh, kz)
    if method == "cubic":
        return cubic(kxy, e, rlat, mesh)
    if method == "smooth":
        return smooth(kxy, e, rlat, mesh)
    raise ValueError(f"unknown interpolation method {method!r}")
