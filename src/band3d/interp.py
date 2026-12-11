"""Interpolation of band energies on the kz plane onto a fine mesh inside the BZ polygon."""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path

from .bz import inplane_reciprocal_basis


def mesh_in_polygon(poly: np.ndarray, n: int) -> np.ndarray:
    """n x n Cartesian mesh over the polygon's bounding box, masked to the polygon (m, 2)."""
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    xs, ys = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    # radius > 0 keeps mesh points that sit exactly on the boundary
    return pts[Path(poly).contains_points(pts, radius=-1e-9 * np.ptp(poly))]


def _periodic_images(kxy: np.ndarray, e: np.ndarray, gbasis: np.ndarray, reps: int = 1):
    shifts = [i * gbasis[0] + j * gbasis[1] for i in range(-reps, reps + 1) for j in range(-reps, reps + 1)]
    return (np.vstack([kxy + s for s in shifts]), np.tile(e, len(shifts)))


def cubic(kxy, e, rlat, mesh):
    """scipy cubic interpolation on the periodically padded point set."""
    from scipy.interpolate import CloughTocher2DInterpolator

    pk, pe = _periodic_images(kxy, e, inplane_reciprocal_basis(rlat))
    return CloughTocher2DInterpolator(pk, pe)(mesh)


def smooth(kxy, e, rlat, mesh, nR: int | None = None):
    """Exact, smooth periodic Fourier interpolation (Shankland / BoltzTraP-style).

    E(k) = sum_R c_R exp(i k.R) over in-plane direct lattice vectors R. Among all
    coefficient sets reproducing the data exactly, the one minimising
    sum_R rho(R) |c_R|^2 is chosen, where rho grows with |R| and thereby penalises
    roughness. c_R = (1/rho_R) sum_i lambda_i exp(-i k_i.R), with lambda from H lambda = E.
    """
    g = inplane_reciprocal_basis(rlat)          # (2, 2) rows
    a = 2 * np.pi * np.linalg.inv(g).T          # dual lattice: a_i . g_j = 2 pi delta_ij
    # Boundary points appear at several equivalent positions: keep one per class (mod G)
    frac = np.mod(np.round(kxy @ np.linalg.inv(g) * 1e4) / 1e4, 1.0) % 1.0
    frac = np.round(frac, 3) % 1.0
    _, keep = np.unique(frac, axis=0, return_index=True)
    kxy, e = kxy[np.sort(keep)], e[np.sort(keep)]
    npts = len(kxy)
    nR = nR or max(12 * npts, 200)
    m = int(np.ceil(np.sqrt(nR))) + 2
    ij = np.array([(i, j) for i in range(-m, m + 1) for j in range(-m, m + 1)])
    R = ij @ a
    r = np.linalg.norm(R, axis=1)
    order = np.argsort(r)[:nR]
    R, r = R[order], r[order]
    x = (r / r.max()) ** 2
    rho = 1 + 40 * x + 50 * x**3                 # grows with |R|: penalises roughness
    rho[0] = 1.0                                 # R = 0 term (the mean) is unpenalised

    phase = np.exp(1j * kxy @ R.T)               # (npts, nR)
    H = (phase / rho) @ phase.conj().T
    H += 1e-10 * np.trace(H).real / npts * np.eye(npts)
    mean = e.mean()
    lam = np.linalg.solve(H, e - mean)
    c = (phase.conj().T @ lam) / rho
    out = (np.exp(1j * mesh @ R.T) @ c).real + mean
    return out


def interpolate(method: str, kxy, e, rlat, mesh):
    if method == "cubic":
        return cubic(kxy, e, rlat, mesh)
    if method == "smooth":
        return smooth(kxy, e, rlat, mesh)
    raise ValueError(f"unknown interpolation method {method!r}")
