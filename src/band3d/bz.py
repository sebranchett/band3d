"""First Brillouin zone (Wigner-Seitz cell of the reciprocal lattice).

Also provides its cut at a given kz.
"""

from __future__ import annotations

import itertools

import numpy as np


def neighbour_G(rlat: np.ndarray, n: int = 2) -> np.ndarray:
    """Nonzero reciprocal lattice vectors, integer coefficients in [-n, n]."""
    idx = np.array(
        [c for c in itertools.product(range(-n, n + 1), repeat=3) if any(c)]
    )
    return idx @ rlat


def in_first_bz(
    q: np.ndarray, rlat: np.ndarray, tol: float = 1e-8
) -> np.ndarray:
    """True where |q| <= |q - G| for every G, i.e. q lies in the first BZ."""
    G = neighbour_G(rlat)
    # q.G <= |G|^2 / 2 for all G
    return np.all(q @ G.T <= 0.5 * np.sum(G**2, axis=1) + tol, axis=-1)


def plane_polygon(rlat: np.ndarray, kz: float = 0.0) -> np.ndarray:
    """Vertices (counter-clockwise, 1/Angstrom) of the first BZ cut at z=kz."""
    from scipy.spatial import HalfspaceIntersection

    G = neighbour_G(rlat)
    # G_xy . q <= |G|^2/2 - G_z kz ; scipy form is A x + b <= 0
    halfspaces = np.column_stack(
        [G[:, :2], -(0.5 * np.sum(G**2, axis=1) - G[:, 2] * kz)]
    )
    keep = (
        np.linalg.norm(G[:, :2], axis=1) > 1e-9
    )  # G along z gives no in-plane bound
    if np.any(~keep & (-halfspaces[:, 2] < 0)):
        raise ValueError(f"kz={kz} lies outside the first Brillouin zone")
    hs = HalfspaceIntersection(halfspaces[keep], np.zeros(2))
    v = hs.intersections
    v = v[np.argsort(np.arctan2(v[:, 1], v[:, 0]))]
    # drop duplicate vertices produced by redundant half-spaces
    out = [v[0]]
    for p in v[1:]:
        if np.linalg.norm(p - out[-1]) > 1e-6:
            out.append(p)
    if np.linalg.norm(out[0] - out[-1]) < 1e-6:
        out.pop()
    return np.array(out)


def inplane_reciprocal_basis(
    rlat: np.ndarray, tol: float = 1e-6
) -> np.ndarray:
    """Two shortest independent reciprocal vectors with G_z = 0.

    Returned with shape (2, 2) (xy components).
    """
    cands = []
    for c in itertools.product(range(-4, 5), repeat=3):
        if not any(c):
            continue
        g = np.array(c) @ rlat
        if abs(g[2]) < tol:
            cands.append(g[:2])
    cands.sort(key=np.linalg.norm)
    if not cands:
        raise ValueError(
            "no in-plane reciprocal vectors found for this lattice"
        )
    g1 = cands[0]
    for g2 in cands[1:]:
        if abs(g1[0] * g2[1] - g1[1] * g2[0]) > 1e-6:
            return np.array([g1, g2])
    raise ValueError(
        "could not find two independent in-plane reciprocal vectors"
    )
