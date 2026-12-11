"""Select the kz plane from the expanded k-grid, folded into the first BZ."""

from __future__ import annotations

import itertools

import numpy as np

from .bz import in_first_bz
from .io import BandData


def plane_points(
    data: BandData,
    kz: float = 0.0,
    tol: float = 1e-5,
    time_reversal: bool = True,
):
    """Return (kxy, energies) for grid k-points on the plane Cartesian z=kz.

    Every k-point is considered together with all its periodic images k+G
    and, for non-magnetic systems, its time-reversed partner -k (same
    energy). Images are kept if they lie on the plane and in the first BZ.

    Returns
    -------
    kxy : (n, 2) in-plane Cartesian k (1/Angstrom)
    e   : dict. ``val_gw``, ``con_gw``, ``val_dft``, ``con_dft`` hold all
          bands, each (n, nbands), valence highest first and conduction
          lowest first; ``vb_gw``, ``cb_gw``, ``vb_dft``, ``cb_dft`` are the
          band edges, each (n,).
    """
    rlat = data.rlat
    keys = ("val_gw", "con_gw", "val_dft", "con_dft")
    blocks = [getattr(data, k) for k in keys]
    vals = np.hstack(blocks)
    edges = np.cumsum([0] + [b.shape[1] for b in blocks])

    k_red = data.k_red
    signs = (1, -1) if time_reversal else (1,)
    shifts = np.array(list(itertools.product(range(-3, 4), repeat=3)))

    pts, ens = [], []
    for s in signs:
        base = s * k_red
        for sh in shifts:
            kc = (base + sh) @ rlat
            sel = (np.abs(kc[:, 2] - kz) < tol) & in_first_bz(kc, rlat)
            if sel.any():
                pts.append(kc[sel, :2])
                ens.append(vals[sel])
    if not pts:
        raise ValueError(
            f"no k-points of the grid lie on the plane kz={kz} 1/Angstrom"
        )
    pts, ens = np.vstack(pts), np.vstack(ens)

    # Deduplicate (points on the BZ boundary appear several times,
    # symmetrically equivalent).
    _, first = np.unique(
        np.round(pts / 1e-4).astype(np.int64), axis=0, return_index=True
    )
    first = np.sort(first)
    ens = ens[first]
    e = {
        k: ens[:, edges[i] : edges[i + 1]]  # noqa: E203
        for i, k in enumerate(keys)
    }
    for edge, key in (
        ("vb_gw", "val_gw"),
        ("cb_gw", "con_gw"),
        ("vb_dft", "val_dft"),
        ("cb_dft", "con_dft"),
    ):
        e[edge] = e[key][:, 0]
    return pts[first], e


def grid_points(data: BandData, time_reversal: bool = True):
    """Return (k, e) for every full-grid k-point, Cartesian 1/Angstrom.

    Same energy dict as ``plane_points`` but no plane or BZ filter: used by
    fits that are periodic and run in 3D. ``-k`` partners are included for
    non-magnetic systems.
    """
    keys = ("val_gw", "con_gw", "val_dft", "con_dft")
    blocks = [getattr(data, k) for k in keys]
    vals = np.hstack(blocks)
    edges = np.cumsum([0] + [b.shape[1] for b in blocks])
    signs = (1, -1) if time_reversal else (1,)
    k = np.vstack([s * data.k_red for s in signs]) @ data.rlat
    vals = np.vstack([vals] * len(signs))
    e = {
        key: vals[:, edges[i] : edges[i + 1]]  # noqa: E203
        for i, key in enumerate(keys)
    }
    for edge, key in (
        ("vb_gw", "val_gw"),
        ("cb_gw", "con_gw"),
        ("vb_dft", "val_dft"),
        ("cb_dft", "con_dft"),
    ):
        e[edge] = e[key][:, 0]
    return k, e
