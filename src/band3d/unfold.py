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
    e   : dict with keys vb_gw, cb_gw, vb_dft, cb_dft, each (n,)
    """
    rlat = data.rlat
    keys = ("vb_gw", "cb_gw", "vb_dft", "cb_dft")
    vals = np.column_stack([getattr(data, k) for k in keys])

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
    return pts[first], {k: ens[first, i] for i, k in enumerate(keys)}
