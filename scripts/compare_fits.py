"""Leave-one-out test of the 2D (plane) and 3D (whole grid) Fourier fits.

Symmetry-equivalent k-points share all band energies, so they are grouped
by their energy vector. For each group that has points on kz=0, the whole
group is removed from the training data (plane points for the 2D fit, all
grid points for the 3D fit) and the kz=0 members are predicted. This avoids
leaking the held-out value through symmetry copies. Gamma is an
extrapolation and is listed separately.

Usage (from the repository root):
    .venv\\Scripts\\python.exe -W ignore scripts/compare_fits.py MoTe2
"""

from __future__ import annotations

import argparse

import numpy as np

from band3d.interp import smooth, smooth3d
from band3d.io import load
from band3d.unfold import grid_points, plane_points

TOL = 1e-3  # eV, energy-vector match for symmetry-equivalent points


def groups(e: dict) -> np.ndarray:
    """Group label per k-point from the rounded energies of all bands."""
    vec = np.hstack([e[k] for k in ("val_gw", "con_gw", "val_dft", "con_dft")])
    key = np.round(vec / TOL).astype(np.int64)
    _, lab = np.unique(key, axis=0, return_inverse=True)
    return lab.ravel()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("project_dir", nargs="?", default=".")
    p.add_argument("--kz", type=float, default=0.0)
    args = p.parse_args()

    data = load(args.project_dir)
    rlat = data.rlat
    kxy, ep = plane_points(data, kz=args.kz)
    kf, ef = grid_points(data)
    gp = groups(ep)
    # map plane groups onto full-grid groups through the energy vector
    vec_f = np.hstack(
        [ef[k] for k in ("val_gw", "con_gw", "val_dft", "con_dft")]
    )
    vec_p = np.hstack(
        [ep[k] for k in ("val_gw", "con_gw", "val_dft", "con_dft")]
    )

    def same(v, w):
        return np.all(np.abs(v[:, None, :] - w[None, :, :]) < 2 * TOL, axis=2)

    bands = ("vb_gw", "cb_gw", "vb_dft", "cb_dft")
    err2 = {b: [] for b in bands}
    err3 = {b: [] for b in bands}
    labels = []
    for g in np.unique(gp):
        held_p = gp == g
        rep = vec_p[held_p][0]
        held_f = np.all(np.abs(vec_f - rep) < 2 * TOL, axis=1)
        keep_p, keep_f = ~held_p, ~held_f
        row = []
        for b in bands:
            a = smooth(kxy[keep_p], ep[b][keep_p], rlat, kxy[held_p])
            c = smooth3d(kf[keep_f], ef[b][keep_f], rlat, kxy[held_p], args.kz)
            t = ep[b][held_p]
            err2[b].append(np.abs(a - t).max())
            err3[b].append(np.abs(c - t).max())
            row.append((err2[b][-1], err3[b][-1]))
        k0 = np.linalg.norm(kxy[held_p][0])
        labels.append((k0, held_p.sum(), row))
    print(
        f"{len(labels)} symmetry groups on kz={args.kz:g}; max error per "
        "held-out group, meV: 2D / 3D"
    )
    print("  |k|(1/A) n   " + "   ".join(f"{b:>13s}" for b in bands))
    for k0, n, row in labels:
        print(
            f"  {k0:7.3f} {n:3d}   "
            + "   ".join(f"{a * 1e3:5.0f}/{c * 1e3:<5.0f} " for a, c in row)
        )
    nog = [i for i, (k0, _, _) in enumerate(labels) if k0 > 1e-6]
    for name, sel in (
        ("all groups", range(len(labels))),
        ("excl. Gamma", nog),
    ):
        print(f"\n{name}: RMS of group max errors, meV (2D / 3D)")
        for b in bands:
            r2 = np.sqrt(np.mean([err2[b][i] ** 2 for i in sel]))
            r3 = np.sqrt(np.mean([err3[b][i] ** 2 for i in sel]))
            print(f"  {b}: {r2 * 1e3:7.1f} / {r3 * 1e3:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
