"""Compare band3d's kz=0 interpolation with a ypp ``o.bands_interpolated_*``.

The reference is a BoltzTraP interpolation from ypp along a k-path in the
kz=0 plane (for MoTe2: Gamma to K). We evaluate band3d's surface at the same
k-points and report the difference for the valence and conduction band edges.

Usage (from the repository root):
    .venv\\Scripts\\python.exe -W ignore scripts/compare_reference.py MoTe2
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from band3d.interp import interpolate
from band3d.io import load
from band3d.unfold import grid_points, plane_points


def read_ypp_bands(path: str, nv: int):
    """Return (k_rlu (n,3), vb (n,), cb (n,)) from a ypp bands file.

    Columns: |k|, one per band, then kx ky kz in rlu. The first ``nv``
    band columns are valence; the rest conduction.
    """
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line.replace("[", " ").replace("]", " ").split())
    ncols = max(len(r) for r in rows)
    nb = ncols - 4 - (1 if any(not _isnum(r[-1]) for r in rows) else 0)
    arr = np.array([[float(x) for x in r[: 4 + nb]] for r in rows])
    nb1 = 1 + nb
    bands, k = arr[:, 1:nb1], arr[:, nb1:]
    return k, bands[:, :nv].max(axis=1), bands[:, nv:].min(axis=1)


def _isnum(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("project_dir", nargs="?", default=".")
    p.add_argument("--gw", default="o.bands_interpolated_gw")
    p.add_argument("--dft", default="o.bands_interpolated_dft")
    p.add_argument("--first-band", type=int, default=87)
    p.add_argument(
        "--interp", choices=["smooth", "smooth3d", "cubic"], default="smooth"
    )
    p.add_argument("-o", "--output", default="compare_reference.png")
    args = p.parse_args()

    data = load(args.project_dir)
    nv = data.vb_index - args.first_band + 1
    kxy, e = plane_points(data)
    kfull, efull = grid_points(data)
    rlat = data.rlat

    fig, axes = plt_subplots()
    for ax, (tag, fname, vkey, ckey) in zip(
        axes,
        [
            ("GW", args.gw, "vb_gw", "cb_gw"),
            ("DFT", args.dft, "vb_dft", "cb_dft"),
        ],
    ):
        path = os.path.join(args.project_dir, fname)
        if not os.path.isfile(path):
            print(f"{tag}: {path} not found, skipped")
            continue
        k_rlu, ref_v, ref_c = read_ypp_bands(path, nv)
        s = np.linalg.norm(k_rlu @ rlat, axis=1)
        mesh = (k_rlu @ rlat)[:, :2]
        zero = getattr(data, vkey).max()  # ypp output is VBM-referenced
        print(
            f"\n{tag}: {len(k_rlu)} ref points, path from "
            f"{k_rlu[0]} to {k_rlu[-1]} rlu"
        )
        for name, ref, key in (("VB", ref_v, vkey), ("CB", ref_c, ckey)):
            mine = interpolate(
                args.interp,
                kxy,
                e[key],
                rlat,
                mesh,
                (kfull, efull[key]),
                0.0,
            )
            mine = mine - zero
            d = mine - ref
            print(
                f"  {name}: max|diff| {np.abs(d).max() * 1e3:7.1f} meV at "
                f"k={k_rlu[np.abs(d).argmax()][:2].round(3)} rlu, "
                f"rms {np.sqrt((d**2).mean()) * 1e3:7.1f} meV"
            )
            # Path points that are computed grid points: ypp reproduces
            # them exactly, so differences there are real discrepancies.
            dist = np.linalg.norm(
                mesh[:, None, :] - kxy[None, :, :], axis=2
            ).min(axis=1)
            on = dist < 0.015
            if on.any():
                worst = np.abs(d[on]).max() * 1e3
                print(
                    f"      at {on.sum()} computed grid point(s) on the "
                    f"path (<0.015 1/A): max|diff| {worst:.1f} meV"
                )
            ax.plot(s, ref, "-", label=f"{name} ypp")
            ax.plot(s, mine, "--", label=f"{name} band3d")
        ax.set_title(f"{tag}: Gamma to end of path")
        ax.set_xlabel("path length (1/Angstrom)")
        ax.set_ylabel("E - E$_{VBM}$ (eV)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"\nsaved {args.output}")
    return 0


def plt_subplots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt.subplots(1, 2, figsize=(11, 4.5))


if __name__ == "__main__":
    raise SystemExit(main())
