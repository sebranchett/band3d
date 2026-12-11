"""3D plots of GW band edges in a kz plane of the first BZ (Yambo output)."""

from __future__ import annotations

import argparse
import warnings


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="band3d",
        description="Plot the highest valence and lowest conduction GW band "
        "as 3D surfaces over the kz=0 plane of the first Brillouin zone.",
    )
    p.add_argument(
        "project_dir",
        nargs="?",
        default=".",
        help="Yambo project directory (contains SAVE/)",
    )
    p.add_argument(
        "--qp",
        help="ndb.QP file (default: first ndb.QP found under project_dir)",
    )
    p.add_argument(
        "--save-dir", help="Yambo SAVE directory (default: project_dir/SAVE)"
    )
    p.add_argument(
        "--kz",
        type=float,
        default=0.0,
        help="plane height, Cartesian, 1/Angstrom (default 0)",
    )
    p.add_argument(
        "--nv",
        type=int,
        default=1,
        help="number of valence bands to plot, counted down from the "
        "highest (default 1, at most the number of corrected bands)",
    )
    p.add_argument(
        "--nc",
        type=int,
        default=1,
        help="number of conduction bands to plot, counted up from the "
        "lowest (default 1, at most the number of corrected bands)",
    )
    p.add_argument(
        "--interp",
        choices=["smooth", "smooth3d", "cubic", "none"],
        default="smooth3d",
        help="smooth3d (default): periodic Fourier fit in 3D to all grid "
        "points; smooth: the same fit in 2D to the plane points only; "
        "cubic: Clough-Tocher; none: raw points",
    )
    p.add_argument(
        "--grid",
        type=int,
        default=80,
        help="fine mesh size per direction (default 80)",
    )
    p.add_argument(
        "--points",
        action="store_true",
        help="mark the exact computed GW k-points",
    )
    p.add_argument(
        "--dft", action="store_true", help="overlay DFT surfaces (own VBM = 0)"
    )
    p.add_argument(
        "--no-time-reversal",
        action="store_true",
        help="do not add -k partners (use for magnetic systems)",
    )
    p.add_argument(
        "--info", action="store_true", help="print k-grid / band info and exit"
    )
    p.add_argument("--output", "-o", help="save the figure to this file")
    p.add_argument(
        "--no-show",
        action="store_true",
        help="do not open the interactive window",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    warnings.filterwarnings("ignore", category=SyntaxWarning)

    from .io import load
    from .unfold import plane_points

    data = load(args.project_dir, args.qp, args.save_dir)
    kxy, e = plane_points(
        data, kz=args.kz, time_reversal=not args.no_time_reversal
    )

    print(
        f"{data.nk_ibz} irreducible k-points expanded to "
        f"{len(data.k_red)} in the full BZ; "
        f"{len(kxy)} lie on kz={args.kz:g} 1/Angstrom"
    )
    print(
        f"QP bands {data.qp_bands[0]}-{data.qp_bands[1]}; "
        f"VB = band {data.vb_index}, "
        f"CB = band {data.vb_index + 1}; spin-orbit: {data.spinor}"
    )
    print(
        f"corrected bands available: {data.n_valence} valence, "
        f"{data.n_conduction} conduction"
    )
    for opt, n, nmax in (
        ("--nv", args.nv, data.n_valence),
        ("--nc", args.nc, data.n_conduction),
    ):
        if not 1 <= n <= nmax:
            raise SystemExit(
                f"band3d: {opt} must be between 1 and {nmax} "
                f"(the bands corrected in ndb.QP), got {n}"
            )
    if len(kxy) < 7:
        warnings.warn(
            "very few k-points on this plane; "
            "the surface will not be meaningful"
        )

    from .plot import gap_report, make_figure

    print(gap_report(data, kxy, e, args.kz))
    if args.info:
        return 0

    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, _, _ = make_figure(
        data,
        kz=args.kz,
        method=args.interp,
        grid=args.grid,
        show_points=args.points,
        show_dft=args.dft,
        time_reversal=not args.no_time_reversal,
        nv=args.nv,
        nc=args.nc,
    )
    if args.output:
        fig.savefig(args.output, dpi=200)
        print(f"saved {args.output}")
    if not args.no_show:
        plt.show()
    return 0
