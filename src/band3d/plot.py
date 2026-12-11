"""3D plot of the highest valence and lowest conduction band (kz plane)."""

from __future__ import annotations

import numpy as np

from . import interp as interp_mod
from .bz import plane_polygon
from .io import BandData
from .unfold import grid_points, plane_points


def gap_report(data: BandData, kxy, e, kz: float) -> str:
    """Global (full-grid) and in-plane gaps, in eV, for GW and DFT."""
    lines = []
    for tag in ("gw", "dft"):
        vb, cb = getattr(data, f"vb_{tag}"), getattr(data, f"cb_{tag}")
        iv, ic = vb.argmax(), cb.argmin()
        kv, kc = np.round(data.k_red[iv], 3), np.round(data.k_red[ic], 3)
        lines.append(
            f"{tag.upper():3s} full grid: "
            f"VBM {vb[iv]:.3f} eV at k={kv} rlu, "
            f"CBM {cb[ic]:.3f} eV at k={kc} rlu, "
            f"indirect gap {cb[ic] - vb[iv]:.3f} eV, "
            f"direct gap {(cb - vb).min():.3f} eV"
        )
        pv, pc = e[f"vb_{tag}"], e[f"cb_{tag}"]
        lines.append(
            f"{tag.upper():3s} plane kz={kz:g}: "
            f"VBM {pv.max():.3f} eV, CBM {pc.min():.3f} eV, "
            f"gap {pc.min() - pv.max():.3f} eV, "
            f"direct gap {(pc - pv).min():.3f} eV"
        )
    return "\n".join(lines)


def surfaces(
    data: BandData,
    kxy,
    e,
    poly,
    method: str,
    grid: int,
    which: str,
    nv: int = 1,
    nc: int = 1,
    full=None,
    kz: float = 0.0,
):
    """Return (mesh (m,2), valence [nv x (m,)], conduction [nc x (m,)]).

    ``which`` is 'gw' or 'dft'. Valence bands are listed highest first,
    conduction bands lowest first. Method 'none' uses the raw points.
    ``full`` = (k, e) from ``grid_points``, needed by method 'smooth3d'.
    """
    val, con = e[f"val_{which}"][:, :nv], e[f"con_{which}"][:, :nc]
    bands = [val[:, i] for i in range(nv)] + [con[:, i] for i in range(nc)]
    fbands = [None] * len(bands)
    if method == "smooth3d":
        fv = full[1][f"val_{which}"][:, :nv]
        fc = full[1][f"con_{which}"][:, :nc]
        fbands = [fv[:, i] for i in range(nv)] + [fc[:, i] for i in range(nc)]
    if method == "none":
        return kxy, bands[:nv], bands[nv:]
    mesh = interp_mod.mesh_in_polygon(poly, grid)
    out = [
        interp_mod.interpolate(
            method,
            kxy,
            b,
            data.rlat,
            mesh,
            None if fb is None else (full[0], fb),
            kz,
        )
        for b, fb in zip(bands, fbands)
    ]
    ok = np.all([np.isfinite(o) for o in out], axis=0)
    out = [o[ok] for o in out]
    return mesh[ok], out[:nv], out[nv:]


def shades(cmap_name: str, n: int) -> list:
    """n colours from dark (the band edge) to light (further away)."""
    from matplotlib import colormaps

    cmap = colormaps[cmap_name]
    if n == 1:
        return [cmap(0.75)]
    return [cmap(0.85 - 0.5 * i / (n - 1)) for i in range(n)]


def make_figure(
    data: BandData,
    kz: float = 0.0,
    method: str = "smooth3d",
    grid: int = 80,
    show_points: bool = False,
    show_dft: bool = False,
    time_reversal: bool = True,
    nv: int = 1,
    nc: int = 1,
):
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    if not 1 <= nv <= data.n_valence or not 1 <= nc <= data.n_conduction:
        raise ValueError(
            f"nv must be 1-{data.n_valence} and nc 1-{data.n_conduction} "
            "(the bands corrected in ndb.QP)"
        )
    kxy, e = plane_points(data, kz=kz, time_reversal=time_reversal)
    poly = plane_polygon(data.rlat, kz)
    full = grid_points(data, time_reversal) if method == "smooth3d" else None

    zero = data.vb_gw.max()  # GW VBM of the whole grid
    zero_dft = data.vb_dft.max()  # DFT surfaces are referenced to the DFT VBM

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")

    vcols, ccols = shades("Blues", nv), shades("Reds", nc)
    dft_cols = ("tab:blue", "tab:red")  # one tint per type, kept faint

    def draw(which, zero_, alpha):
        mesh, vs, cs = surfaces(
            data, kxy, e, poly, method, grid, which, nv, nc, full, kz
        )
        tri = mtri.Triangulation(mesh[:, 0], mesh[:, 1])
        if which == "gw":
            cols = vcols + ccols
        else:
            cols = [dft_cols[0]] * nv + [dft_cols[1]] * nc
        for z, col in zip(vs + cs, cols):
            ax.plot_trisurf(
                tri,
                z - zero_,
                color=col,
                alpha=alpha,
                linewidth=0,
                antialiased=True,
                shade=True,
            )
        return mesh

    if show_dft:
        draw("dft", zero_dft, 0.25)
    draw("gw", zero, 0.85)

    if show_points:
        for key, n, color in (
            ("val_gw", nv, "navy"),
            ("con_gw", nc, "darkred"),
        ):
            for i in range(n):
                ax.scatter(
                    kxy[:, 0],
                    kxy[:, 1],
                    e[key][:, i] - zero,
                    color=color,
                    s=18,
                    depthshade=False,
                )

    closed = np.vstack([poly, poly[:1]])
    ax.plot(
        closed[:, 0],
        closed[:, 1],
        np.full(len(closed), e["val_gw"][:, :nv].min() - zero - 0.2),
        color="k",
        lw=1,
    )

    ax.set_xlabel(r"$k_x$ (1/Å)")
    ax.set_ylabel(r"$k_y$ (1/Å)")
    ax.set_zlabel("E - E$_{VBM}$ (eV)")
    vtxt = "highest valence band" if nv == 1 else f"{nv} highest valence bands"
    ctxt = (
        "lowest conduction band"
        if nc == 1
        else f"{nc} lowest conduction bands"
    )
    ax.set_title(
        f"{vtxt.capitalize()} and {ctxt}, $k_z$={kz:g} 1/Å ({method})"
    )
    from matplotlib.lines import Line2D

    handles = []
    for i in reversed(range(nc)):
        label = "conduction (GW)" if nc == 1 else f"conduction {i + 1} (GW)"
        handles.append(Line2D([], [], color=ccols[i], lw=6, label=label))
    for i in range(nv):
        label = "valence (GW)" if nv == 1 else f"valence {i + 1} (GW)"
        handles.append(Line2D([], [], color=vcols[i], lw=6, label=label))
    if show_dft:
        handles.append(
            Line2D(
                [],
                [],
                color="gray",
                lw=6,
                alpha=0.4,
                label="DFT (own VBM = 0)",
            )
        )
    ax.legend(handles=handles, loc="upper left")
    ax.set_box_aspect(
        (
            np.ptp(poly[:, 0]),
            np.ptp(poly[:, 1]),
            0.8 * min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1])),
        )
    )
    fig.tight_layout()
    return fig, kxy, e
