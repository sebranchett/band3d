"""Read lattice, symmetry and quasiparticle data from Yambo via yambopy."""

from __future__ import annotations

import glob
import os
import warnings
from dataclasses import dataclass

import numpy as np

BOHR_TO_ANG = 0.529177210903


@dataclass
class BandData:
    """Band edges on the symmetry-expanded full-BZ k-grid.

    k-points are reduced coordinates (rlu) w.r.t. ``rlat`` (rows = reciprocal
    vectors including 2*pi, in 1/Angstrom). Energies are in eV.
    """

    rlat: np.ndarray  # (3, 3) reciprocal vectors, 1/Angstrom
    k_red: np.ndarray  # (nk, 3) full-BZ k-points, rlu
    vb_gw: np.ndarray  # (nk,) highest valence band, GW
    cb_gw: np.ndarray  # (nk,) lowest conduction band, GW
    vb_dft: np.ndarray  # (nk,) highest valence band, DFT
    cb_dft: np.ndarray  # (nk,) lowest conduction band, DFT
    vb_index: int  # 1-based index of the last occupied band
    qp_bands: tuple[int, int]  # (min, max) band index present in ndb.QP
    spinor: bool
    nk_ibz: int  # number of irreducible k-points in SAVE

    @property
    def k_car(self) -> np.ndarray:
        return self.k_red @ self.rlat


def find_qp(project_dir: str, qp: str | None) -> str:
    if qp is not None:
        path = qp if os.path.isabs(qp) else os.path.join(project_dir, qp)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    hits = sorted(
        glob.glob(os.path.join(project_dir, "**", "ndb.QP"), recursive=True)
    )
    if not hits:
        raise FileNotFoundError(
            f"no ndb.QP found under {project_dir}; use --qp"
        )
    if len(hits) > 1:
        warnings.warn(
            f"several ndb.QP found, using {hits[0]} (override with --qp)"
        )
    return hits[0]


def load(
    project_dir: str, qp: str | None = None, save: str | None = None
) -> BandData:
    # Imported lazily: yambopy is slow to import and noisy.
    from yambopy.dbs.latticedb import YamboLatticeDB
    from yambopy.dbs.qpdb import YamboQPDB

    save_dir = save or os.path.join(project_dir, "SAVE")
    lat = YamboLatticeDB.from_db_file(os.path.join(save_dir, "ns.db1"))
    qp_path = find_qp(project_dir, qp)
    qpdb = YamboQPDB.from_db(
        os.path.basename(qp_path), os.path.dirname(qp_path)
    )

    if qpdb.spin:
        raise NotImplementedError("spin-polarised ndb.QP is not supported")

    nk_ibz = lat.ibz_nkpoints
    if qpdb.min_kpoint != 1 or qpdb.max_kpoint != nk_ibz:
        raise ValueError(
            f"ndb.QP covers k-points {qpdb.min_kpoint}-{qpdb.max_kpoint} "
            f"but SAVE has {nk_ibz} irreducible k-points; "
            "rerun GW with all k-points in QPkrange"
        )

    # yambopy expands the IBZ with the crystal symmetries stored in SAVE.
    e_gw = qpdb.expand_eigenvalues(lat, qpdb.eigenvalues_qp)
    e_dft = qpdb.expand_eigenvalues(lat, qpdb.eigenvalues_dft)

    # Last occupied band (1-based).
    # With spin-orbit, bands are not spin-doubled.
    nv = lat.nbandsv
    b0, b1 = qpdb.min_band, qpdb.max_band
    if not (b0 <= nv < b1):
        raise ValueError(
            f"ndb.QP bands {b0}-{b1} must straddle the gap "
            f"(last occupied band = {nv})"
        )
    iv = nv - b0 + 1  # columns [0, iv) are valence, [iv, ...) conduction

    # By energy, not by band index, so a QP reordering cannot mislead us.
    vb_gw, cb_gw = e_gw[:, :iv].max(axis=1), e_gw[:, iv:].min(axis=1)
    vb_dft, cb_dft = e_dft[:, :iv].max(axis=1), e_dft[:, iv:].min(axis=1)

    rlat = (
        2 * np.pi * np.linalg.inv(np.asarray(lat.lat, float)).T / BOHR_TO_ANG
    )
    return BandData(
        rlat=rlat,
        k_red=np.asarray(lat.red_kpoints, float),
        vb_gw=vb_gw,
        cb_gw=cb_gw,
        vb_dft=vb_dft,
        cb_dft=cb_dft,
        vb_index=nv,
        qp_bands=(b0, b1),
        spinor=lat.spinor_components == 2,
        nk_ibz=nk_ibz,
    )
