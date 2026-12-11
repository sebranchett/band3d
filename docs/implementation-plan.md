# band3d: 3D GW band-edge surfaces in the kz=0 plane

Status: implemented (commits `569b0e1`, `2411462`). This document describes
the design as built.

## Context
Yambo GW-PPA on MoTe2 (spin-orbit, `_FR_` pseudos), 13 irreducible k-points,
bands 87-102 (`QPkrange 1|13|87|102`). The material is a **bulk 3D crystal**
(monolayers are sometimes used too), so the tool is general: kz=0 is a *cut*
through the 3D first BZ, not the whole BZ.
QP data: `MoTe2/output/gwppa/ndb.QP`; lattice/symmetry: `MoTe2/SAVE/ns.db1`.
Goal: interactive 3D plot of the lowest conduction band (CB) and highest
valence band (VB) over the kz=0 plane of the first BZ. The project is a `uv`
package (`src/band3d/`, entry point `band3d`).

## Decisions
- Data: GW energies from `ndb.QP` via yambopy (DFT eigenvalue + correction);
  DFT energies from the same database.
- SOC: single highest VB and single lowest CB per k (no spin-split pairs).
  VB/CB are chosen by energy order, not band index. The last occupied band
  comes from `nbandsv` (no spin doubling with SOC).
- Unfolding: yambopy's `YamboLatticeDB.expand_kpoints` and
  `YamboQPDB.expand_eigenvalues` expand the IBZ with the crystal symmetries;
  `-k` partners are added (non-magnetic), then the kz plane is selected.
- Interpolation, `--interp {smooth,cubic,none}`:
  - `smooth` (default): periodic Fourier fit over in-plane lattice vectors,
    exact at the data, roughness-penalised (BoltzTraP-style)
  - `cubic`: Clough-Tocher on a periodically padded point set
  - `none`: triangulated raw points
  `--points` scatters the exact computed GW k-points.
- Energy zero at the GW VBM of the whole grid (eV). `--dft` overlays faint DFT
  surfaces referenced to the DFT VBM.
- Output: interactive matplotlib window; `--output FILE` saves, `--no-show`
  skips the window.

## Bulk vs monolayer handling
- The first BZ is the Wigner-Seitz cell of the reciprocal lattice. Its cut at
  Cartesian z = kz is computed as a polygon (not assumed hexagonal) and used
  to mask the fine mesh.
- kz selection is Cartesian (`--kz`, default 0, in 1/Angstrom).
- Every grid k-point is considered with all periodic images k+G (and -k); an
  image is kept if it is on the plane and inside the first BZ. This lets
  points with kz != 0 in rlu map onto the plane. Boundary points that appear
  at several equivalent positions are deduplicated.
- The `smooth` fit works in 2D on the plane points, using the in-plane
  reciprocal sublattice (G with Gz = 0); equivalent boundary points are
  reduced to one per class mod G before fitting.
- Monolayers take the same code path: the single kz layer is the whole BZ.
- `--info` prints the k-grid expansion, point count on the plane, band
  indices, and GW/DFT gaps, so the user can judge whether the data support a
  good plot before plotting. A warning is raised if fewer than 7 points lie
  on the plane.

## Layout (`src/band3d/`)
- `__init__.py`: `main()` argparse CLI. Options: `project_dir`, `--qp`,
  `--save-dir`, `--kz`, `--nv`, `--nc`, `--interp`, `--grid`, `--points`, `--dft`,
  `--no-time-reversal`, `--info`, `--output/-o`, `--no-show`.
- `io.py`: `BandData` dataclass (all corrected bands: `val_gw`, `con_gw`,
  `val_dft`, `con_dft`, energy-ordered; `vb_gw` etc. are the edge properties), `find_qp`, `load` (yambopy lattice + QP DBs,
  reciprocal lattice in 1/Angstrom, VB/CB per full-grid k-point).
- `bz.py`: `neighbour_G`, `in_first_bz`, `plane_polygon`
  (scipy `HalfspaceIntersection`), `inplane_reciprocal_basis`.
- `unfold.py`: `plane_points` (images, -k, plane + first-BZ filter, dedupe).
- `interp.py`: `mesh_in_polygon`, `cubic`, `smooth`, `interpolate`.
- `plot.py`: `gap_report`, `surfaces`, `make_figure` (trisurf surfaces,
  point scatter, DFT overlay, BZ outline, legend).
- `scripts/compare_reference.py`: evaluates the kz=0 interpolation along a
  ypp `o.bands_interpolated_*` path and reports/plots the differences.
- `tests/test_band3d.py`: BZ polygon, plane selection, exact smooth
  interpolation, mesh masking, out-of-BZ error.

## Tooling
- Dependencies: numpy, scipy, matplotlib, yambopy; dev group: pytest.
- Ruff configured in `pyproject.toml` (79 columns, rules E, F, W, I); code
  also passes Flake8 with defaults.

## Verification performed
- `band3d MoTe2 --info`: 13 IBZ k-points expand to 64 (4x4x4); 19 points on
  kz=0; VB = band 92, CB = band 93. GW indirect gap 1.475 eV (VBM at Gamma,
  CBM at (0.25, 0.25, 0) rlu), direct gap 1.904 eV; DFT 0.907 / 1.311 eV.
- All three interpolation modes render; the `smooth` figure was inspected.
- The six unit tests pass (run with a minimal stand-in runner because pytest
  was not installed in the venv).

## Known limitations / follow-ups
- A 4x4x4 GW grid gives only 16 distinct points on kz=0, so the surface shows
  bumps (e.g. the CB near Gamma). A denser GW grid is the real fix.
- Compared against `o.bands_interpolated_gw/_dft` with
  `scripts/compare_reference.py`. The ypp path is Gamma to K only (not
  Gamma-M-K). band3d and ypp differ by up to ~800 meV (GW VB at K) and
  ~330 meV (GW CB near Gamma) between computed k-points; they agree to
  within the sampling tolerance (tens of meV) at the grid points on the path.
  Likely cause, still to be analysed: ypp (BoltzTraP) interpolates in 3D using
  all 64 grid points, band3d in 2D using the 16 on kz=0. Both are
  under-determined; neither is ground truth. Expand on this later.
- Multiple bands (`--nv`, `--nc`) implemented. Next: install without uv; the
  surface-bump tuning is deferred.
- Spin-polarised `ndb.QP` is not supported.
- Run `uv run pytest` once pytest is installed.
