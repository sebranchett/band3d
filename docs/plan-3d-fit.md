# Plan: fit in 3D using the k-points off kz=0

## Why
`--interp smooth` fits a 2D Fourier series to the 16 distinct points on
kz=0. The other 48 points of the 4x4x4 grid are thrown away, although in a
bulk crystal they carry information about the in-plane shape (bands are
smooth in kz). ypp/BoltzTraP fits in 3D from all 64 points. This plan adds
a 3D fit with the same machinery, so the difference between band3d and ypp
can be attributed (or not) to 2D vs 3D, without rerunning ypp.

## Design
New interpolation mode `--interp smooth3d`. The fit is 3D; the evaluation is
still on the kz plane mesh, so plotting is unchanged.

1. **`unfold.py`: `grid_points(data, time_reversal=True)`.** Return all
   full-grid k-points in Cartesian 1/Angstrom (`k_red @ rlat`, plus -k) with
   the same energy dict as `plane_points` (all bands). No plane or BZ filter;
   the fit is periodic, so any representative works. Reduce to one point per
   class mod G (same rounding trick as in `interp.smooth`). For a 4x4x4 grid
   -k adds nothing new.
2. **`interp.py`: `smooth3d(k, e, rlat, mesh_xy, kz)`.**
   - Direct lattice `A = 2 pi inv(rlat).T`; R = integer combinations over
     (i, j, l), sorted by |R|, keep the `nR` shortest.
   - Same minimum-roughness solve as `smooth`: `c_R = (1/rho_R) sum_i
     lambda_i exp(-i k_i.R)`, `H lambda = E`, `H = P diag(1/rho) P^H`.
     Refactor the shared solve into `_fourier_fit(k, e, R, rho)` and
     `_fourier_eval(c, R, pts)` so 2D and 3D share code.
   - Evaluate at `[mesh_xy, kz]`.
   - Roughness penalty: scale `x = (|R| / |R|_min)^2` with the shortest
     lattice vector, as BoltzTraP does, rather than by the largest |R| in
     the set. This makes the penalty independent of `nR`. Check whether this
     changes the existing 2D result; if so, keep 2D as is and use the new
     scaling only in 3D.
   - Anisotropy is automatic: c is long, so few R vectors have a c
     component, which is physically right for weak kz dispersion.
   - `nR`: default about 12x the number of points, as in 2D; expose as a
     parameter for the sensitivity test below.
3. **`interp.interpolate`**: add a `smooth3d` branch. The signature needs
   the full point set and `kz`; simplest is to pass a small `FitInput`
   (plane points, full-grid points, kz) or give `interpolate` optional
   `kfull`, `efull`, `kz` arguments.
4. **`__init__.py` / `plot.py`**: add `smooth3d` to the `--interp` choices;
   `surfaces` calls `grid_points` when that mode is selected. `--points`
   still marks the on-plane points only. Check `plot.py` for how the energy
   arrays are handed over before wiring this.
5. **Not in scope (note only):** symmetrising the fit with star functions
   (full BoltzTraP). The inputs are already symmetry-expanded, so the fit is
   symmetric at the data and nearly so elsewhere. Revisit only if the
   surface visibly breaks the 6-fold symmetry.

## Tests (`tests/test_band3d.py`)
- `smooth3d` reproduces all 64 grid energies exactly (to ~1e-6 eV).
- On a synthetic smooth periodic function sampled on a 4x4x4 grid, 3D error
  at off-grid kz=0 points is below the 2D-fit error.
- On kz=0 grid points the 3D and 2D fits agree with the data (not with each
  other elsewhere).
- Periodicity: values at k and k+G match.

## Analysis (answers the deferred question; scripts, not the CLI)
New `scripts/compare_fits.py`, reusing the code in `compare_reference.py`:
1. **Leave-one-out cross-validation on the 16 kz=0 points**, comparing
   (a) 2D fit from the other 15 plane points, (b) 3D fit from the other 63
   grid points. This needs no ypp and gives an objective accuracy measure,
   since neither fit is ground truth. Report RMS and max error per band for
   GW and DFT. Drop the held-out point's -k and symmetry-equivalent copies
   too, otherwise the test leaks.
2. **Against ypp along Gamma-K**: extend `compare_reference.py` with
   `--interp smooth3d`; report the max differences again. The handoff
   figures to beat are GW VB 798 meV at K, GW CB 328 meV near Gamma, DFT VB
   305 meV, DFT CB 577 meV.
3. **Sensitivity**: vary `nR` (about 5x to 40x the number of points) and the
   penalty strength for both fits; and compare with ypp's
   `INTERP_Shell_Fac` (check the ypp input to see what was used; I believe
   the default is 20, to be confirmed). If 3D-fit results move far with
   these settings, then the data do not determine the surface and the
   disagreement with ypp is mostly regularisation.
4. **Write-up**: a short section in the implementation plan and README
   saying which of the explanations holds (2D vs 3D data, regularisation,
   or K not being on the grid), with the numbers.

## Order of work
1. Refactor shared Fourier fit; confirm the 2D tests and output are
   unchanged.
2. `grid_points` and `smooth3d`, plus tests.
3. CLI wiring and a visual check of the bulk MoTe2 surfaces.
4. `compare_fits.py` (leave-one-out) and `compare_reference.py` option.
5. Run the analysis, record the results, update README and plan.

## Risks
- Only 4 distinct kz layers: the kz dependence is poorly constrained and
  the penalty decides it. Leave-one-out and the `nR` sensitivity test will
  show whether this matters.
- Monolayer calculations have a single kz layer; `smooth3d` should detect a
  1-layer grid and fall back to the 2D fit with a message.
- The 3D fit is not tied to the kz plane: with `--kz` away from a grid
  layer, the 3D mode interpolates in kz too, while the 2D mode finds no
  points and raises an error. This is a feature, but document it.

## Results (implemented; `smooth3d`, `scripts/compare_fits.py`)
Bulk MoTe2, 4x4x4 grid, GW unless noted.
- **Leave-one-out** (hold out a whole symmetry group on kz=0, predict it;
  RMS of per-group max errors, 2D / 3D): VB 572 / 77 meV, CB 533 / 67 meV;
  DFT VB 408 / 24 meV, CB 743 / 66 meV. Excluding Gamma (an extrapolation):
  GW VB 453 / 54, CB 319 / 61. Only 4 symmetry groups lie on kz=0, so this
  is a small sample. The 3D fit also keeps the kz != 0 neighbours of the
  held-out point (not symmetry-equivalent to it), which is information the
  2D fit cannot use; that is the point, but it is not a test on a new
  (kx, ky).
- **Against ypp along Gamma-K** (max |difference|, 2D -> 3D): GW VB 798 ->
  540 meV (at K), GW CB 328 -> 125 meV, DFT VB 305 -> 190 meV, DFT CB 577 ->
  144 meV. RMS roughly halves or better.
- **Sensitivity** (3D, number of lattice vectors 12-40x the number of
  points, penalty 0.1-5): the GW VB difference at K stays 510-650 meV, the
  CB 108-140 meV. With 5x points the fit is badly under-resolved (metres of
  eV). The remaining difference from ypp is therefore not a regularisation
  artefact of band3d: ypp puts the GW VB at K about +0.19 eV, above the
  Gamma VBM, while the 3D fit gives about -0.35 eV. K is not a grid point
  and the data cannot settle which is right; ypp's `INTERP_Shell_Fac` was
  not varied (no ypp rerun) and no check was made that the ypp columns map
  to the same bands.
- Conclusion: most of the earlier disagreement came from fitting 2D on 16
  points. A residual ~0.5 eV at K remains and needs either a denser grid or
  a ypp run with different settings to resolve.
- Implementation notes: the 2D result changed by under 1 meV when `smooth`
  was refactored onto the shared fit (tie-breaking among equal-length R
  vectors at the cutoff). The 3D penalty is `1 + c1 x + c2 x^2`,
  `x = (|R|/|R|_min)^2`, `c1 = c2 = 0.75`.
- **Surface bumps (checked):** on a 161x161 mesh the 3D fit is smoother for
  all four bands: RMS Laplacian down 15-35% (e.g. GW CB 11.0 -> 9.3, DFT CB
  13.7 -> 9.5), max gradient down 20-50%, and interior local maxima of the
  VBs down from 7 to 1. The sharp spikes at the zone-boundary points in the
  2D surface are rounded off. Hence `smooth3d` is now the default.
  `smooth` remains for a single plane or comparison.
