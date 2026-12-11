# Create 3D plots from Yambo output
Use the yambopy module to extract lattice information from `ns.db1` and GW band energies
from `ndb.QP`. Plot the highest valence and
lowest conduction band(s) as 3D surfaces over the kz=0 plane of the first Brillouin zone.

## Installation
Requires Python 3.13 or newer. With plain pip:
```bash
python -m venv .venv
source .venv/bin/activate  # Git bash: source .venv/Scripts/activate
python -m pip install .    # pulls in numpy, scipy, matplotlib, yambopy
band3d MoTe2 --info        # or: python -m band3d MoTe2 --info
```
Use `pip install -e .` for an editable install while developing. 

With uv,
`uv run band3d ...` works without any setup.

## Usage
```bash
band3d [-h] [--qp QP] [--save-dir SAVE_DIR] [--kz KZ]
       [--nv NV] [--nc NC] [--interp {smooth,smooth3d,cubic,none}] [--grid GRID] [--points] [--dft]
       [--no-time-reversal] [--info] [--output OUTPUT] [--no-show]
       [project_dir]
```

| Option | Meaning |
| --- | --- |
| `--help` | Show usage and options |
| `project_dir` | Yambo project directory containing `SAVE/` (default: current directory) |
| `--qp FILE` | `ndb.QP` file (default: first `ndb.QP` found under `project_dir`) |
| `--save-dir DIR` | Yambo `SAVE` directory (default: `project_dir/SAVE`) |
| `--kz VALUE` | Plane height, Cartesian, in 1/Angstrom (default: 0) |
| `--nv N` | Number of valence bands to plot, counted down from the highest (default: 1; at most the number of corrected valence bands) |
| `--nc N` | Number of conduction bands to plot, counted up from the lowest (default: 1; at most the number of corrected conduction bands) |
| `--interp {smooth,smooth3d,cubic,none}` | `smooth3d`: periodic Fourier fit in 3D to every grid point, evaluated on the plane (default; falls back to `smooth` for a single kz layer); `smooth`: the same fit in 2D to the points on the plane only; `cubic`: Clough-Tocher; `none`: raw points |
| `--grid N` | Fine mesh size per direction (default: 80) |
| `--points` | Mark the exact computed GW k-points |
| `--dft` | Overlay DFT surfaces (own VBM = 0) |
| `--no-time-reversal` | Do not add `-k` partners (use for magnetic systems) |
| `--info` | Print k-grid, band and gap information, then exit |
| `--output FILE`, `-o FILE` | Save the figure to this file |
| `--no-show` | Do not open the interactive window |

## Examples
```bash
band3d MoTe2                       # interactive window, smooth 3D periodic interpolation
band3d MoTe2 --info                # k-grid, band indices, gaps; no plot
band3d MoTe2 --points --dft        # mark exact GW k-points, overlay DFT surfaces
band3d MoTe2 --nv 3 --nc 2         # 3 valence and 2 conduction bands
band3d MoTe2 --interp cubic|none   # other interpolation modes
band3d MoTe2 --kz 0.1 --grid 120   # other plane height, finer mesh
band3d MoTe2 --qp path/to/ndb.QP --save-dir path/to/SAVE
band3d MoTe2 -o fig.png --no-show  # save only
```

## Notes
- Works for bulk (kz=0 is a cut through the 3D BZ) and monolayers (the plane is the whole BZ).
- The IBZ is unfolded with the crystal symmetries from `SAVE/ns.db1` (plus `-k`, disable with `--no-time-reversal`).
- Energies are relative to the GW valence band maximum of the whole grid; DFT surfaces use their own VBM.
- With `--nv`/`--nc` the bands are ordered by energy at each k-point (valence: highest first; conduction: lowest first). Valence shades go from dark (band edge) to light; conduction likewise. `--info` prints how many corrected bands are available. Energies are still relative to the highest valence band maximum.
- With spin-orbit coupling, bands come in nearly degenerate pairs, so the second band lies close to (and is hidden under) the first.
- Each band is interpolated separately, so many bands take proportionally longer.
- The surface can only be as good as the GW k-grid: a 4x4x4 grid gives 16 points on kz=0.

## Code
| File | Job |
| --- | --- |
| `__init__.py` | argparse CLI, `main()` |
| `io.py` | load SAVE + `ndb.QP` through yambopy, pick VB/CB |
| `bz.py` | first BZ, its kz cut polygon, in-plane reciprocal basis |
| `unfold.py` | select grid points on the plane (periodic images, -k) |
| `interp.py` | `smooth` (2D Fourier), `smooth3d` (3D Fourier), `cubic`, mesh masked to the BZ |
| `plot.py` | surfaces, DFT overlay, point markers, gap report |


## EXTRA: Comparing with a ypp interpolation
`scripts/compare_reference.py` checks band3d's kz=0 interpolation against a band structure interpolated by ypp (`o.bands_interpolated_gw` and `o.bands_interpolated_dft`, BoltzTraP mode). It evaluates band3d's surface at every k-point of the ypp path, prints the maximum and RMS differences for the valence and conduction band, and saves a plot.

```bash
uv run python -W ignore scripts/compare_reference.py MoTe2
```

| Option | Meaning |
| --- | --- |
| `project_dir` | Yambo project directory (default `.`); also holds the ypp files |
| `--interp {smooth,smooth3d,cubic}` | interpolation method for band3d (default `smooth3d`) |
| `--gw FILE`, `--dft FILE` | ypp output file names (defaults `o.bands_interpolated_gw` / `_dft`) |
| `--first-band N` | first band written by ypp (default 87), used to split valence from conduction |
| `--output FILE`, `-o FILE` | plot file (default `compare_reference.png`) |

Notes:
- The path must lie in the kz=0 plane. For MoTe2 the ypp path is Gamma to K, (0,0,0) to (1/3,1/3,0) rlu.
- Both curves are relative to the GW (or DFT) VBM.
- ypp interpolates in 3D from the whole k-grid, band3d with `--interp smooth` in 2D from the points on kz=0 (the default `smooth3d` fits in 3D), so they can differ a lot between computed k-points (up to several hundred meV for MoTe2 on a 4x4x4 grid). They should agree at the computed points. Neither curve is the exact answer: a denser GW k-grid is needed for that.

## EXTRA: 2D versus 3D fit
`scripts/compare_fits.py` is a leave-one-out test of `smooth` against `smooth3d`. Symmetry-equivalent k-points are grouped by their energies; each group on kz=0 is removed from the training data in turn and predicted by both fits. No ypp output is needed.

```bash
uv run python -W ignore scripts/compare_fits.py MoTe2
```
For bulk MoTe2 on the 4x4x4 grid the 3D fit predicts held-out kz=0 points with an RMS error of roughly 20-80 meV, against 220-740 meV for the 2D fit. See `docs/plan-3d-fit.md`.

## Acknowledgements
band3d was developed by sebranchett together with Claude (Anthropic's AI coding assistant, used through Claude Code).

- **sebranchett** set the goal and the scientific direction: plotting the GW band edges of bulk MoTe2 over the kz=0 plane of the Brillouin zone. They provided the Yambo GW and ypp data, decided which features to build and in what order (multiple bands, running without uv, fitting in 3D), reviewed and edited the code (for example `bz.py`), judged the results against the ypp interpolation, and committed the work.
- **Claude** wrote most of the first implementation, tests, comparison scripts and documentation under that direction, including the 3D Fourier fit, and ran the leave-one-out and ypp comparisons.

The k-point expansion and `ndb.QP` reading rely on [yambopy](https://github.com/yambo-code/yambopy); the interpolation follows the approach of BoltzTraP. Results should be checked against the data before use in a publication.
