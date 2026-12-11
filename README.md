# Create 3D plots from Yambo output
Use the yambopy module to extract GW band energies from `ndb.QP` and plot the highest valence and
lowest conduction band as 3D surfaces over the kz=0 plane of the first Brillouin zone.

```
uv run band3d MoTe2                       # interactive window, smooth periodic interpolation
uv run band3d MoTe2 --info                # k-grid, band indices, gaps; no plot
uv run band3d MoTe2 --points --dft        # mark exact GW k-points, overlay DFT surfaces
uv run band3d MoTe2 --interp cubic|none   # other interpolation modes
uv run band3d MoTe2 --kz 0.1 --grid 120   # other plane height, finer mesh
uv run band3d MoTe2 --qp path/to/ndb.QP --save-dir path/to/SAVE
uv run band3d MoTe2 -o fig.png --no-show  # save only
```

## Usage
```bash
band3d [-h] [--qp QP] [--save-dir SAVE_DIR] [--kz KZ]
       [--interp {smooth,cubic,none}] [--grid GRID] [--points] [--dft]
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
| `--interp {smooth,cubic,none}` | `smooth`: periodic Fourier fit (default); `cubic`: Clough-Tocher; `none`: raw points |
| `--grid N` | Fine mesh size per direction (default: 80) |
| `--points` | Mark the exact computed GW k-points |
| `--dft` | Overlay DFT surfaces (own VBM = 0) |
| `--no-time-reversal` | Do not add `-k` partners (use for magnetic systems) |
| `--info` | Print k-grid, band and gap information, then exit |
| `--output FILE`, `-o FILE` | Save the figure to this file |
| `--no-show` | Do not open the interactive window |

## Notes
- Works for bulk (kz=0 is a cut through the 3D BZ) and monolayers (the plane is the whole BZ).
- The IBZ is unfolded with the crystal symmetries from `SAVE/ns.db1` (plus `-k`, disable with `--no-time-reversal`).
- Energies are relative to the GW valence band maximum of the whole grid; DFT surfaces use their own VBM.
- The surface can only be as good as the GW k-grid: a 4x4x4 grid gives 16 points on kz=0.

## Code
| File | Job |
| --- | --- |
| `__init__.py` | argparse CLI, `main()` |
| `io.py` | load SAVE + `ndb.QP` through yambopy, pick VB/CB |
| `bz.py` | first BZ, its kz cut polygon, in-plane reciprocal basis |
| `unfold.py` | select grid points on the plane (periodic images, -k) |
| `interp.py` | `smooth` (Fourier), `cubic`, mesh masked to the BZ |
| `plot.py` | surfaces, DFT overlay, point markers, gap report |

