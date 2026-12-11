# Create 3D plots from Yambo output
Use the yambopy module to extract GW band energies from `ndb.QP` and plot the highest valence and
lowest conduction band as 3D surfaces over the kz=0 plane of the first Brillouin zone.

```
uv run band3d MoTe2                       # interactive window, smooth periodic interpolation
uv run band3d MoTe2 --info                # k-grid, band indices, gaps; no plot
uv run band3d MoTe2 --points --dft        # mark exact GW k-points, overlay DFT surfaces
uv run band3d MoTe2 --interp cubic|none   # other interpolation modes
uv run band3d MoTe2 -o fig.png --no-show  # save only
```

Notes
- Works for bulk (kz=0 is a cut through the 3D BZ) and monolayers (the plane is the whole BZ).
- The IBZ is unfolded with the crystal symmetries from `SAVE/ns.db1` (plus `-k`, disable with `--no-time-reversal`).
- Energies are relative to the GW valence band maximum of the whole grid; DFT surfaces use their own VBM.
- The surface can only be as good as the GW k-grid: a 4x4x4 grid gives 16 points on kz=0.
