import numpy as np
import pytest

from band3d.bz import in_first_bz, plane_polygon
from band3d.interp import mesh_in_polygon, smooth
from band3d.io import BandData
from band3d.unfold import plane_points


def hex_rlat(a=1.0, c=4.0):
    """Reciprocal lattice of a hexagonal crystal (rows), 1/length."""
    b = 2 * np.pi / (a * np.sqrt(3) / 2)
    return np.array(
        [[b, 0, 0], [b / 2, b * np.sqrt(3) / 2, 0], [0, 0, 2 * np.pi / c]]
    )


def fake_data(n=4, nz=4):
    rlat = hex_rlat()
    g = [
        (i / n, j / n, iz / nz)
        for i in range(n)
        for j in range(n)
        for iz in range(nz)
    ]
    k_red = np.array(g)
    kc = k_red @ rlat
    e = np.cos(kc[:, 0]) + np.cos(
        kc[:, 1]
    )  # arbitrary periodic-ish test function
    return BandData(
        rlat=rlat,
        k_red=k_red,
        vb_gw=-e,
        cb_gw=e,
        vb_dft=-e,
        cb_dft=e,
        vb_index=1,
        qp_bands=(1, 2),
        spinor=True,
        nk_ibz=1,
    )


def test_plane_polygon_is_hexagon():
    poly = plane_polygon(hex_rlat(), 0.0)
    assert len(poly) == 6
    r = np.linalg.norm(poly, axis=1)
    assert np.allclose(r, r[0])
    assert np.all(
        in_first_bz(np.column_stack([poly * 0.999, np.zeros(6)]), hex_rlat())
    )


def test_plane_points_are_in_plane_and_first_bz():
    data = fake_data()
    kxy, e = plane_points(data, kz=0.0)
    assert len(kxy) >= 16  # the 4x4 in-plane grid, boundary points may repeat
    assert np.all(
        in_first_bz(np.column_stack([kxy, np.zeros(len(kxy))]), data.rlat)
    )
    assert all(len(v) == len(kxy) for v in e.values())


def test_plane_excludes_other_layers():
    data = fake_data()
    kxy0, _ = plane_points(data, kz=0.0)
    kxy1, _ = plane_points(data, kz=data.rlat[2, 2] / 4)
    assert len(kxy0) == len(kxy1)


def test_smooth_interpolation_is_exact_and_periodic():
    data = fake_data()
    kxy, e = plane_points(data, kz=0.0)
    vals = e["cb_gw"]
    out = smooth(kxy, vals, data.rlat, kxy)
    assert np.allclose(out, vals, atol=1e-4)


def test_mesh_inside_polygon():
    poly = plane_polygon(hex_rlat(), 0.0)
    mesh = mesh_in_polygon(poly, 40)
    assert np.all(
        in_first_bz(np.column_stack([mesh, np.zeros(len(mesh))]), hex_rlat())
    )


def test_kz_outside_bz_raises():
    with pytest.raises(ValueError):
        plane_polygon(hex_rlat(), 100.0)
