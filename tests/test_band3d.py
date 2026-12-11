import numpy as np
import pytest

from band3d.bz import in_first_bz, plane_polygon
from band3d.interp import mesh_in_polygon, smooth, smooth3d
from band3d.io import BandData
from band3d.unfold import grid_points, plane_points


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
        val_gw=np.column_stack([-e, -e - 1.0]),
        con_gw=np.column_stack([e, e + 1.0]),
        val_dft=np.column_stack([-e, -e - 1.0]),
        con_dft=np.column_stack([e, e + 1.0]),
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


def test_plane_points_carry_all_bands():
    data = fake_data()
    kxy, e = plane_points(data, kz=0.0)
    assert e["val_gw"].shape == (len(kxy), 2)
    assert e["con_gw"].shape == (len(kxy), 2)
    assert np.allclose(e["vb_gw"], e["val_gw"][:, 0])
    assert np.allclose(e["cb_gw"], e["con_gw"][:, 0])
    assert np.allclose(e["con_gw"][:, 1] - e["con_gw"][:, 0], 1.0)


def test_surfaces_returns_requested_band_count():
    from band3d.plot import surfaces

    data = fake_data()
    kxy, e = plane_points(data, kz=0.0)
    poly = plane_polygon(data.rlat, 0.0)
    mesh, vs, cs = surfaces(data, kxy, e, poly, "smooth", 20, "gw", nv=2, nc=1)
    assert len(vs) == 2 and len(cs) == 1
    assert all(len(v) == len(mesh) for v in vs + cs)


def test_too_many_bands_raises():
    pytest.importorskip("matplotlib")
    from band3d.plot import make_figure

    with pytest.raises(ValueError):
        make_figure(fake_data(), nv=3)


def smooth_fn(kc):
    """A smooth function periodic on the test reciprocal lattice (3D)."""
    a = 2 * np.pi * np.linalg.inv(hex_rlat()).T  # direct lattice, rows
    p = kc @ a.T
    return (
        np.cos(p[:, 0])
        + 0.5 * np.cos(p[:, 1])
        + 0.3 * np.cos(p[:, 2] + p[:, 0])
    )


def test_grid_points_cover_whole_grid():
    data = fake_data()
    k, e = grid_points(data)
    assert k.shape == (2 * len(data.k_red), 3)
    assert e["val_gw"].shape == (len(k), 2)
    assert np.allclose(e["cb_gw"][: len(data.k_red)], data.con_gw[:, 0])
    k1, _ = grid_points(data, time_reversal=False)
    assert len(k1) == len(data.k_red)


def test_smooth3d_exact_at_all_grid_points():
    data = fake_data()
    k, e = grid_points(data)
    vals = smooth_fn(k)
    # evaluate on a kz layer: must hit the data there
    for iz in (0, 1):
        kz = iz * data.rlat[2, 2] / 4
        sel = np.isclose(k[:, 2], kz)
        out = smooth3d(k, vals, data.rlat, k[sel][:, :2], kz)
        assert np.allclose(out, vals[sel], atol=1e-4)


def test_smooth3d_is_periodic_in_kz():
    data = fake_data()
    k, _ = grid_points(data)
    vals = smooth_fn(k)
    mesh = np.array([[0.3, 0.2], [0.1, -0.4]])
    gz = data.rlat[2, 2]
    a = smooth3d(k, vals, data.rlat, mesh, 0.37)
    b = smooth3d(k, vals, data.rlat, mesh, 0.37 + gz)
    assert np.allclose(a, b, atol=1e-6)


def test_smooth3d_single_layer_falls_back_to_2d():
    data = fake_data(nz=1)
    k, _ = grid_points(data)
    vals = smooth_fn(k)
    mesh = np.array([[0.3, 0.2], [0.1, -0.4]])
    a = smooth3d(k, vals, data.rlat, mesh, 0.0)
    b = smooth(k[:, :2], vals, data.rlat, mesh)
    assert np.allclose(a, b)
