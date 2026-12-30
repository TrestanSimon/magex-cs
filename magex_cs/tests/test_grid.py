import numpy as np
import pytest

from magex_cs.grid import RegionGrid, corners_to_centers, layers_between, resample_layers


def test_shell_grid():
    g = RegionGrid(10, 20, 8, 2.5, 20.0)
    assert g.rg[0] == pytest.approx(np.log(2.5))
    assert g.rg[-1] == pytest.approx(np.log(20.0))
    np.testing.assert_allclose(np.diff(g.rg), g.dr)
    np.testing.assert_allclose(g.rc, 0.5 * (g.rg[1:] + g.rg[:-1]))
    assert g.rss == 20.0


def test_layers_between():
    g = RegionGrid(10, 20, 8, 2.5, 20.0)
    assert g.layers_between(2.5, 20.0) == 8
    assert g.layers_between(1.0, 2.5) == 4
    assert g.layers_between(2.0, 2.01) == 2  # Never fewer than 2
    assert layers_between(1.0, np.e, 0.25) == 4


def test_unit_vectors():
    g = RegionGrid(10, 20, 8, 2.5, 20.0)
    n, th_hat, ph_hat = g.unit_vectors()
    assert n.shape == th_hat.shape == ph_hat.shape == (21, 11, 3)
    inner = slice(1, -1)
    for v in (n, th_hat, ph_hat):
        np.testing.assert_allclose(np.linalg.norm(v[:, inner], axis=-1), 1)
    np.testing.assert_allclose(np.sum(n * th_hat, -1), 0, atol=1e-14)
    np.testing.assert_allclose(n[..., 2], np.broadcast_to(g.sg, (21, 11)))


def test_resample_layers():
    src = np.linspace(0, 2, 5)
    b = np.zeros((2, 3, 5, 3))
    b[..., 1] = 2 * src[None, None, :] + 1
    dst = np.array([-1.0, 0.0, 0.3, 1.0, 1.9, 5.0])
    out = resample_layers(b, src, dst)
    np.testing.assert_allclose(out[..., 1], np.broadcast_to(2 * np.clip(dst, 0, 2) + 1, (2, 3, 6)))
    np.testing.assert_array_equal(resample_layers(b, src, src), b)


def test_corners_to_centers():
    i, j = np.meshgrid(np.arange(5.0), np.arange(4.0), indexing='ij')
    v = np.stack([2 * i + 3 * j + 1, np.ones_like(i)], axis=-1)
    c = corners_to_centers(v)
    assert c.shape == (4, 3, 2)
    np.testing.assert_allclose(c[..., 0], 2 * (i[:-1, :-1] + 0.5) + 3 * (j[:-1, :-1] + 0.5) + 1)
    np.testing.assert_array_equal(c[..., 1], 1.0)
