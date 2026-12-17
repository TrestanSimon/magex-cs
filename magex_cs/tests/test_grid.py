import numpy as np
import pytest

from magex_cs.grid import ShellGrid, layers_between


def test_shell_grid():
    g = ShellGrid(10, 20, 8, 2.5, 20.0)
    assert g.rg[0] == pytest.approx(np.log(2.5))
    assert g.rg[-1] == pytest.approx(np.log(20.0))
    np.testing.assert_allclose(np.diff(g.rg), g.dr)
    np.testing.assert_allclose(g.rc, 0.5 * (g.rg[1:] + g.rg[:-1]))
    assert g.rss == 20.0


def test_layers_between():
    g = ShellGrid(10, 20, 8, 2.5, 20.0)
    assert g.layers_between(2.5, 20.0) == 8
    assert g.layers_between(1.0, 2.5) == 4
    assert g.layers_between(2.0, 2.01) == 2  # Never fewer than 2
    assert layers_between(1.0, np.e, 0.25) == 4


def test_unit_vectors():
    g = ShellGrid(10, 20, 8, 2.5, 20.0)
    n, th_hat, ph_hat = g.unit_vectors()
    assert n.shape == th_hat.shape == ph_hat.shape == (21, 11, 3)
    inner = slice(1, -1)
    for v in (n, th_hat, ph_hat):
        np.testing.assert_allclose(np.linalg.norm(v[:, inner], axis=-1), 1)
    np.testing.assert_allclose(np.sum(n * th_hat, -1), 0, atol=1e-14)
    np.testing.assert_allclose(n[..., 2], np.broadcast_to(g.sg, (21, 11)))
