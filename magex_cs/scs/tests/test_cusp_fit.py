"""
`magex_cs.scs._cusp_fit`
"""
import numpy as np
import pytest

from magex_cs.grid import RegionGrid
from magex_cs.scs import _cusp_fit as H
from magex_cs.tests import analytic


def test_vector_fit_round_trip():
    rng = np.random.default_rng(0)
    nmax, ns, nphi = 8, 40, 80
    sc = -1 + (np.arange(ns) + 0.5) * 2 / ns
    pc = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    g = np.tril(rng.normal(size=(nmax + 1, nmax + 1)))
    h = np.tril(rng.normal(size=(nmax + 1, nmax + 1)))
    h[:, 0] = 0
    K = H.cusp_K(nmax, 0.7, 2.5, 15)
    P, dP = H.schmidt_legendre(sc, nmax)
    m = np.arange(nmax + 1)
    cos, sin = np.cos(np.outer(m, pc)), np.sin(np.outer(m, pc))
    sth = np.sqrt(1 - sc**2)
    br = np.einsum('nmj,nm,mi->ji', P, g, cos) + np.einsum('nmj,nm,mi->ji', P, h, sin)
    bt = -(np.einsum('nmj,nm,mi->ji', dP, K[:, None] * g, cos) +
           np.einsum('nmj,nm,mi->ji', dP, K[:, None] * h, sin))
    bp = -(np.einsum('nmj,nm,mi->ji', P, K[:, None] * m * g, -sin) +
           np.einsum('nmj,nm,mi->ji', P, K[:, None] * m * h, cos)) / sth[:, None]
    g2, h2 = H.fit_cusp_vector(br, bt, bp, sc, pc, nmax, K)
    np.testing.assert_allclose(g2, g, atol=1e-10)
    np.testing.assert_allclose(h2, h, atol=1e-10)
    np.testing.assert_allclose(H.harmonic_series(g, h, sc, pc), br, atol=1e-10)


def test_schmidt_legendre_known_values():
    th = np.linspace(0.1, 3.0, 7)
    P, dP = H.schmidt_legendre(np.cos(th), 3)
    np.testing.assert_allclose(P[1, 0], np.cos(th), atol=1e-14)
    np.testing.assert_allclose(P[1, 1], np.sin(th), atol=1e-14)
    np.testing.assert_allclose(P[2, 0], 0.5 * (3 * np.cos(th)**2 - 1), atol=1e-14)
    np.testing.assert_allclose(P[2, 2], np.sqrt(3) / 2 * np.sin(th)**2, atol=1e-14)
    np.testing.assert_allclose(dP[1, 1], np.cos(th), atol=1e-13)
    np.testing.assert_allclose(dP[2, 0], -3 * np.cos(th) * np.sin(th), atol=1e-13)
    assert np.all(P[1, 2:] == 0)


def test_cusp_fit_rejects_unequal_longitudes():
    with pytest.raises(ValueError, match='equally spaced'):
        H.harmonic_series(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(4), np.linspace(0, 2, 10))


@pytest.mark.parametrize('a', [0.0, 0.5, 1.5])
def test_cusp_K_for_a_source_surface_at_infinity(a):
    n = np.arange(31)
    np.testing.assert_allclose(H.cusp_K(30, a, 2.5, np.inf), H.cusp_K(30, a, 2.5, 1e6), rtol=1e-5)
    np.testing.assert_allclose(H.cusp_K(30, a, 2.5, np.inf), 2.5 / (2.5 + a) / (n + 1), rtol=1e-14)
    near, far = H.cusp_K(30, a, 2.5, 5.0), H.cusp_K(30, a, 2.5, np.inf)
    assert np.all(near[1:5] < far[1:5])
    assert np.all(near <= far)


def test_vector_fit_boundary_without_a_source_surface_is_the_distant_one():
    grid = RegionGrid(24, 48, 10, 2.5, 8.0)
    rng = np.random.default_rng(1)
    b_top = rng.normal(size=(grid.nphi + 1, grid.ns + 1, 3))
    br_cusp = rng.normal(size=(grid.ns, grid.nphi))
    kwargs = dict(grid=grid, a2=0.5, nmax=10)
    decaying = H.vector_fit_boundary(b_top, br_cusp, r_ss2=None, **kwargs)
    distant = H.vector_fit_boundary(b_top, br_cusp, r_ss2=1e6, **kwargs)
    np.testing.assert_allclose(decaying, distant, rtol=1e-9, atol=1e-12)


def test_analytic_vector_coefficients_a0():
    # K_n for a = 0 and an infinitely distant outer boundary is 1/(n+1).
    np.testing.assert_allclose(H.cusp_K(10, 0.0, 2.5, 1e9), 1 / (np.arange(11) + 1), rtol=1e-6)
    assert analytic.vector_fit_coefficients(2.5, 15.0, 0.0, 10)[2] != 0
