import numpy as np
import pytest

from magex_cs.scs import cusp_fit as H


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
