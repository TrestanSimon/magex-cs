"""
Spherical harmonics on the CEA grid, for fitting the field on the cusp surface.
"""
import numpy as np
from scipy import fft, special

from magex_cs.grid import corners_to_centers

__all__ = ["cusp_K", "fit_cusp_vector", "schmidt_legendre", "harmonic_series", "vector_fit_boundary"]


def schmidt_legendre(cth, nmax):
    r"""
    Schmidt semi-normalized :math:`P_n^m(\cos\theta)` and
    :math:`dP_n^m/d\theta` for :math:`0 \le m \le n \le n_{max}`.

    Returns
    -------
    P, dP : numpy.ndarray
        Shape ``(nmax + 1,  nmax + 1) + cth.shape``, indexed ``[n, m]``.
        Entries with ``m > n`` are zero.
    """
    cth = np.asarray(cth, dtype=float)
    res = special.assoc_legendre_p_all(nmax, nmax, cth, norm=True, diff_n=1)
    n = np.arange(nmax + 1).reshape((-1,) + (1,) * (cth.ndim + 1))
    m = np.arange(nmax + 1).reshape((1, -1) + (1,) * cth.ndim)
    f = (-1.0) ** m * np.sqrt(2 * (2 - (m == 0)) / (2 * n + 1))
    sth = np.sqrt(np.clip(1 - cth**2, 0, None))
    return f * res[0, :, :nmax + 1], -sth * f * res[1, :, :nmax + 1]


def _check_longitudes(pc):
    pc = np.asarray(pc, dtype=float)
    d = pc[1] - pc[0]
    if not (np.allclose(np.diff(pc), d) and np.isclose(len(pc) * d, 2 * np.pi)):
        raise ValueError("Longitudes must be equally spaced over a full circle.")
    return pc[0]


def _longitude_sums(f, pc, nmax):
    r"""
    :math:`\sum_k f_k \cos(m\phi_k)` and :math:`\sum_k f_k \sin(m\phi_k)`
    along the last axis, for ``m = 0 .. nmax``, with `scipy.fft.rfft`.
    Shape ``f.shape[:-1] + (nmax + 1,)``.
    """
    m = np.arange(nmax + 1)
    F = fft.rfft(f, axis=-1)[..., :nmax + 1] * np.exp(-1j * m * _check_longitudes(pc))
    return F.real, -F.imag


def fit_cusp_vector(br, bt, bp, sc, pc, nmax, K):
    r"""
    Least-squares fit.

    Parameters
    ----------
    br, bt, bp : numpy.ndarray
        Field on cell centers, shape ``(ns, nphi)``.
    sc, pc : numpy.ndarray
        :math:`\cos\theta` and :math:`\phi` of the cell centers
        (``pc`` equally spaced).
    nmax : int
        Must be less than ``nphi / 2``.
    K : numpy.ndarray
        :math:`K_n`, length ``nmax + 1``.

    Returns
    -------
    g, h : numpy.ndarray
        Shape ``(nmax + 1, nmax + 1)``, indexed ``[n, m]``.
    """
    if 2 * nmax >= len(pc):
        raise ValueError("nmax must be less than half the number of longitudes.")
    P, dP = schmidt_legendre(sc, nmax)
    sth = np.sqrt(1 - sc**2)
    K = np.asarray(K, dtype=float)
    g = np.zeros((nmax + 1, nmax + 1))
    h = np.zeros_like(g)

    bp_s = bp / sth[:, None]
    brc, brs = _longitude_sums(br, pc, nmax)
    btc, bts = _longitude_sums(bt, pc, nmax)
    bpc, bps = _longitude_sums(bp_s, pc, nmax)

    for m in range(nmax + 1):
        c, s = np.cos(m * pc), np.sin(m * pc)
        n = slice(m, nmax + 1)
        Pm, dPm, Kn = P[n, m], dP[n, m], K[n]
        cc, ss = c @ c, s @ s
        PP = Pm @ Pm.T
        DD = dPm @ dPm.T
        QQ = (Pm / sth) @ (Pm / sth).T
        KK = np.outer(Kn, Kn)

        # cosine terms
        A = PP * cc + KK * (DD * cc + m * m * QQ * ss)
        b = Pm @ brc[:, m] - Kn * (dPm @ btc[:, m] - m * (Pm @ bps[:, m]))
        g[n, m] = np.linalg.solve(A, b)

        if m > 0:
            # sine terms
            A = PP * ss + KK * (DD * ss + m * m * QQ * cc)
            b = Pm @ brs[:, m] - Kn * (dPm @ bts[:, m] + m * (Pm @ bpc[:, m]))
            h[n, m] = np.linalg.solve(A, b)
    return g, h


def harmonic_series(g, h, sc, pc):
    r"""
    :math:`\sum_{n,m} P_n^m(\cos\theta)(g\cos m\phi + h\sin m\phi)`
    on the cell centers, shape ``(ns, nphi)``.
    """
    nmax = g.shape[0] - 1
    phi0 = _check_longitudes(pc)
    P, _ = schmidt_legendre(sc, nmax)
    A = np.einsum('nmj,nm->jm', P, g)
    B = np.einsum('nmj,nm->jm', P, h)
    nphi = len(pc)
    m = np.arange(nmax + 1)
    X = np.zeros((len(sc), nphi // 2 + 1), dtype=complex)
    X[:, :nmax + 1] = 0.5 * nphi * (A - 1j * B) * np.exp(1j * m * phi0)
    X[:, 0] *= 2
    return fft.irfft(X, n=nphi, axis=-1)


def cusp_K(nmax, a2, r_cusp, r_ss2):
    r"""
    :math:`K_n`.
    """
    n = np.arange(nmax + 1, dtype=float)
    q = ((r_cusp + a2) / (r_ss2 + a2)) ** (2 * n + 1)
    return (1 - q) * r_cusp / (r_cusp + a2) / ((n + 1) + n * q)


def vector_fit_boundary(b_top, br_cusp, grid, a2, nmax, r_ss2=None):
    """
    B_r just above the cusp surface from a least-squares fit to the
    reoriented vector field just below it.

    Parameters
    ----------
    b_top : numpy.ndarray
        Field below the cusp surface on its grid points, shape
        ``(nphi + 1, ns + 1, 3)``, components (B_phi, B_theta, B_r).
    br_cusp : numpy.ndarray
        :math:`B_r` on the cusp surface at the cell centers, ``(ns, nphi)``.
    grid : magex_cs.grid.RegionGrid
        The grid above the cusp surface (``r_inner`` is the cusp radius).
    a2 : float
        Current scale length of the field above the cusp surface.
    nmax : int
    r_ss2 : float, optional
        Source surface radius of the field above the cusp surface. Default: it
        decays to infinity.
    """
    bt = corners_to_centers(b_top[..., 1]).T
    bp = corners_to_centers(b_top[..., 0]).T
    flip = np.where(br_cusp < 0, -1.0, 1.0)
    K = cusp_K(nmax, a2, grid.r_inner, np.inf if r_ss2 is None else r_ss2)
    g, h = fit_cusp_vector(flip * br_cusp, flip * bt, flip * bp, grid.sc, grid.pc, nmax, K)
    return harmonic_series(g, h, grid.sc, grid.pc)
