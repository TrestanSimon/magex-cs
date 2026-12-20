"""
Analytic solutions.
"""
import numpy as np
from numpy.polynomial import legendre

from magex_cs.scs.cusp_fit import cusp_K

__all__ = ["abs_cos_coefficients", "unsigned_dipole_field", "dipole_scs_field", "vector_fit_coefficients", "csss_dipole_field", "decaying_dipole_field"]


def abs_cos_coefficients(lmax):
    r"""
    Legendre coefficients :math:`a_l` of :math:`|x|` on :math:`[-1, 1]`, for :math:`l = 0 \dots l_{max}`.
    """
    nodes, weights = legendre.leggauss(lmax // 2 + 2)
    x = 0.5 * (nodes + 1)
    w = 0.5 * weights
    a = np.zeros(lmax + 1)
    for l in range(0, lmax + 1, 2):  # noqa: E741
        c = np.zeros(l + 1)
        c[l] = 1
        a[l] = (2 * l + 1) * np.sum(w * x * legendre.legval(x, c))
    return a


def unsigned_dipole_field(r, psi, r_cusp, r_outer, b0=1.0, lmax=120, a=0.0, coef=None):
    r"""
    Potential field of :math:`B_0|\cos\psi|` on the cusp surface.

    Parameters
    ----------
    r : array-like
        Radius, in the same units of ``r_cusp`` and ``r_outer``.
    psi : array-like
        Angle from the dipole axis, in radians.
    r_cusp : float
    r_outer : float
    b0 : float
    lmax : int
        Highest Legendre degree kept.
    a : float
        Current scale length.
    coef : numpy.ndarray, optional
        Legendre coefficients of the cusp surface :math:`B_r` to use instead
        of those of :math:`B_0|\cos\psi|` (``b0`` is then ignored).

    Returns
    -------
    br : numpy.ndarray
    bpsi : numpy.ndarray
    """
    r = np.asarray(r, dtype=float)
    x = (r + a) / (r_cusp + a)
    R = (r_outer + a) / (r_cusp + a)
    if coef is None:
        coef = b0 * abs_cos_coefficients(lmax)
    else:
        coef = np.asarray(coef, dtype=float)
        coef = np.pad(coef, (0, max(0, lmax + 1 - len(coef))))[:lmax + 1]
    b0 = (r_cusp / (r_cusp + a)) ** 2
    mu = np.cos(psi)
    sin_psi = np.sin(psi)
    br = coef[0] / x**2
    bpsi = np.zeros(np.broadcast(x, mu).shape)
    p_prev, p = np.ones_like(mu), mu.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_sin = np.where(sin_psi > 1e-12, 1 / sin_psi, 0.0)
    for l in range(1, lmax):  # noqa: E741
        p_prev, p = p, ((2 * l + 1) * mu * p - l * p_prev) / (l + 1)
        lp = l + 1
        if lp % 2:
            continue
        sin_dp = lp * (p_prev - mu * p) * inv_sin
        q = R ** -(2 * lp + 1)
        bl = coef[lp] / (lp + 1 + lp * q)
        br = br + bl * ((lp + 1) * x ** -(lp + 2) + lp * q * x ** (lp - 1)) * p
        bpsi = bpsi + bl / x * (x ** -(lp + 1) - q * x ** lp) * sin_dp
    s = (r + a) / r
    return b0 * br * s**2, b0 * bpsi * s


def dipole_scs_field(r, psi, r_cusp, r_outer, b0=1.0, lmax=120, a=0.0, coef=None):
    r"""
    SCS field for the cusp surface field :math:`B_0\cos\psi`.

    Returns
    -------
    br : numpy.ndarray
    bpsi : numpy.ndarray
    """
    br, bpsi = unsigned_dipole_field(r, psi, r_cusp, r_outer, b0, lmax, a, coef)
    sign = np.where(np.cos(psi) >= 0, 1.0, -1.0)
    return sign * br, sign * bpsi


def vector_fit_coefficients(r_cusp, r_ss, a, nmax, b0=1.0):
    """
    Legendre coefficients :math:`g_n` (``n <= nmax``) of :math:`B_r` just
    above the cusp surface for ``cusp_fit='vector'``.
    """
    b_c = b0 * (1 + a) / (r_cusp**2 * (r_cusp + a))
    t_c = b0 * (1 + a) / (2 * r_cusp * (r_cusp + a) ** 2)
    b = b_c * abs_cos_coefficients(nmax)
    nodes, weights = legendre.leggauss(nmax + 4)
    mu, w = 0.5 * (nodes + 1), 0.5 * weights
    t = np.zeros(nmax + 1)
    for n in range(2, nmax + 1, 2):
        c = np.zeros(n + 1)
        c[n] = 1
        dp = legendre.legval(mu, legendre.legder(c))
        integral = 2 * np.sum(w * t_c * (1 - mu**2) * (-dp))
        t[n] = (2 * n + 1) / (2 * n * (n + 1)) * integral
    n = np.arange(nmax + 1)
    K = cusp_K(nmax, a, r_cusp, r_ss)
    return (b - K * n * (n + 1) * t) / (1 + K**2 * n * (n + 1))


def csss_dipole_field(r, psi, r_cusp, r_ss, a, b0=1.0, lmax=120, cusp_fit='radial', nmax_cusp=30):
    r = np.asarray(r, dtype=float)
    br_in, bpsi_in = decaying_dipole_field(r, psi, a, b0)
    b_cusp = b0 * (1 + a) / (r_cusp**2 * (r_cusp + a))
    coef = None
    if cusp_fit == 'vector':
        coef = vector_fit_coefficients(r_cusp, r_ss, a, nmax_cusp, b0)
        lmax = nmax_cusp
    r_out = np.maximum(r, r_cusp)
    br_out, bpsi_out = dipole_scs_field(r_out, psi, r_cusp, r_ss, b_cusp, lmax, a, coef)
    below = r <= r_cusp
    return np.where(below, br_in, br_out), np.where(below, bpsi_in, bpsi_out)


def decaying_dipole_field(r, psi, a=0.0, b0=1.0):
    r = np.asarray(r, dtype=float)
    br = b0 * (1 + a) * np.cos(psi) / (r**2 * (r + a))
    bpsi = b0 * (1 + a) * np.sin(psi) / (2 * r * (r + a) ** 2)
    return br, bpsi
