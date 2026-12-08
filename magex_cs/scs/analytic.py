r"""
Analytic SCS solution for a dipole-like cusp surface field.

Used to test `magex_cs.scs.scs`.
"""
import numpy as np
from numpy.polynomial import legendre

__all__ = ["abs_cos_coefficients", "unsigned_dipole_field", "dipole_scs_field"]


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


def unsigned_dipole_field(r, psi, r_cusp, r_outer, b0=1.0, lmax=120):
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

    Returns
    -------
    br : numpy.ndarray
    bpsi : numpy.ndarray
    """
    x = np.asarray(r, dtype=float) / r_cusp
    R = r_outer / r_cusp
    mu = np.cos(psi)
    sin_psi = np.sin(psi)
    a = abs_cos_coefficients(lmax)

    br = a[0] / x**2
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
        bl = a[lp] / (lp + 1 + lp * q)
        br = br + bl * ((lp + 1) * x ** -(lp + 2) + lp * q * x ** (lp - 1)) * p
        bpsi = bpsi + bl / x * (x ** -(lp + 1) - q * x ** lp) * sin_dp
    return b0 * br, b0 * bpsi


def dipole_scs_field(r, psi, r_cusp, r_outer, b0=1.0, lmax=120):
    r"""
    SCS field for the cusp surface field :math:`B_0\cos\psi`.

    Returns
    -------
    br : numpy.ndarray
    bpsi : numpy.ndarray
    """
    br, bpsi = unsigned_dipole_field(r, psi, r_cusp, r_outer, b0, lmax)
    sign = np.where(np.cos(psi) >= 0, 1.0, -1.0)
    return sign * br, sign * bpsi
