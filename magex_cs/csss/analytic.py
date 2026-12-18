import numpy as np
from numpy.polynomial import legendre

from magex_cs.scs.analytic import abs_cos_coefficients, dipole_scs_field
from magex_cs.scs.cusp_fit import cusp_K

__all__ = ["inner_dipole_field", "vector_fit_coefficients", "csss_dipole_field"]


def inner_dipole_field(r, psi, a, b0=1.0):
    """
    Field below the cusp surface.
    """
    r = np.asarray(r, dtype=float)
    br = b0 * (1 + a) * np.cos(psi) / (r**2 * (r + a))
    bpsi = b0 * (1 + a) * np.sin(psi) / (2 * r * (r + a) ** 2)
    return br, bpsi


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
    """
    Field everywhere in :math:`1 \\le r \\le r_{ss}`. Returns ``br, bpsi``.
    """
    r = np.asarray(r, dtype=float)
    br_in, bpsi_in = inner_dipole_field(r, psi, a, b0)
    b_cusp = b0 * (1 + a) / (r_cusp**2 * (r_cusp + a))
    coef = None
    if cusp_fit == 'vector':
        coef = vector_fit_coefficients(r_cusp, r_ss, a, nmax_cusp, b0)
        lmax = nmax_cusp
    r_out = np.maximum(r, r_cusp)
    br_out, bpsi_out = dipole_scs_field(r_out, psi, r_cusp, r_ss, b_cusp, lmax, a, coef)
    below = r <= r_cusp
    return np.where(below, br_in, br_out), np.where(below, bpsi_in, bpsi_out)
