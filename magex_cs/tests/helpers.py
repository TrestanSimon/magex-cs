import numpy as np

from magex_cs.scs import analytic as scs_analytic
from magex_cs.utils import dipole_axis

__all__ = ["csss_on_grid", "dipole_on_grid", "potential_dipole_on_grid", "scs_on_grid"]


def dipole_on_grid(grid, tilt_deg, field, r_factor=1.0):
    n, th_hat, ph_hat = grid.unit_vectors()
    shape = (grid.nphi + 1, grid.ns + 1, grid.nr + 1)
    axis = dipole_axis(tilt_deg)
    cos_psi = np.clip(n @ axis, -1, 1)
    psi = np.arccos(cos_psi)
    with np.errstate(divide='ignore', invalid='ignore'):
        psi_hat = np.nan_to_num((n * cos_psi[..., None] - axis) / np.sin(psi)[..., None])
    r = np.broadcast_to(np.exp(grid.rg) * r_factor, shape)
    br, bpsi = field(r, np.broadcast_to(psi[..., None], shape))
    bt = bpsi * np.sum(psi_hat * th_hat, axis=-1)[..., None]
    bp = bpsi * np.sum(psi_hat * ph_hat, axis=-1)[..., None]
    return (
        np.stack((bp, bt, br), axis=-1),
        np.broadcast_to(cos_psi[..., None], shape),
        np.broadcast_to(grid.sg[None, :, None], shape),
    )


def csss_on_grid(grid, tilt_deg, a, above_cusp=False, cusp_fit='radial', r_cusp=2.5, r_ss=15.0):
    def field(r, psi):
        return scs_analytic.csss_dipole_field(r, psi, r_cusp, r_ss, a, cusp_fit=cusp_fit)
    return dipole_on_grid(grid, tilt_deg, field, 1 + 1e-12 if above_cusp else 1.0)


def scs_on_grid(grid, tilt_deg, signed, r_cusp=2.5, r_outer=21.5):
    f = scs_analytic.dipole_scs_field if signed else scs_analytic.unsigned_dipole_field
    def field(r, psi):
        return f(r, psi, r_cusp, r_outer)
    return dipole_on_grid(grid, tilt_deg, field)


def potential_dipole_on_grid(grid, tilt_deg):
    def field(r, psi):
        return np.cos(psi) / r**3, np.sin(psi) / (2 * r**3)
    return dipole_on_grid(grid, tilt_deg, field)
