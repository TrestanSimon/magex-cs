import numpy as np

import sunpy.map

from magex_cs.scs import analytic as scs_analytic
from magex_cs.utils import dipole_axis, dipole_map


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


def scs_on_grid(grid, tilt_deg, signed, r_cusp=2.5, r_outer=21.5):
    f = scs_analytic.dipole_scs_field if signed else scs_analytic.unsigned_dipole_field
    def field(r, psi):
        return f(r, psi, r_cusp, r_outer)
    return dipole_on_grid(grid, tilt_deg, field)


def potential_dipole_on_grid(grid, tilt_deg):
    def field(r, psi):
        return np.cos(psi) / r**3, np.sin(psi) / (2 * r**3)
    return dipole_on_grid(grid, tilt_deg, field)


def quadrupole_map(tilt_deg=30, nphi=180, ns=90, weight=0.4):
    base = dipole_map(tilt_deg, nphi, ns)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    quad = 1.5 * S**2 - 0.5 + 0.8 * np.sqrt(1 - S**2) * S * np.cos(P - 1.0)
    return sunpy.map.Map((base.data + weight * quad, base.meta))
