"""
Reorientation and footpoint tracing for the Schatten current-sheet model.

The field in each shell comes from `magex_cs.shell.region_field`.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from magex_cs.solver import region_field

__all__ = ["footpoint_sign", "reoriented_region", "trace_footpoints"]

BR_FLOOR = 0.05


def reoriented_region(br_cusp, meta, grid, a2=0.0, br_unsigned=None, r_ss2=None):
    r"""
    Schatten (1971) current-sheet field above a cusp surface.

    Parameters
    ----------
    br_cusp : numpy.ndarray
        Signed :math:`B_r` on the cusp surface (cell centers).
    meta : dict-like
    grid : magex_cs.grid.RegionGrid
    a2 : float
    br_unsigned : numpy.ndarray, optional
        Boundary :math:`B_r` for the unsigned field.
        Default :math:`|B_r|`; the vector least-squares fit is passed instead for
        ``cusp_fit='vector'``.
    r_ss2 : float, optional
        Source surface radius, at or below the outer edge of ``grid``. The
        tangential field is zero there, and beyond it the field is radial with
        :math:`B_r \propto r^{-2}`. Default: none, the field decays to infinity.

    Returns
    -------
    b, b_unsigned, footpoints : numpy.ndarray
    """
    if br_unsigned is None:
        br_unsigned = np.abs(br_cusp)
    if r_ss2 is None:
        b_unsigned, _ = region_field(br_unsigned, meta, grid.r_inner, grid.r_outer, a2, grid.rg, outer='infinity', monopole=True)
    else:
        b_unsigned = _field_with_source_surface(br_unsigned, meta, grid, a2, r_ss2)
    feet = trace_footpoints(b_unsigned, grid)
    sign = footpoint_sign(br_cusp, grid, feet)
    return b_unsigned * sign[..., np.newaxis], b_unsigned, feet


def _field_with_source_surface(br_unsigned, meta, grid, a2, r_ss2):
    """
    The unsigned field with a source surface at ``r_ss2``, on all layers of
    ``grid``. Layers beyond ``r_ss2`` (``grid.r_outer > r_ss2``) are radial:
    the tangential field is zero and :math:`B_r` falls as :math:`r^{-2}`.
    """
    rho_ss = np.log(r_ss2)
    if r_ss2 >= grid.r_outer * (1 - 1e-12):
        b, _ = region_field(br_unsigned, meta, grid.r_inner, r_ss2, a2, grid.rg, outer='radial', monopole=True)
        return b
    inside = grid.rg <= rho_ss
    rg = np.append(grid.rg[inside], rho_ss)
    b_in, _ = region_field(br_unsigned, meta, grid.r_inner, r_ss2, a2, rg, outer='radial', monopole=True)
    b = np.zeros(b_in.shape[:2] + (len(grid.rg), 3))
    b[:, :, inside] = b_in[:, :, :-1]
    beyond = ~inside
    b[:, :, beyond, 2] = b_in[:, :, -1:, 2] * (r_ss2 / np.exp(grid.rg[beyond])) ** 2
    return b


def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _to_phi_s(v):
    phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), 2 * np.pi)
    s = np.clip(v[..., 2], -1, 1)
    return np.stack((phi, s), axis=-1)


def trace_footpoints(b, grid):
    r"""
    Map every grid point back to the inner edge of ``grid`` along ``b``.

    Along a field line :math:`d\hat{n}/d\rho = \mathbf{B}_t / B_r`, with
    :math:`\hat{n}` the angular position and :math:`\mathbf{B}_t` the
    tangential field. Where the unsigned field has :math:`B_r` below ``BR_FLOOR`` of
    :math:`|B|` (next to the sheet, or if it has inward field) the footpoint
    is approximate.

    Returns
    -------
    numpy.ndarray
        Footpoint unit vectors, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    """
    n, th_hat, ph_hat = grid.unit_vectors()
    pts = (grid.pg, grid.sg)
    dr = grid.dr

    def tangent(k):
        bp, bt, br = b[:, :, k, 0], b[:, :, k, 1], b[:, :, k, 2]
        floor = BR_FLOOR * np.sqrt(bp**2 + bt**2 + br**2)
        br_eff = np.where(br > floor, br, floor)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (bt[..., None] * th_hat + bp[..., None] * ph_hat) / br_eff[..., None]
        return np.nan_to_num(t)

    feet = np.empty(b.shape[:3] + (3,))
    feet[:, :, 0] = n
    t_lower = tangent(0)
    for k in range(grid.nr):
        t_upper = tangent(k + 1)
        n_pred = _normalize(n - dr * t_upper)
        t_mid = RegularGridInterpolator(pts, t_lower)(_to_phi_s(n_pred))
        n_back = _normalize(n - 0.5 * dr * (t_upper + t_mid))
        f = _normalize(RegularGridInterpolator(pts, feet[:, :, k])(_to_phi_s(n_back)))
        # Pole rows are one physical point each.
        f[:, 0] = _normalize(f[:, 0].mean(axis=0))
        f[:, -1] = _normalize(f[:, -1].mean(axis=0))
        feet[:, :, k + 1] = f
        t_lower = t_upper
    return feet


def footpoint_sign(br_cusp, grid, feet):
    """
    Sign of ``br_cusp`` (cell centers, ``(ns, nphi)``) at each footpoint.
    """
    data = np.asarray(br_cusp).T
    data = np.concatenate((data[-1:], data, data[:1]), axis=0)
    data = np.concatenate((data[:, :1], data, data[:, -1:]), axis=1)
    pc = np.concatenate(([grid.pc[0] - grid.dp], grid.pc, [grid.pc[-1] + grid.dp]))
    sc = np.concatenate(([-1.0], grid.sc, [1.0]))
    br_foot = RegularGridInterpolator((pc, sc), data)(_to_phi_s(feet))
    return np.where(br_foot >= 0, 1.0, -1.0)
