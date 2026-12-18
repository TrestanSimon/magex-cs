"""
Reorientation and footpoint tracing for the Schatten current-sheet model.

The field in each shell comes from `magex_cs.shell.shell_field`.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from magex_cs.shell import shell_field

__all__ = []

BR_FLOOR = 0.05


def reoriented_shell(br_cusp, meta, grid, a=0.0, br_unsigned=None, r_ss=None):
    r"""
    Schatten (1971) current-sheet field above a cusp surface.

    Parameters
    ----------
    br_cusp : numpy.ndarray
        Signed :math:`B_r` on the cusp surface (cell centers).
    meta : dict-like
    grid : magex_cs.grid.ShellGrid
    a : float
    br_unsigned : numpy.ndarray, optional
        Boundary :math:`B_r` for the unsigned field.
        Default :math:`|B_r|`; the vector least-squares fit is passed instead for ``cusp_fit='vector'``.
    outer : {'radial', 'infinity'}
        Outer condition of the unsigned field.
    """
    if br_unsigned is None:
        br_unsigned = np.abs(br_cusp)
    if r_ss is None:
        b_unsigned, _ = shell_field(br_unsigned, meta, grid.r_inner, grid.r_outer, a, grid.rg, outer='infinity', monopole=True)
    else:
        b_unsigned = _field_with_source_surface(br_unsigned, meta, grid, a, r_ss)
    feet = trace_footpoints(b_unsigned, grid)
    sign = footpoint_sign(br_cusp, grid, feet)
    return b_unsigned * sign[..., np.newaxis], b_unsigned, feet

def _field_with_source_surface(br_unsigned, meta, grid, a, r_ss):
    rho_ss = np.log(r_ss)
    if r_ss >= grid.r_outer * (1 - 1e-12):
        b, _ = shell_field(br_unsigned, meta, grid.r_inner, r_ss, a, grid.rg, outer='radial', monopole=True)
        return b
    inside = grid.rg <= rho_ss
    rg = np.append(grid.rg[inside], rho_ss)
    b_in, _ = shell_field(br_unsigned, meta, grid.r_inner, r_ss, a, rg, outer='radial', monopole=True)
    b = np.zeros(b_in.shape[:2] + (len(grid.rg), 3))
    b[:, :, inside] = b_in[:, :, :-1]
    beyond = ~inside
    b[:, :, beyond, 2] = b_in[:, :, -1:, 2] * (r_ss / np.exp(grid.rg[beyond])) ** 2
    return b


def _unit_vectors(grid):
    phi, s = np.meshgrid(grid.pg, grid.sg, indexing='ij')
    sin_th = np.sqrt(np.clip(1 - s**2, 0, None))
    n = np.stack((sin_th * np.cos(phi), sin_th * np.sin(phi), s), axis=-1)
    th_hat = np.stack((s * np.cos(phi), s * np.sin(phi), -sin_th), axis=-1)
    ph_hat = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    return n, th_hat, ph_hat


def _normalise(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _to_phi_s(v):
    phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), 2 * np.pi)
    s = np.clip(v[..., 2], -1, 1)
    return np.stack((phi, s), axis=-1)


def trace_footpoints(b, grid):
    n, th_hat, ph_hat = _unit_vectors(grid)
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
        n_pred = _normalise(n - dr * t_upper)
        t_mid = RegularGridInterpolator(pts, t_lower)(_to_phi_s(n_pred))
        n_back = _normalise(n - 0.5 * dr * (t_upper + t_mid))
        f = _normalise(RegularGridInterpolator(pts, feet[:, :, k])(_to_phi_s(n_back)))
        # Pole rows are one physical point each.
        f[:, 0] = _normalise(f[:, 0].mean(axis=0))
        f[:, -1] = _normalise(f[:, -1].mean(axis=0))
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
