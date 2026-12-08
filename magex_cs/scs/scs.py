import warnings

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sunkit_magex import pfss as _pfss

import sunpy.map

from magex_cs.scs.output import Output

__all__ = ["scs"]

_BR_FLOOR = 0.05


def scs(input):
    r"""
    Compute a Schatten current sheet (SCS) model.

    Parameters
    ----------
    input : magex_cs.scs.Input

    Returns
    -------
    magex_cs.scs.Output
    """
    grid = input.grid
    br_cusp = np.asarray(input.br, dtype=float)
    unit = input.map.unit

    br_abs = np.abs(br_cusp)
    monopole = br_abs.mean()  # CEA pixels have equal area
    meta = input.map.meta.copy()
    shell_in = _pfss.Input(sunpy.map.Map(br_abs - monopole, meta), grid.nr, grid.r_outer / grid.r_inner)

    shell_out = _pfss.pfss(shell_in)
    b_unsigned = np.array(shell_out.bg.to_value(shell_out.bunit), dtype=float)

    # Add monopole back
    b_unsigned[..., 2] += monopole * np.exp(-2 * (grid.rg - grid.rg[0]))

    feet = _trace_footpoints(b_unsigned, grid)
    sign = _footpoint_sign(br_cusp, grid, feet)
    b = b_unsigned * sign[..., np.newaxis]

    return Output(b, b_unsigned, feet, grid, input.map, unit=unit)


def _unit_vectors(grid):
    phi, s = np.meshgrid(grid.pg, grid.sg, indexing='ij')
    sin_th = np.sqrt(np.clip(1 - s**2, 0, None))
    sin_ph, cos_ph = np.sin(phi), np.cos(phi)

    n = np.stack((
        sin_th * cos_ph,
        sin_th * sin_ph,
        s,
    ), axis=-1)
    th_hat = np.stack((
        s * cos_ph,
        s * sin_ph,
        -sin_th,
    ), axis=-1)
    ph_hat = np.stack((
        -sin_ph,
        cos_ph,
        np.zeros_like(phi),
    ), axis=-1)

    return n, th_hat, ph_hat


def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _to_phi_s(v):
    phi = np.mod(np.arctan2(v[..., 1], v[..., 0]), 2 * np.pi)
    s = np.clip(v[..., 2], -1, 1)
    return np.stack((phi, s), axis=-1)


def _trace_footpoints(b, grid):
    r"""
    Map every grid point back to the cusp surface along ``b``.

    Returns
    -------
    numpy.ndarray
        Footpoint unit vectors, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    """
    n, th_hat, ph_hat = _unit_vectors(grid)
    pts = (grid.pg, grid.sg)
    dr = grid.dr

    def tangent(k):
        bp, bt, br = b[:, :, k, 0], b[:, :, k, 1], b[:, :, k, 2]
        modb = np.sqrt(bp**2 + bt**2 + br**2)
        floor = _BR_FLOOR * modb
        br_eff = np.where(br > floor, br, floor)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (bt[..., None] * th_hat + bp[..., None] * ph_hat) / br_eff[..., None]
        return np.nan_to_num(t)

    n_inward = int(np.sum(b[..., 2] <= _BR_FLOOR * np.linalg.norm(b, axis=-1)))
    if n_inward:
        warnings.warn(f"{n_inward} grid points have B_r <= {_BR_FLOOR} |B| in the unsigned field.")

    feet = np.empty(b.shape[:3] + (3,))
    feet[:, :, 0] = n
    t_lower = tangent(0)

    for k in range(grid.nr):
        t_upper = tangent(k + 1)
        n_pred = _normalize(n - dr * t_upper)
        t_mid = RegularGridInterpolator(pts, t_lower)(_to_phi_s(n_pred))
        n_back = _normalize(n - 0.5 * dr * (t_upper + t_mid))
        f = _normalize(RegularGridInterpolator(pts, feet[:, :, k])(_to_phi_s(n_back)))
        # Poles
        f[:, 0] = _normalize(f[:, 0].mean(axis=0))
        f[:, -1] = _normalize(f[:, -1].mean(axis=0))

        feet[:, :, k + 1] = f
        t_lower = t_upper

    return feet


def _footpoint_sign(br_cusp, grid, feet):
    """
    Sign of the original cusp-surface Br at each footpoint
    """
    # Pad data
    data = br_cusp.T
    data = np.concatenate((data[-1:], data, data[:1]), axis=0)
    data = np.concatenate((data[:, :1], data, data[:, -1:]), axis=1)
    pc = np.concatenate(([grid.pc[0] - grid.dp], grid.pc, [grid.pc[-1] + grid.dp]))
    sc = np.concatenate(([-1.0], grid.sc, [1.0]))

    br_foot = RegularGridInterpolator((pc, sc), data)(_to_phi_s(feet))
    return np.where(br_foot >= 0, 1.0, -1.0)
