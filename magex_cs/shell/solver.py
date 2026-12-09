import warnings

import numpy as np
from sunkit_magex import pfss as _pfss

import sunpy.map

from magex_cs.shell.decaying import decaying_pfss

__all__ = ["shell_field", "resample_layers"]

MIN_LAYERS = 20


class _Overflow(RuntimeError):
    pass


def _solve(bmap, nr, rss, outer='radial'):
    """
    ``outer='radial'``: use `sunkit_magex.pfss.pfss`.
    ``outer='infinity'``: use `decaying_pfss`.
    """
    inp = _pfss.Input(bmap, nr, rss)
    out = decaying_pfss(inp) if outer == 'infinity' else _pfss.pfss(inp)
    if not np.all(np.isfinite(out.bc[0])):
        raise _Overflow(f"sunkit_magex.pfss.pfss overflowed with nr={nr}, rss={rss:.3g}")
    return out


def eta(r, a):
    r"""
    :math:`\eta(r) = (1 + a / r)^2` from case III in Bogdan & Low (1986)
    """
    return (1 + a / r) ** 2


def shell_field(br_inner, meta, r_in, r_out, a, target_rg, *, outer='radial', monopole=False, oversample=2):
    r"""
    Solve for the Bogdan & Low field in the shell :math:`r_{in} \le r \le r_{out}`.

    Parameters
    ----------
    br_inner : numpy.ndarray
        :math:`B_r` at ``r_in`` on the cell centers of the input map, shape ``(ns, nphi)``.
    meta : dict-like
        Map metadata to wrap the boundary in (any full-Sun CEA header).
    r_in : float
    r_out : float
    a : float
        Current scale length; 0 gives a potential field.
    target_rg : numpy.ndarray
        :math:`\ln r` of the layers on which to return the field, within ``[ln r_in, ln r_out]``.
    outer : {'radial', 'infinity'}
        ``'radial'``: tangential field vanishes at ``r_out`` (source surface).
        ``'infinity'``: the field decays to infinity with no source surface
        (``r_out`` is then just where the output stops).
    monopole : bool
        Keep the mean of the boundary field as an :math:`l = 0` term.
        `sunkit_magex.pfss.pfss` always drops it, so it is added analytically.
    oversample : int
        Unless the output layers coincide with the solver's own (``a = 0`` and ``outer = 'radial'``),
        solve on this many times more radial layers and interpolate. The finite-difference error falls
        as the square of the layer spacing, so this is worth 3x in accuracy.
    """
    if outer not in ('radial', 'infinity'):
        raise ValueError("outer must be 'radial' or 'infinity'")
    target_rg = np.asarray(target_rg, dtype=float)
    x_in, x_out = r_in + a, r_out + a
    bx_in = np.asarray(br_inner, dtype=float) / eta(r_in, a)
    mono = bx_in.mean() if monopole else 0.0

    n_target = len(target_rg) - 1
    exact = (
        (a == 0)
        and (outer == 'radial')
        and (n_target > 0)
        and np.allclose(target_rg, np.linspace(np.log(r_in), np.log(r_out), n_target + 1))
    )
    ln_x = np.log(x_out / x_in)
    if exact:
        nr_x = n_target
    else:
        # Match the output's radial spacing (in ln r) and oversample
        d_rho = (np.log(r_out) - np.log(r_in)) / max(n_target, 1)
        nr_x = max(int(np.ceil(oversample * ln_x / d_rho)), 2)
    bmap = sunpy.map.Map(bx_in - mono, meta)

    while True:
        dx = ln_x / nr_x
        try:
            shell = _solve(bmap, nr_x, np.exp(ln_x), outer)
            break
        except _Overflow:
            if int(nr_x * 0.75) < MIN_LAYERS:
                raise ValueError(f"sunkit_magex.pfss.pfss overflows with {nr_x} radial layers on this map.")
            nr_x = int(nr_x * 0.75)
            exact = False
            warnings.warn(f"Solved on {nr_x} layers and interpolated to the requested ones.")

    unit = shell.bunit
    bt = np.array(shell.bg.to_value(unit), dtype=float)
    br_c = np.array(shell.bc[0].to_value(unit), dtype=float)[..., np.newaxis]

    xg = x_in * np.exp(dx * np.arange(nr_x + 1))
    bt[..., 2] += mono * (x_in / xg) ** 2
    br_c[..., 0] += mono * (x_in / xg) ** 2

    scale = xg / (xg - a)
    bt[..., :2] *= scale[:, None]
    bt[..., 2] *= scale ** 2
    br_c[..., 0] *= scale ** 2

    if exact:
        return bt, br_c[..., 0].transpose(1, 0, 2)

    x_target = np.log(np.exp(target_rg) + a)
    return (
        resample_layers(bt, np.log(xg), x_target),
        resample_layers(br_c, np.log(xg), x_target)[..., 0].transpose(1, 0, 2)
    )


def resample_layers(b, src, dst):
    """
    Linearly interpolate ``b`` from coordinates ``src`` to ``dst``.
    """
    dst = np.clip(dst, src[0], src[-1])
    k = np.clip(np.searchsorted(src, dst) - 1, 0, len(src) - 2)
    w = (dst - src[k]) / (src[k + 1] - src[k])
    return (
        b[:, :, k] * (1 - w)[None, None, :, None] +
        b[:, :, k + 1] * w[None, None, :, None]
    )
