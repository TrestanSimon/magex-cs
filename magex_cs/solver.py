"""
The field solver shared by all models.
"""
import warnings

import numpy as np
from sunkit_magex import pfss as _pfss
from sunkit_magex.pfss.pfss import _A_diag, _als_alp, _eigh

import sunpy.map

from magex_cs._checks import check_current_scale, check_cusp_radius, validate_br_map
from magex_cs._threads import single_threaded_blas
from magex_cs.grid import RegionGrid, resample_layers
from magex_cs.output import RegionOutput

__all__ = ["solve", "region_field", "decaying_pfss"]

#: Fewest radial layers to fall back to before giving up on an overflow.
MIN_LAYERS = 20


class _Overflow(RuntimeError):
    pass


def _pfss_solution(bmap, nr, rss, outer='radial'):
    """
    ``outer='radial'``: use `sunkit_magex.pfss.pfss`.
    ``outer='infinity'``: use `decaying_pfss`.
    """
    inp = _pfss.Input(bmap, nr, rss)
    out = decaying_pfss(inp) if outer == 'infinity' else _pfss.pfss(inp)
    if not np.all(np.isfinite(out.bc[0])):
        raise _Overflow(f"sunkit_magex.pfss.pfss overflowed with nr={nr}, rss={rss:.3g}")
    return out


def _eta(r, a):
    r"""
    :math:`\eta(r) = (1 + a / r)^2` from case III in Bogdan & Low (1986)
    """
    return (1 + a / r) ** 2


@single_threaded_blas
def region_field(br_inner, meta, r_in, r_out, a, target_rg, *, outer='radial', monopole=False, oversample=None, interpolation='cubic'):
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
    interpolation : {'cubic', 'linear'}
        How the solver's layers are interpolated onto ``target_rg``.

    Returns
    -------
    b : numpy.ndarray
        Field on grid points, shape ``(nphi + 1, ns + 1, len(target_rg), 3)``,
        components (B_phi, B_theta, B_r).
    br_centers : numpy.ndarray
        :math:`B_r` on the cell centers of each layer, shape
        ``(ns, nphi, len(target_rg))``. The last layer is the boundary for a
        region above this one.
    """
    if outer not in ('radial', 'infinity'):
        raise ValueError("outer must be 'radial' or 'infinity'")
    target_rg = np.asarray(target_rg, dtype=float)
    if oversample is None:
        oversample = 2 if a == 0 else 4
    x_in, x_out = r_in + a, r_out + a
    bx_in = np.asarray(br_inner, dtype=float) / _eta(r_in, a)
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
            sol = _pfss_solution(bmap, nr_x, np.exp(ln_x), outer)
            break
        except _Overflow:
            if int(nr_x * 0.75) < MIN_LAYERS:
                raise ValueError(f"sunkit_magex.pfss.pfss overflows with {nr_x} radial layers on this map.")
            nr_x = int(nr_x * 0.75)
            exact = False
            warnings.warn(f"Solved on {nr_x} layers and interpolated to the requested ones.")

    unit = sol.bunit
    bt = np.array(sol.bg.to_value(unit), dtype=float)
    br_c = np.array(sol.bc[0].to_value(unit), dtype=float)[..., np.newaxis]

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
        resample_layers(bt, np.log(xg), x_target, interpolation),
        resample_layers(br_c, np.log(xg), x_target, interpolation)[..., 0].transpose(1, 0, 2)
    )


@single_threaded_blas
def decaying_pfss(input):
    """
    Like `sunkit_magex.pfss.pfss`, but the field decays to infinity.

    Returns
    -------
    ~sunkit_magex.pfss.Output
    """
    grid = input.grid
    nr, ns, nphi = grid.nr, grid.ns, grid.nphi
    ds, dp, dr = grid.ds, grid.dp, grid.dr
    grid.rg, grid.rc
    sg, sc = grid.sg, grid.sc

    k = np.arange(nr + 1)
    Fp = sg * 0
    Fp[1:-1] = np.sqrt(1 - sg[1:-1]**2) / (np.arcsin(sc[1:]) - np.arcsin(sc[:-1])) * dp
    Vg = Fp / ds / dp
    Fs = (np.arcsin(sg[1:]) - np.arcsin(sg[:-1])) / np.sqrt(1 - sc**2) / dp
    Uc = Fs / ds / dp

    brt = np.fft.rfft(input.br, axis=1).astype(np.complex128)

    A = np.zeros((ns, ns))
    for j in range(ns - 1):
        A[j, j + 1] = -Vg[j + 1]
        A[j + 1, j] = A[j, j + 1]
    mu = 4 * np.sin(np.pi * np.fft.fftfreq(nphi))**2
    psi = np.zeros((nr + 1, ns, nphi), dtype='complex')
    e1 = np.exp(dr)
    fact = np.sinh(dr) * (e1 - 1)

    for m in range(nphi // 2 + 1):
        A = _A_diag(A, ns, Vg, Uc, mu, m)
        lam, Q = _eigh(A)
        Q = Q.astype(np.complex128)
        Flm = 0.5 * (1 + e1 + lam * fact)
        ffm = e1 / (Flm + np.sqrt(Flm**2 - e1))
        with np.errstate(divide='ignore', invalid='ignore'):
            cd = (Q.T @ brt[:, m]) / lam
        if m == 0:
            cd[0] = 0  # l = 0, m = 0: dropped
        psir = cd[None, :] * ffm[None, :] ** k[:, None]
        psi[:, :, m] = psir @ Q.T
        if m > 0:
            psi[:, :, nphi - m] = np.conj(psi[:, :, m])

    psi = np.real(np.fft.ifft(psi, axis=2))
    alr = np.zeros((nphi + 1, ns + 1, nr))
    als = np.zeros((nphi + 1, ns, nr + 1))
    alp = np.zeros((nphi, ns + 1, nr + 1))
    als, alp = _als_alp(nr, nphi, Fs, psi, Fp, als, alp)
    return _pfss.Output(alr, als, alp, grid, input.map)


@single_threaded_blas
def solve(br, nr, r_outer, a=0.0, r_ss=None, interpolation='cubic'):
    r"""
    The field that has the photospheric :math:`B_r` ``br`` at :math:`r = 1`, from there to
    ``r_outer``, and either decays to infinity or is radial at a source surface.

    Parameters
    ----------
    br : sunpy.map.GenericMap
        Photospheric radial field, a full-Sun CEA map as for
        `sunkit_magex.pfss.Input`, on a regularly spaced grid in :math:`\phi` and
        :math:`s = \cos\theta`.
    nr : int
        Number of radial cells between :math:`r = 1` and ``r_outer``.
    r_outer : float
        Where the output stops, in solar radii.
    a : float
        Length scale of the horizontal volume currents, in solar radii.
    r_ss : float, optional
        Source surface radius, at or above ``r_outer``.
        Default: none, the field decays to infinity.
    interpolation : {'cubic', 'linear'}
        How the layers the field is solved on are interpolated onto the ``nr`` output layers.

    Returns
    -------
    magex_cs.output.RegionOutput
    """
    validate_br_map(br)
    check_cusp_radius(r_outer)
    check_current_scale(a)
    if r_ss is not None and r_ss < r_outer * (1 - 1e-12):
        raise ValueError(f'r_ss must be at least r_outer={r_outer}, got {r_ss}')
    ns, nphi = br.data.shape
    grid = RegionGrid(ns, nphi, nr, 1.0, r_outer)
    r_solve, outer = (r_outer, 'infinity') if r_ss is None else (r_ss, 'radial')
    b, br_c = region_field(np.asarray(br.data, dtype=float), br.meta, 1.0, r_solve, a, grid.rg, outer=outer, interpolation=interpolation)
    return RegionOutput(b, grid, br, unit=br.unit, br_centers=br_c.transpose(1, 0, 2), a=a)
