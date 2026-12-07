import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u
from astropy.time import Time

import sunpy.map

from magex_cs import scs
from magex_cs.scs import analytic

R_CUSP = 2.5
R_OUTER = 21.5
NPHI, NS, NR = 180, 90, 40


def cell_centers(nphi, ns):
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    s = np.linspace(-1, 1, ns + 1)
    return 0.5 * (phi[1:] + phi[:-1]), 0.5 * (s[1:] + s[:-1])


def dipole_map(tilt_deg, nphi=NPHI, ns=NS):
    phi, s = cell_centers(nphi, ns)
    S, P = np.meshgrid(s, phi, indexing='ij')
    sin_th = np.sqrt(1 - S**2)
    n = np.stack((
        sin_th * np.cos(P),
        sin_th * np.sin(P),
        S,
    ), axis=-1)
    axis = dipole_axis(tilt_deg)
    header = pfss.utils.carr_cea_wcs_header(Time('2020-01-01'), (nphi, ns))
    return sunpy.map.Map((n @ axis, header))


def dipole_axis(tilt_deg):
    t = np.deg2rad(tilt_deg)
    return np.array([np.sin(t), 0, np.cos(t)])


def grid_geometry(grid):
    P, S, RHO = np.meshgrid(grid.pg, grid.sg, grid.rg, indexing='ij')
    sin_th = np.sqrt(np.clip(1 - S**2, 0, None))
    sin_ph, cos_ph = np.sin(P), np.cos(P)
    n = np.stack((
        sin_th * cos_ph,
        sin_th * sin_ph,
        S,
    ), axis=-1)
    th_hat = np.stack((
        S * cos_ph,
        S * sin_ph,
        -sin_th,
    ), axis=-1)
    ph_hat = np.stack((
        -sin_ph,
        cos_ph,
        np.zeros_like(P)
    ), axis=-1)
    return n, th_hat, ph_hat, S, np.exp(RHO)


def analytic_on_grid(grid, tilt_deg, signed):
    n, th_hat, ph_hat, S, r = grid_geometry(grid)
    axis = dipole_axis(tilt_deg)
    cos_psi = np.clip(n @ axis, -1, 1)
    psi = np.arccos(cos_psi)
    f = analytic.dipole_scs_field if signed else analytic.unsigned_dipole_field
    br, bpsi = f(r, psi, R_CUSP, R_OUTER)
    with np.errstate(divide='ignore', invalid='ignore'):
        psi_hat = (n * cos_psi[..., None] - axis) / np.sin(psi)[..., None]
    psi_hat = np.nan_to_num(psi_hat)
    bt = bpsi * np.sum(psi_hat * th_hat, axis=-1)
    bp = bpsi * np.sum(psi_hat * ph_hat, axis=-1)
    return np.stack((bp, bt, br), axis=-1), cos_psi, S


@pytest.fixture(scope='module', params=[0, 30], ids=['aligned', 'tilted30'])
def dipole_case(request):
    tilt = request.param
    out = scs.scs(scs.Input(dipole_map(tilt), NR, R_CUSP, R_OUTER))
    unsigned, cos_psi, S = analytic_on_grid(out.grid, tilt, signed=False)
    return tilt, out, unsigned, cos_psi, S


def test_unsigned_field_matches_analytic(dipole_case):
    _, out, expected, _, S = dipole_case
    got = out.bg_unsigned.value
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.02 if k == 0 else 0.006), (k, err)


def test_polarity_matches_analytic(dipole_case):
    _, out, _, cos_psi, _ = dipole_case
    sign = np.sign(out.bg.value[..., 2])
    expected = np.where(cos_psi >= 0, 1, -1)
    away = np.abs(cos_psi) > 0.03
    assert np.all(sign[away] == expected[away])
    assert np.mean(sign != expected) < 0.012


def test_cusp_surface_br_is_restored(dipole_case):
    tilt, out = dipole_case[:2]
    expected = dipole_map(tilt).data
    got = out.br_map(R_CUSP * u.R_sun).data
    assert np.abs(got - expected).max() < 0.03


def test_unsigned_flux_is_conserved(dipole_case):
    out = dipole_case[1]
    br = out.bg.value[:-1, :, :, 2]
    flux = np.abs(br).mean(axis=(0, 1)) * np.exp(2 * out.grid.rg)
    assert np.ptp(flux) / flux.mean() < 0.015


def test_outer_field_is_nearly_uniform(dipole_case):
    _, out, _, cos_psi, _ = dipole_case
    br = np.abs(out.bg.value[..., -1, 2])
    away = np.abs(cos_psi[..., -1]) > 0.03
    assert br[away].max() / br[away].min() < 1.08


def test_current_sheet_in_dipole_equator():
    out = scs.scs(scs.Input(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 10, 20) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3
        # I.e., within one cell of the equator
