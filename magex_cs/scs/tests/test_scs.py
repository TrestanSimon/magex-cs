import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import sunpy.map

from magex_cs import scs
from magex_cs.scs import analytic
from magex_cs.tracing import PythonTracer, ShellPerformanceTracer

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
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(tilt), NR, R_CUSP, R_OUTER, outer='radial'))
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
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 10, 20) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3
        # I.e., within one cell of the equator


@pytest.fixture(scope='module')
def pfss_scs():
    phi, s = cell_centers(NPHI, NS)
    S, _ = np.meshgrid(s, phi, indexing='ij')
    header = pfss.utils.carr_cea_wcs_header(Time('2020-01-01'), (NPHI, NS))
    pfss_out = pfss.pfss(pfss.Input(sunpy.map.Map((2 * S, header)), 30, R_CUSP))
    return pfss_out, scs.scs(scs.Input.from_cusp_br(pfss_out.source_surface_br, NR, R_CUSP, R_OUTER))


def test_from_pfss(pfss_scs):
    pfss_out, out = pfss_scs
    assert out.grid.r_inner == pfss_out.grid.rss
    np.testing.assert_allclose(
        out.br_map(R_CUSP * u.R_sun).data,
        pfss_out.source_surface_br.data,
        atol=0.03 * np.abs(pfss_out.source_surface_br.data.max())
    )


@pytest.mark.parametrize('tracer', [ShellPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_tracing(pfss_scs, tracer):
    _, out = pfss_scs
    lat = [60, 20, -20, -60] * u.deg
    seeds = SkyCoord([30] * 4 * u.deg, lat, 1.01 * R_CUSP * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    for fl, seed_lat in zip(flines, lat):
        r = fl.coords.radius.to_value(u.R_sun)
        assert fl.is_open
        assert fl.polarity == np.sign(seed_lat.value)
        assert r.max() > 0.95 * R_OUTER
        assert r.min() <= 1.01 * R_CUSP + 1e-9
        # Dipole field lines stay in their own hemisphere:
        assert np.all(np.sign(fl.coords.lat.value) == np.sign(seed_lat.value))


def test_get_bvec_and_footpoints(pfss_scs):
    _, out = pfss_scs
    c = SkyCoord([30] * u.deg, [10] * u.deg, [5] * u.R_sun, frame=out.coordinate_frame)
    b = out.get_bvec(c)
    assert b.shape == (1, 3)
    assert b[0, 0] > 0

    feet = out.footpoints
    assert feet.shape == out.bg.shape[:3]
    np.testing.assert_allclose(feet.radius.to_value(u.R_sun), R_CUSP)
    # Footpoints of the bottom layer match with grid points:
    np.testing.assert_allclose(
        np.sin(feet[:, 1:-1, 0].lat.to_value(u.rad)),
        np.broadcast_to(out.grid.sg[1:-1], feet[:, 1:-1, 0].shape),
        atol=1e-12
    )
    # Dipole field lines bend toward the equator:
    j = np.searchsorted(out.grid.sg, np.sin(np.deg2rad(20)))
    assert feet[0, j, -1].lat > np.arcsin(out.grid.sg[j]) * u.rad
