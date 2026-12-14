import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u

from magex_cs import scs
from magex_cs.scs import analytic
from magex_cs.utils import dipole_axis, dipole_map

R_CUSP = 2.5
R_OUTER = 21.5
NPHI, NS, NR = 180, 90, 40


@pytest.fixture(scope='module')
def tilted():
    return scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))


def test_scs_on_a_pfss_field_with_a_higher_source_surface():
    m = dipole_map(30, 90, 45)
    pfss_out = pfss.pfss(pfss.Input(m, 40, 4.0))
    out = scs.scs(scs.Input.from_wsa(pfss_out, 30, r_cusp=R_CUSP, r_outer=R_OUTER, cusp_fit='vector', nmax_cusp=20))
    assert out.r_cusp == R_CUSP
    assert np.all(np.isfinite(out.bg.value))
    top = out.region1.bg.value[:, :, -1]
    assert np.abs(top[..., :2]).max() > 0.05 * np.abs(top[..., 2]).max()
    rho = np.log(R_CUSP)
    k = np.searchsorted(pfss_out.grid.rg, rho) - 1
    w = (rho - pfss_out.grid.rg[k]) / (pfss_out.grid.rg[k + 1] - pfss_out.grid.rg[k])
    expected = (1 - w) * pfss_out.bg.value[:, :, k] + w * pfss_out.bg.value[:, :, k + 1]
    np.testing.assert_allclose(top, expected, rtol=1e-6, atol=1e-12)


def test_inner_field_is_a_potential_field_not_radial_at_cusp(tilted):
    b = tilted.region1.bg.value[..., -1, :]
    bt = np.hypot(b[..., 0], b[..., 1])
    assert np.abs(bt).max() > 0.2 * np.abs(b[..., 2]).max()


def _at_radius(bg, rg, r):
    rho = np.log(r)
    k = min(int((rho - rg[0]) / (rg[1] - rg[0])), len(rg) - 2)
    w = (rho - rg[k]) / (rg[k + 1] - rg[k])
    return (1 - w) * bg[:, :, k] + w * bg[:, :, k + 1]

def test_inner_field_is_pfss_with_distant_source_surface():
    out = scs.scs(scs.Input.from_schatten(dipole_map(30), 30, R_CUSP, R_OUTER))
    pfss_out = pfss.pfss(pfss.Input(dipole_map(30), 80, 40.0))
    reg = out.region1
    for r in (1.5, 2.0, 2.4):
        mine = _at_radius(reg.bg.value, reg.grid.rg, r)
        ref = _at_radius(pfss_out.bg.value, pfss_out.grid.rg, r)
        keep = np.abs(np.arcsin(reg.grid.sg)) < np.deg2rad(80)
        scale = np.abs(ref[..., 2]).max()
        err = np.abs(mine - ref)[:, keep].max() / scale
        assert err < 0.03, (r, err)


def test_current_sheet_in_dipole_equator():
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 10, 20) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3
        # I.e., within one cell of the equator


def test_open_flux(tilted):
    reg = tilted.region2
    br = reg.bg.value[:-1, :, :, 2]
    flux = np.abs(br).mean(axis=(0, 1)) * np.exp(2 * reg.grid.rg)
    assert np.ptp(flux[3:]) / flux[3:].mean() < 0.015

###################################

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

'''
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
    assert feet[0, j, -1].lat > np.arcsin(out.grid.sg[j]) * u.rad'''
