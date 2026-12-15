import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u

from magex_cs import scs
from magex_cs.diagnostics import shell_flux
from magex_cs.utils import dipole_map, quadrupole_map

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
    out = scs.scs(scs.Input.from_schatten(dipole_map(0), NR, R_CUSP, R_OUTER))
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


def test_outer_infinity_is_not_radial_at_r_out():
    input_args = (dipole_map(30), NR, R_CUSP, R_OUTER)
    inf = scs.scs(scs.Input.from_schatten(*input_args))
    rad = scs.scs(scs.Input.from_schatten(*input_args, outer='radial'))
    assert inf.outer == 'infinity'
    assert rad.outer == 'radial'

    top = np.abs(inf.bg.value[..., -1, :2]).max()
    assert top > 5 * np.abs(rad.bg.value[..., -1, :2]).max()
    assert top < 0.15 * np.abs(inf.bg.value[..., -1, 2]).max()
    assert np.mean(np.sign(inf.bg.value[..., 2]) != np.sign(rad.bg.value[..., 2])) < 0.01


def _signed_flux_drift(fit, n):
    """
    Largest change of the net signed flux with radius, and
    the net flux on the cusp surface.
    """
    m = quadrupole_map(30, 45 * n, 22 * n)
    out = scs.scs(scs.Input.from_schatten(m, 15 * n, R_CUSP, R_OUTER, cusp_fit=fit, nmax_cusp=min(30, 45 * n // 2 - 1)))
    region = out.region2
    flux = shell_flux(region.bg.value, region.grid)
    scale = np.abs(region.bg.value[..., 2]).mean() * 4 * np.pi * R_CUSP**2
    return np.abs(flux - flux[0]).max() / scale, flux[0] / scale


def test_signed_flux_is_conserved_and_converges():
    coarse, net_coarse = _signed_flux_drift('radial', 1)
    fine, net_fine = _signed_flux_drift('radial', 2)
    assert abs(net_coarse) < 1e-3
    assert abs(net_fine) < 1e-3
    assert fine < 0.6 * coarse
    assert fine < 0.04


def test_vector_fit_flux_imbalance_is_small():
    """
    The least-squares fit matches B_r only approximately, so
    the polarity-weighted flux on the cusp surface is not exactly zero.
    """
    drift, net = _signed_flux_drift('vector', 2)
    assert abs(net) < 0.08
    assert drift < 0.1


def test_current_sheet_is_a_flux_surface():
    out = scs.scs(scs.Input.from_schatten(dipole_map(0, 90, 44), 30, R_CUSP, R_OUTER))
    b = out.region2.bg_unsigned.value
    equator = np.argmin(np.abs(out.region2.grid.sg))
    assert out.region2.grid.sg[equator] == pytest.approx(0, abs=1e-12)
    assert np.abs(b[:, equator, :, 1]).max() < 1e-9 * np.abs(b).max()
