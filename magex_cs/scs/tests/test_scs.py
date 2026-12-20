"""
Tests of the Schatten procedure, `magex_cs.scs.scs`
"""
import numpy as np
import pytest

import astropy.units as u

from magex_cs import scs
from magex_cs.diagnostics import shell_flux
from magex_cs.tests.maps import dipole_map, quadrupole_map

R_CUSP = 2.5
R_OUTER = 21.5
NPHI, NS, NR = 180, 90, 40


@pytest.fixture(scope='module')
def tilted():
    return scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))


def test_inner_field_is_a_potential_field_not_radial_at_cusp(tilted):
    b = tilted.region_inner.bg.value[..., -1, :]
    bt = np.hypot(b[..., 0], b[..., 1])
    assert np.abs(bt).max() > 0.2 * np.abs(b[..., 2]).max()


def test_current_sheet_in_dipole_equator():
    out = scs.scs(scs.Input.from_schatten(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 8, 15) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3


def test_outer_infinity_is_not_radial_at_r_out():
    inf = scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))
    rad = scs.scs(scs.Input.from_photosphere(dipole_map(30), NR, R_CUSP, R_OUTER, r_ss=R_OUTER))
    assert inf.r_ss is None
    assert rad.r_ss == R_OUTER
    top = np.abs(inf.bg.value[..., -1, :2]).max()
    assert top > 5 * np.abs(rad.bg.value[..., -1, :2]).max()
    assert top < 0.15 * np.abs(inf.bg.value[..., -1, 2]).max()
    assert np.mean(np.sign(inf.bg.value[..., 2]) != np.sign(rad.bg.value[..., 2])) < 0.01
    with pytest.raises(ValueError, match='no source'):
        inf.br_map(2 * R_OUTER * u.R_sun)
    rad.br_map(2 * R_OUTER * u.R_sun)


def _signed_flux_drift(fit, n):
    """
    Largest change of the net signed flux with radius, and
    the net flux on the cusp surface.
    """
    m = quadrupole_map(30, 45 * n, 22 * n)
    out = scs.scs(scs.Input.from_schatten(m, 15 * n, R_CUSP, R_OUTER, cusp_fit=fit, nmax_cusp=min(30, 45 * n // 2 - 1)))
    region = out.region_outer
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
    b = out.region_outer.bg_unsigned.value
    equator = np.argmin(np.abs(out.region_outer.grid.sg))
    assert out.region_outer.grid.sg[equator] == pytest.approx(0, abs=1e-12)
    assert np.abs(b[:, equator, :, 1]).max() < 1e-9 * np.abs(b).max()


def test_source_surface_below_the_outer_edge_makes_the_field_radial_beyond_it():
    m = dipole_map(30, 90, 45)
    r_ss = 6.0
    out = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUTER, r_ss=r_ss))
    assert out.r_ss == r_ss
    assert out.r_outer == R_OUTER
    r = np.exp(out.region_outer.grid.rg)
    b = out.region_outer.bg.value
    beyond = r > r_ss
    assert beyond.any()
    assert not beyond.all()
    assert np.abs(b[:, :, beyond, :2]).max() < 1e-12 * np.abs(b).max()
    ratio = b[:, :, beyond, 2] * r[beyond] ** 2
    np.testing.assert_allclose(ratio, ratio[:, :, :1] * np.ones_like(ratio), rtol=1e-10, atol=1e-12)
    ref = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, r_ss, r_ss=r_ss))
    k = np.searchsorted(r, r_ss) - 1
    ref_br = ref.br_map(r[k] * u.R_sun).data
    np.testing.assert_allclose(out.br_map(r[k] * u.R_sun).data, ref_br, atol=0.02 * np.abs(ref_br).max())


def test_larger_a_gives_more_open_flux():
    flux = []
    input_args = (dipole_map(0, 90, 45), 30, R_CUSP, R_OUTER)
    for a in (0.0, 0.5, 2.0):
        out = scs.scs(scs.Input.from_csss(*input_args, a))
        flux.append(np.abs(out.cusp_surface_br.data).mean())
    assert flux[0] < flux[1] < flux[2]


def test_vector_fit_differs_from_radial_fit():
    input_args = (dipole_map(30), NR, R_CUSP, R_OUTER)
    out = scs.scs(scs.Input.from_schatten(*input_args))
    wsa = scs.scs(scs.Input.from_schatten(*input_args, cusp_fit='radial'))
    d = np.abs(
        out.region_outer.bg_unsigned.value[..., 0, 2] -
        wsa.region_outer.bg_unsigned.value[..., 0, 2]
    ).max()
    assert d > 0.01 * np.abs(wsa.region_outer.bg_unsigned.value[..., 0, 2]).max()
