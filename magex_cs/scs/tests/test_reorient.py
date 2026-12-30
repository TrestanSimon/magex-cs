import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

import astropy.units as u

from magex_cs import scs
from magex_cs.diagnostics import shell_flux
from magex_cs.tests.maps import combos, dipole_map
from magex_cs.tests.models import (
    DEFAULT_GAUSS_TOLERANCE,
    GAUSS_TOLERANCE,
    WITH_SHEET,
    build,
    regions,
)

R_CUSP, R_OUTER = 2.5, 15.0
NR = 60


@pytest.mark.parametrize(('name', 'case'), combos(WITH_SHEET))
def test_unsigned_flux_above_the_cusp_surface_is_constant(name, case):
    for region in regions(name, build(name, case)):
        if region.above_cusp:
            flux = shell_flux(region.b, region.grid)
            assert np.ptp(flux) / np.abs(flux).max() < GAUSS_TOLERANCE.get(name, DEFAULT_GAUSS_TOLERANCE)


def test_source_surface_below_the_outer_edge_makes_the_field_radial_beyond_it():
    m = dipole_map(30, 90, 45)
    r_ss2 = 6.0
    out = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUTER, r_ss2=r_ss2))
    assert out.r_ss2 == r_ss2
    assert out.r_outer == R_OUTER
    r = np.exp(out.region2.grid.rg)
    b = out.region2.bg.value
    beyond = r > r_ss2
    assert beyond.any()
    assert not beyond.all()
    assert np.abs(b[:, :, beyond, :2]).max() < 1e-12 * np.abs(b).max()
    ratio = b[:, :, beyond, 2] * r[beyond] ** 2
    np.testing.assert_allclose(ratio, ratio[:, :, :1] * np.ones_like(ratio), rtol=1e-10, atol=1e-12)
    ref = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, r_ss2, r_ss2=r_ss2))
    k = np.searchsorted(r, r_ss2) - 1
    ref_br = ref.br_map(r[k] * u.R_sun).data
    np.testing.assert_allclose(out.br_map(r[k] * u.R_sun).data, ref_br, atol=0.02 * np.abs(ref_br).max())


def test_outer_infinity_is_not_radial_at_r_out():
    inf = scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))
    rad = scs.scs(scs.Input.from_photosphere(dipole_map(30), NR, R_CUSP, R_OUTER, r_ss2=R_OUTER))
    assert inf.r_ss2 is None
    assert rad.r_ss2 == R_OUTER
    top = np.abs(inf.bg.value[..., -1, :2]).max()
    assert top > 5 * np.abs(rad.bg.value[..., -1, :2]).max()
    assert top < 0.15 * np.abs(inf.bg.value[..., -1, 2]).max()
    assert np.mean(np.sign(inf.bg.value[..., 2]) != np.sign(rad.bg.value[..., 2])) < 0.01
    with pytest.raises(ValueError, match='no source'):
        inf.br_map(2 * R_OUTER * u.R_sun)
    rad.br_map(2 * R_OUTER * u.R_sun)


@pytest.mark.parametrize('name', WITH_SHEET)
def test_footpoint_map_conserves_flux(name):
    region = build(name).region2
    grid = region.grid
    b = region.bg_unsigned.value[..., 2]
    on_cusp = RegularGridInterpolator((grid.pg, grid.sg), b[:, :, 0])
    d_omega = (grid.pg[1] - grid.pg[0]) * (grid.sg[1] - grid.sg[0])
    cell = lambda v: 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])  # noqa: E731
    for k in (5, 12, grid.nr):
        feet = region._footpoints[:, :, k]
        s_foot = feet[..., 2]
        phi_foot = np.mod(np.arctan2(feet[..., 1], feet[..., 0]), 2 * np.pi)
        area = np.linalg.norm(np.cross(
            feet[1:, :-1] - feet[:-1, :-1],
            feet[:-1, 1:] - feet[:-1, :-1]
        ), axis=-1)
        flux_out = cell(b[:, :, k]) * np.exp(2 * grid.rg[k]) * d_omega
        flux_in = cell(on_cusp(np.stack((phi_foot, s_foot), axis=-1))) * grid.r_inner**2 * area
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (flux_out / flux_in)[:, np.abs(grid.sc) < 0.8]
        assert abs(np.median(ratio) - 1) < 0.03, k
        assert np.mean(np.abs(ratio - 1) < 0.2) > 0.9, k


def test_current_sheet_in_dipole_equator():
    out = scs.scs(scs.Input.from_schatten(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 8, 15) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3


def test_current_sheet_is_a_flux_surface():
    out = scs.scs(scs.Input.from_schatten(dipole_map(0, 90, 44), 30, R_CUSP, R_OUTER))
    b = out.region2.bg_unsigned.value
    equator = np.argmin(np.abs(out.region2.grid.sg))
    assert out.region2.grid.sg[equator] == pytest.approx(0, abs=1e-12)
    assert np.abs(b[:, equator, :, 1]).max() < 1e-9 * np.abs(b).max()
