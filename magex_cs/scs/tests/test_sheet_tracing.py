"""
Tracing near the current sheet with `magex_cs.tracing.SCSTracer`.
"""
import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs import scs
from magex_cs.tests.maps import dipole_map
from magex_cs.tests.models import build
from magex_cs.tracing import SCSTracer, ShellPerformanceTracer, b_magnitude, grid_frame_xyz

R_CUSP, R_OUTER = 2.5, 15.0


@pytest.fixture(scope='module')
def wsa():
    ph = dipole_map(0, 180, 90)
    pf = pfss.pfss(pfss.Input(ph, 50, R_CUSP))
    return scs.scs(scs.Input.from_pfss(pf, 80, r_outer=R_OUTER))


def seeds_at(out, lat_deg, radius):
    lat = np.asarray(lat_deg) * u.deg
    return SkyCoord(
        np.zeros(len(lat)) * u.deg, lat, np.full(len(lat), radius) * u.R_sun,
        frame=out.coordinate_frame
    )


def test_lines_from_the_photosphere_are_open_if_they_reach_the_cusp(wsa):
    """
    A line from lat 40 reaches the source surface at the equator, within a cell of the sheet.
    Tracing the signed field loses it there (it turns back) while tracing the unsigned field does not.
    """
    lats = np.linspace(-85, 85, 35).tolist() + [40.0]
    seeds = seeds_at(wsa, lats, 1.01)
    signed = ShellPerformanceTracer().trace(seeds, wsa)
    hybrid = SCSTracer().trace(seeds, wsa)
    n_fixed = 0
    for lat, fs, fh in zip(lats, signed, hybrid):
        r_s = fs.coords.radius.to_value(u.R_sun)
        r_h = fh.coords.radius.to_value(u.R_sun)
        if r_s.max() > 1.05 * R_CUSP:
            assert fh.is_open
            assert r_h.max() > 0.95 * R_OUTER, lat
            assert fh.polarity == np.sign(lat) or lat == 0
            n_fixed += not (fs.is_open and r_s.max() > 0.95 * R_OUTER)
        else:
            assert not fh.is_open or r_h.max() > 0.95 * R_OUTER
    assert n_fixed >= 1


def test_lines_from_the_outer_boundary_reach_the_surface(wsa):
    lats = [0.2, 1.0, 5.0, 40.0, -0.2, -5.0, -60.0]
    for lat, fl in zip(lats, SCSTracer().trace(seeds_at(wsa, lats, 0.999 * R_OUTER), wsa)):
        r = fl.coords.radius.to_value(u.R_sun)
        assert fl.is_open
        assert r.min() < 1.05
        assert r.max() > 0.99 * R_OUTER, lat
        assert fl.polarity == np.sign(lat), lat
        up = r[r > 1.02 * R_CUSP]
        assert np.all(np.diff(up) * np.sign(np.diff(up)[0]) > 0)


def test_b_magnitude_matches_the_signed_field_away_from_the_sheet(wsa):
    fl = SCSTracer().trace(seeds_at(wsa, [60.0], 0.999 * R_OUTER), wsa)[0]
    mag = b_magnitude(fl, wsa).value
    xyz = grid_frame_xyz(fl.coords, wsa)
    signed = np.linalg.norm(wsa.bvec_xyz(xyz).value, axis=1)
    r = np.linalg.norm(xyz, axis=1)
    away = np.abs(r - R_CUSP) > 0.05 * R_CUSP
    np.testing.assert_allclose(mag[away], signed[away], rtol=2e-3)
    assert np.all(mag > 0)
    assert mag[np.argmin(r)] > mag[np.argmax(r)]


def test_near_sheet_report(wsa):
    rep = wsa.near_sheet_report()
    assert set(rep) == {'fraction_near_horizontal', 'fraction_inward', 'min_br_over_b'}
    assert rep['fraction_inward'] == 0
    assert 0 <= rep['fraction_near_horizontal'] < 0.05
    csss_out = scs.scs(scs.Input.from_schatten(dipole_map(0, 90, 45), 40, R_CUSP, R_OUTER))
    assert 0 <= csss_out.near_sheet_report(br_fraction=0.2)['fraction_near_horizontal'] <= 1


def test_cusp_only_output_is_traced_like_any_other():
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(0, 90, 45), 40, R_CUSP, R_OUTER))
    fl = SCSTracer().trace(seeds_at(out, [30.0], 1.01 * R_CUSP), out)[0]
    assert fl.coords.radius.to_value(u.R_sun).max() > 0.9 * R_OUTER


def test_open_lines_have_a_finite_expansion_factor():
    csss_out = build('csss')
    lat = [75, -75] * u.deg
    seeds = SkyCoord([0, 0] * u.deg, lat, 1.01 * u.R_sun, frame=csss_out.coordinate_frame)
    for fl in csss_out.trace(seeds=seeds):
        assert fl.is_open
        assert np.isfinite(fl.expansion_factor)
        assert fl.expansion_factor > 0
