import warnings

import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs import scs
from magex_cs.tests.maps import dipole_map, quadrupole_map
from magex_cs.tests.models import VECTOR_FIT, build, rebuild, scs_of
from magex_cs.tracing import SCSTracer, b_magnitude, grid_frame_skycoord, grid_frame_xyz

# Several tests trace lines through the band of inward B_r on purpose.
pytestmark = pytest.mark.filterwarnings('ignore:.* follows them along the cusp surface')

R_CUSP, R_OUTER = 2.5, 15.0


@pytest.fixture(scope='module')
def wsa():
    ph = dipole_map(0, 180, 90)
    pf = pfss.pfss(pfss.Input(ph, 50, R_CUSP))
    return scs.scs(scs.Input.from_pfss(pf, 80, r_outer=R_OUTER))


def seeds_at(out, lat_deg, radius):
    lat = np.asarray(lat_deg) * u.deg
    return SkyCoord(np.zeros(len(lat)) * u.deg, lat, np.full(len(lat), radius) * u.R_sun, frame=out.coordinate_frame)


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


@pytest.mark.parametrize('name', VECTOR_FIT)
def test_no_line_stops_at_the_cusp_surface(name):
    # The vector fit has B_r < 0 in a band next to the sheet. A line that rises beside the band arches over
    # above the cusp surface and comes back down in it, and has to be followed across the cusp surface again.
    out = build(name, 'smooth')
    lon, sin_lat = np.meshgrid(np.arange(0, 360, 18), np.linspace(-0.95, 0.95, 12))
    seeds = SkyCoord(lon.ravel() * u.deg, np.arcsin(sin_lat.ravel()) * u.rad, 1.01 * u.R_sun,
                     frame=out.coordinate_frame)
    n_arches = 0
    for i, fl in enumerate(SCSTracer().trace(seeds, out)):
        xyz = grid_frame_xyz(fl.coords, out)
        r = np.linalg.norm(xyz, axis=1)
        lower, upper = sorted((r[0], r[-1]))
        assert lower < 1.05, i
        assert upper < 1.05 or upper > 0.95 * R_OUTER, (i, upper)
        assert fl.is_open == (upper > 1.05), i
        # The points are in order along the line: no jump, also where the pieces are joined.
        assert np.all(np.linalg.norm(np.diff(xyz, axis=0), axis=1) < 0.08 * r[1:]), i
        n_arches += not fl.is_open and r.max() > 1.01 * R_CUSP
    assert n_arches >= 2


@pytest.mark.parametrize('name', VECTOR_FIT)
def test_warns_about_lines_that_follow_the_cusp_surface(name):
    # How a line goes on from the band of inward B_r is a convention particular to SCSTracer,
    # so the tracer should say how many lines need it.
    out = rebuild(name, dipole_map(0, 90, 90))

    def seeds(lat, r):
        return SkyCoord(np.full(len(lat), 100) * u.deg, lat * u.deg, r * u.R_sun, frame=out.coordinate_frame)

    with pytest.warns(UserWarning, match=r'^[1-9]\d* of 80 field lines .* B_r of the vector fit is inward'):
        out.trace(seeds(np.arange(40, 60, 0.25), 1.01))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out.trace(seeds(np.arange(-80, 80, 0.5), 0.99 * R_OUTER))
        out.trace(seeds(np.arange(-30, 30, 2.0), 1.01))


@pytest.mark.parametrize(('nphi', 'ns'), [(96, 48), (180, 90)])
@pytest.mark.parametrize('name', VECTOR_FIT)
def test_closed_lines_end_at_opposite_polarities(name, nphi, ns):
    out = rebuild(name, quadrupole_map(nphi=nphi, ns=ns))
    inner = out.region1
    top = SkyCoord(np.arange(0, 360, 6) * u.deg, 0 * u.deg, R_CUSP * u.R_sun, frame=out.coordinate_frame)
    br = inner.br_map(R_CUSP * u.R_sun).data
    columns = (np.arange(0, 360, 6) / 360 * br.shape[1]).astype(int)
    sin_lat = -1 + (np.arange(br.shape[0]) + 0.5) * 2 / br.shape[0]
    xyz = []
    for lon, column in zip(grid_frame_xyz(top, out) / R_CUSP, columns):
        for i in np.flatnonzero(np.diff(np.sign(br[:, column]))):
            for s in sin_lat[i] + np.array([-0.06, -0.02, 0.02, 0.06]):
                xyz.append(0.999 * R_CUSP * np.array([*(np.sqrt(1 - s**2) * lon[:2]), s]))
    lines = SCSTracer().trace(grid_frame_skycoord(np.array(xyz), out), out)
    n_arches = 0
    for i, fl in enumerate(lines):
        xyz = grid_frame_xyz(fl.coords, out)
        r = np.linalg.norm(xyz, axis=1)
        if fl.is_open:
            assert max(r[0], r[-1]) > 0.9 * R_OUTER, i
            continue
        n_arches += r.max() > 1.005 * R_CUSP
        assert max(r[0], r[-1]) < 1.05, i
        ends = xyz[[0, -1]] / r[[0, -1], None]
        br_ends = np.sum(inner.bvec_xyz(ends * 1.0001).value * ends, axis=1)
        assert br_ends[0] * br_ends[1] < 0, i
    assert n_arches >= 10


@pytest.mark.parametrize('name', VECTOR_FIT)
def test_footpoints_agree_with_small_steps(name):
    out = build(name, 'smooth')
    lon, sin_lat = np.meshgrid(np.arange(0, 360, 36), np.linspace(-0.95, 0.95, 24))
    seeds = SkyCoord(lon.ravel() * u.deg, np.arcsin(sin_lat.ravel()) * u.rad, 1.01 * u.R_sun, frame=out.coordinate_frame)
    lines = SCSTracer().trace(seeds, out)
    crossing = np.array([fl.coords.radius.max() > R_CUSP * u.R_sun for fl in lines])
    ends = []
    for lines in (
        [fl for fl, crosses in zip(lines, crossing) if crosses],
        SCSTracer(step_size=0.1).trace(seeds[crossing], out)
    ):
        xyz = np.array([grid_frame_xyz(fl.coords, out)[[0, -1]] for fl in lines])
        ends.append(xyz / np.linalg.norm(xyz, axis=-1, keepdims=True))
    error = np.rad2deg(np.arccos(np.clip(np.sum(ends[0] * ends[1], axis=-1), -1, 1))).max(axis=1)
    assert len(error) > 50
    assert np.median(error) < 0.2
    assert np.max(error) < 1.5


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


def test_cusp_only_output_is_traced_like_any_other():
    out = scs_of('from_cusp_br', 0, 40, R_CUSP, R_OUTER, nphi=90, ns=45)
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
