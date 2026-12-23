import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map
from magex_cs.tests.models import build, scs_of
from magex_cs.tracing import PythonTracer, ShellPerformanceTracer, grid_frame_skycoord, grid_frame_xyz

R_CUSP, R_OUTER, NR = 2.5, 21.5, 40


@pytest.fixture(scope='module')
def seeds():
    potential_out = build('potential')
    return SkyCoord(
        [20, 200] * u.deg, [40, -40] * u.deg, 1.01 * u.R_sun,
        frame=potential_out.coordinate_frame
    )


def test_grid_frame_round_trip(seeds):
    potential_out = build('potential')
    xyz = grid_frame_xyz(seeds, potential_out)
    assert xyz.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.01)
    back = grid_frame_skycoord(xyz, potential_out)
    np.testing.assert_allclose(back.lon.to_value(u.deg) % 360, seeds.lon.to_value(u.deg) % 360)
    np.testing.assert_allclose(back.lat.to_value(u.deg), seeds.lat.to_value(u.deg))


@pytest.mark.parametrize('tracer', [ShellPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_tracing_open_and_closed_lines_of_a_dipole(tracer):
    out = solve(dipole_map(0), 60, 15.0)
    lat = [80, 10, -10, -80] * u.deg
    seeds = SkyCoord([0] * 4 * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    assert [fl.is_open for fl in flines] == [True, False, False, True]
    assert [fl.polarity for fl in flines] == [1, 0, 0, -1]


@pytest.mark.parametrize('tracer', [ShellPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_lines_above_a_cusp_surface(tracer):
    out = scs_of('from_cusp_br', 0, NR, R_CUSP, R_OUTER)
    lat = [60, 20, -20, -60] * u.deg
    seeds = SkyCoord([30] * 4 * u.deg, lat, 1.01 * R_CUSP * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    for fl, seed_lat in zip(flines, lat):
        r = fl.coords.radius.to_value(u.R_sun)
        assert fl.is_open
        assert fl.polarity == np.sign(seed_lat.value)
        assert r.max() > 0.95 * R_OUTER
        assert r.min() <= 1.01 * R_CUSP + 1e-9
        assert np.all(np.sign(fl.coords.lat.value) == np.sign(seed_lat.value))
