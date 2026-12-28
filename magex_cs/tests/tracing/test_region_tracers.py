import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_axis, dipole_map
from magex_cs.tests.models import build, scs_of
from magex_cs.tracing import PythonTracer, RegionPerformanceTracer, grid_frame_skycoord, grid_frame_xyz

R_CUSP, R_OUTER, NR = 2.5, 21.5, 40


def test_grid_frame_round_trip():
    potential_out = build('potential')
    seeds = SkyCoord([20, 200] * u.deg, [40, -40] * u.deg, 1.01 * u.R_sun, frame=potential_out.coordinate_frame)
    xyz = grid_frame_xyz(seeds, potential_out)
    assert xyz.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.01)
    back = grid_frame_skycoord(xyz, potential_out)
    np.testing.assert_allclose(back.lon.to_value(u.deg) % 360, seeds.lon.to_value(u.deg) % 360)
    np.testing.assert_allclose(back.lat.to_value(u.deg), seeds.lat.to_value(u.deg))


@pytest.mark.parametrize('tracer', [RegionPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_tracing_open_and_closed_lines_of_a_dipole(tracer):
    out = solve(dipole_map(0), 60, 15.0)
    lat = [80, 10, -10, -80] * u.deg
    seeds = SkyCoord([0] * 4 * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    assert [fl.is_open for fl in flines] == [True, False, False, True]
    assert [fl.polarity for fl in flines] == [1, 0, 0, -1]


@pytest.mark.parametrize('azimuth', [0, 60, 90])
def test_lines_near_a_pole_have_the_exact_footpoints(azimuth):
    r_ss, r_start = 2.5, 2.49
    out = solve(dipole_map(30, 180, 90), 50, r_ss, r_ss=r_ss)
    axis = dipole_axis(30)
    lon = np.arctan2(axis[1], axis[0]) + np.deg2rad(azimuth)
    colat = np.deg2rad(np.append(np.arange(-32, 33, 4), 0.01))
    start = np.stack((np.sin(colat) * np.cos(lon), np.sin(colat) * np.sin(lon), np.cos(colat)), axis=-1)
    start = np.vstack((start, -start))
    cos_psi = start @ axis
    across = start - cos_psi[:, None] * axis
    sin_psi = np.linalg.norm(across, axis=1)

    def flux(r):
        return 2 / r + r**2 / r_ss**3

    sin_foot = sin_psi * np.sqrt(flux(r_start) / flux(1))
    exact = (np.sign(cos_psi) * np.sqrt(1 - sin_foot**2))[:, None] * axis + (sin_foot / sin_psi)[:, None] * across

    lines = RegionPerformanceTracer().trace(grid_frame_skycoord(start * r_start, out), out)
    error = []
    for line, foot in zip(lines, exact):
        xyz = grid_frame_xyz(line.coords, out)
        r = np.linalg.norm(xyz, axis=1)
        assert line.is_open
        assert r.min() < 1.03
        error.append(np.rad2deg(np.arccos(xyz[np.argmin(r)] @ foot / r.min())))
    assert np.median(error) < 0.4
    assert np.max(error) < 0.8


@pytest.mark.parametrize('lat', [90, -90])
def test_a_line_can_start_at_a_pole(lat):
    out = solve(dipole_map(30, 96, 48), 40, 2.5, r_ss=2.5)
    line = out.trace(SkyCoord(0 * u.deg, [lat] * u.deg, 1.01 * u.R_sun, frame=out.coordinate_frame))[0]
    r = line.coords.radius.to_value(u.R_sun)
    assert line.is_open
    assert r.min() < 1.03
    assert r.max() > 2.4


@pytest.mark.parametrize('tracer', [RegionPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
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
