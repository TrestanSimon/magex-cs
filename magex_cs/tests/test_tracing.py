import numpy as np
import pytest
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord

import sunpy.map

from magex_cs import scs
from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map
from magex_cs.tracing import PythonTracer, ShellPerformanceTracer

R_CUSP = 2.5
R_OUTER = 21.5
NR = 40


@pytest.fixture(scope='module')
def pfss_scs():
    ph = dipole_map(0)
    ph = sunpy.map.Map((2 * ph.data, ph.meta))
    pfss_out = pfss.pfss(pfss.Input(ph, 30, R_CUSP))
    cusp_only = scs.scs(scs.Input.from_cusp_br(pfss_out.source_surface_br, NR, R_CUSP, R_OUTER))
    return pfss_out, cusp_only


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
    np.testing.assert_allclose(
        np.sin(feet[:, 1:-1, 0].lat.to_value(u.rad)),
        np.broadcast_to(out.grid.sg[1:-1], feet[:, 1:-1, 0].shape),
        atol=1e-12
    )
    # Dipole field lines bend toward the equator:
    j = np.searchsorted(out.grid.sg, np.sin(np.deg2rad(20)))
    assert feet[0, j, -1].lat > np.arcsin(out.grid.sg[j]) * u.rad


@pytest.mark.parametrize('tracer', [ShellPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_tracing_open_and_closed_lines_of_a_dipole(tracer):
    out = solve(dipole_map(0), 60, 15.0)
    lat = [80, 10, -10, -80] * u.deg
    seeds = SkyCoord([0] * 4 * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    assert [fl.is_open for fl in flines] == [True, False, False, True]
    assert [fl.polarity for fl in flines] == [1, 0, 0, -1]
